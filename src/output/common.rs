//! Shared display-ordering and negation-detection helpers used by both
//! `display.rs` (plain-text) and `latex.rs` (LaTeX) renderers.

use smallvec::SmallVec;

use crate::base::arena::Arena;
use crate::base::errors::{LimitKind, SymplexError};
use crate::base::node::{ExprId, ExprNode};

// ═══════════════════════════════════════════════════════════════════════════
// Display ordering helpers for Add children
// ═══════════════════════════════════════════════════════════════════════════

/// Classification of a term for display ordering within Add.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DisplayCategory {
    /// Polynomial term — sorted by degree descending, then variable name.
    Polynomial,
    /// Function application (sin, cos, exp, etc.) — after polynomials.
    Function,
    /// Constant (number, pi, e, i) — displayed last.
    Constant,
}

/// Compute a display sort key for an Add child.
/// Returns (category, negative_degree, var_sort_key_bytes, canonical_sort_key_bytes).
/// Sorted ascending: higher-degree polynomials first, then functions, then constants.
pub(crate) fn display_sort_key(
    arena: &Arena,
    id: ExprId,
) -> (DisplayCategory, i64, SmallVec<[u8; 24]>, SmallVec<[u8; 24]>) {
    let cat = display_category(arena, id);
    let degree = estimate_display_degree(arena, id);
    let var_key = dominant_var_key(arena, id);
    let canon_key = SmallVec::from_slice(arena.sort_key(id));
    (cat, -(degree as i64), var_key, canon_key)
}

pub(crate) fn display_category(arena: &Arena, id: ExprId) -> DisplayCategory {
    match arena.node(id) {
        ExprNode::Num(_)
        | ExprNode::Pi
        | ExprNode::E
        | ExprNode::ImaginaryUnit
        | ExprNode::EulerGamma
        | ExprNode::Catalan
        | ExprNode::GoldenRatio
        | ExprNode::PhysicalConstant(_, _)
        | ExprNode::BoolTrue
        | ExprNode::BoolFalse => DisplayCategory::Constant,
        ExprNode::Infinity | ExprNode::NegInfinity | ExprNode::ComplexInfinity | ExprNode::NaN => {
            DisplayCategory::Constant
        }
        ExprNode::Symbol(_) => DisplayCategory::Polynomial,
        ExprNode::Pow(base, exp) => {
            // x^n with integer n → polynomial; x^(1/2) etc. → function-like
            if matches!(arena.node(*base), ExprNode::Symbol(_))
                && let Some(r) = arena.as_num(*exp)
                && r.is_integer()
            {
                return DisplayCategory::Polynomial;
            }
            DisplayCategory::Function
        }
        ExprNode::Mul(children) => {
            // If any child is polynomial (Symbol or Pow(Symbol, int)), this is polynomial
            for &child in children.iter() {
                let child_cat = display_category(arena, child);
                if child_cat == DisplayCategory::Polynomial {
                    return DisplayCategory::Polynomial;
                }
            }
            // Pure numeric Mul → constant
            if children
                .iter()
                .all(|&c| matches!(arena.node(c), ExprNode::Num(_)))
            {
                DisplayCategory::Constant
            } else {
                DisplayCategory::Function
            }
        }
        ExprNode::Neg(inner) => display_category(arena, *inner),
        // All function nodes → Function category
        _ => DisplayCategory::Function,
    }
}

/// Estimate the polynomial degree of a term for display ordering.
/// Higher degree terms should display first within the Polynomial category.
pub(crate) fn estimate_display_degree(arena: &Arena, id: ExprId) -> u32 {
    match arena.node(id) {
        ExprNode::Num(_)
        | ExprNode::Pi
        | ExprNode::E
        | ExprNode::ImaginaryUnit
        | ExprNode::EulerGamma
        | ExprNode::Catalan
        | ExprNode::GoldenRatio
        | ExprNode::PhysicalConstant(_, _)
        | ExprNode::BoolTrue
        | ExprNode::BoolFalse
        | ExprNode::Infinity
        | ExprNode::NegInfinity
        | ExprNode::ComplexInfinity
        | ExprNode::NaN => 0,
        ExprNode::Symbol(_) => 1,
        ExprNode::Pow(_base, exp) => {
            if let Some(r) = arena.as_num(*exp)
                && r.is_integer()
                && !r.is_negative()
            {
                return r.trunc().try_into().unwrap_or(1);
            }
            1
        }
        ExprNode::Mul(children) => {
            // Degree is sum of degrees of variable factors
            // e.g., x*y → degree 2, 3*x^2 → degree 2, 2*x → degree 1
            let mut total_degree = 0u32;
            for &child in children.iter() {
                let d = estimate_display_degree(arena, child);
                if d > 0 {
                    // Saturating: `x^2678128640·y^2678128640` overflowed
                    // (a panic with overflow checks, up to 0.56).
                    total_degree = total_degree.saturating_add(d);
                }
            }
            total_degree
        }
        ExprNode::Neg(inner) => estimate_display_degree(arena, *inner),
        _ => 0,
    }
}

/// Get the sort key of the dominant variable in a term, for secondary ordering.
/// For `3*x^2`, this returns the sort key of `x`.
/// For `x*y`, this returns the sort key of `x` (first variable alphabetically).
pub(crate) fn dominant_var_key(arena: &Arena, id: ExprId) -> SmallVec<[u8; 24]> {
    match arena.node(id) {
        ExprNode::Symbol(_) => SmallVec::from_slice(arena.sort_key(id)),
        ExprNode::Pow(base, _) => {
            if matches!(arena.node(*base), ExprNode::Symbol(_)) {
                SmallVec::from_slice(arena.sort_key(*base))
            } else {
                SmallVec::new()
            }
        }
        ExprNode::Mul(children) => {
            // Find the first symbol/power-of-symbol child
            for &child in children.iter() {
                let key = dominant_var_key(arena, child);
                if !key.is_empty() {
                    return key;
                }
            }
            SmallVec::new()
        }
        ExprNode::Neg(inner) => dominant_var_key(arena, *inner),
        _ => SmallVec::new(),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Negation-detection helpers for Add rendering
// ═══════════════════════════════════════════════════════════════════════════

/// Check if `id` is a Mul node whose first factor is the number −1.
pub(crate) fn is_neg_one_mul(arena: &Arena, id: ExprId) -> bool {
    if let ExprNode::Mul(children) = arena.node(id)
        && let Some(&first) = children.first()
        && let ExprNode::Num(nid) = arena.node(first)
    {
        let r = arena.num(*nid);
        return *r == -1;
    }
    false
}

/// Check if `id` is a Mul node whose first factor is a negative number (not just -1).
/// Returns true if the leading coefficient is negative and not equal to -1.
pub(crate) fn is_neg_coeff_mul(arena: &Arena, id: ExprId) -> bool {
    if let ExprNode::Mul(children) = arena.node(id)
        && children.len() >= 2
        && let Some(&first) = children.first()
        && let ExprNode::Num(nid) = arena.node(first)
    {
        let r = arena.num(*nid);
        return r.is_negative() && *r != -1;
    }
    false
}

// ═══════════════════════════════════════════════════════════════════════════
// Brackets of the two-dimensional notations (LaTeX, MathML)
// ═══════════════════════════════════════════════════════════════════════════

/// The notations that do not end by themselves: a sum, a limit, a derivative
/// reaches over the whole product behind its sign, and the rows of a case
/// distinction have a brace on the left only.
fn is_open_form(node: &ExprNode) -> bool {
    matches!(
        node,
        ExprNode::Sum(..)
            | ExprNode::Product_(..)
            | ExprNode::Limit(..)
            | ExprNode::Derivative(..)
            | ExprNode::Residue(..)
            | ExprNode::Integral(..)
            | ExprNode::DefiniteIntegral(..)
            | ExprNode::Piecewise(_)
    )
}

fn is_truth_valued(node: &ExprNode) -> bool {
    matches!(
        node,
        ExprNode::Gt(..)
            | ExprNode::Ge(..)
            | ExprNode::Eq_(..)
            | ExprNode::Ne(..)
            | ExprNode::And(_)
            | ExprNode::Or(_)
            | ExprNode::Not(_)
    )
}

/// Does the printed form of `id` begin with a minus sign?
fn begins_with_minus(arena: &Arena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Neg(_) | ExprNode::NegInfinity => true,
        ExprNode::Num(n) => arena.num(*n).is_negative(),
        ExprNode::Mul(_) => is_neg_one_mul(arena, id) || is_neg_coeff_mul(arena, id),
        _ => false,
    }
}

/// Does a factor of a product need brackets?  Sums do; what begins with a
/// minus sign or with the `!` of a subfactorial does unless it is the first;
/// what does not end by itself does unless it is the last: up to 0.65
/// `Product(k, k=1..n)*x` was written `\prod_{k=1}^{n} k x`.
pub(crate) fn factor_needs_brackets(arena: &Arena, id: ExprId, first: bool, last: bool) -> bool {
    let node = arena.node(id);
    matches!(node, ExprNode::Add(_))
        || is_truth_valued(node)
        || (!first
            && (begins_with_minus(arena, id)
                // `x f'(x)|_{x=5}`: the bar would reach over the `x` too.
                || matches!(node, ExprNode::Subs(..))
                || node.func_head() == Some(crate::base::func::Func::Subfactorial)))
        || (!last && is_open_form(node))
}

/// Does the base of a power need brackets?  `\sum_{k} k^{2}` is the sum of
/// the squares, not the square of the sum.
pub(crate) fn base_needs_brackets(arena: &Arena, id: ExprId) -> bool {
    use crate::base::func::Func;
    let node = arena.node(id);
    match node {
        ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Neg(_) | ExprNode::Pow(_, _) => true,
        ExprNode::Num(n) => {
            let r = arena.num(*n);
            r.is_negative() || !r.is_integer()
        }
        // An exponent behind `|_{x=5}` is an upper limit.
        ExprNode::NegInfinity | ExprNode::Subs(..) => true,
        _ => {
            is_open_form(node)
                || is_truth_valued(node)
                || matches!(
                    node.func_head(),
                    // `!n^2`, `ln Γ(x)^2`, and `x^{(n)}`, which has an exponent.
                    Some(Func::Subfactorial | Func::LogGamma | Func::RisingFactorial)
                )
        }
    }
}

/// Does a denominator `b` (of `b^(-1)`) need brackets?  `alone`: nothing else
/// stands under the bar, which then encloses what a power would not.
pub(crate) fn denominator_needs_brackets(arena: &Arena, id: ExprId, alone: bool) -> bool {
    match arena.node(id) {
        ExprNode::Add(_)
        | ExprNode::Mul(_)
        | ExprNode::Neg(_)
        | ExprNode::Pow(_, _)
        | ExprNode::Num(_) => base_needs_brackets(arena, id),
        _ => !alone && factor_needs_brackets(arena, id, false, false),
    }
}

/// Does the body of `\sum`, `\lim`, `d/dx` need brackets?  A sum does (up to
/// 0.65 `Sum(k + 1, k=1..n)` was `\sum_{k=1}^{n} k + 1`), and what begins
/// with a minus sign.
pub(crate) fn body_needs_brackets(arena: &Arena, id: ExprId) -> bool {
    let node = arena.node(id);
    matches!(node, ExprNode::Add(_)) || is_truth_valued(node) || begins_with_minus(arena, id)
}

/// Does the operand of a postfix `!` need brackets?
pub(crate) fn postfix_needs_brackets(arena: &Arena, id: ExprId) -> bool {
    let node = arena.node(id);
    !node.is_atom()
        || match node {
            ExprNode::Num(n) => {
                let r = arena.num(*n);
                r.is_negative() || !r.is_integer()
            }
            ExprNode::NegInfinity => true,
            _ => false,
        }
}

// ═══════════════════════════════════════════════════════════════════════════
// Mul rendering helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Check if `id` is Pow(base, negative_exponent).
/// Returns (base_id, positive_exponent_string) if so.
pub(crate) fn extract_negative_power(arena: &Arena, id: ExprId) -> Option<(ExprId, String)> {
    if let ExprNode::Pow(base, exp) = arena.node(id)
        && let ExprNode::Num(nid) = arena.node(*exp)
    {
        let r = arena.num(*nid);
        if r.is_negative() {
            let pos_r = -r.clone();
            if pos_r.is_integer() {
                let n = pos_r.trunc();
                return Some((*base, format!("{}", n)));
            } else {
                return Some((
                    *base,
                    format!("\\frac{{{}}}{{{}}}", pos_r.numer(), pos_r.denom()),
                ));
            }
        }
    }
    None
}

/// The variant name of a node for error messages (`"Sin"`, `"Integral"`,
/// …), taken from its `Debug` rendering.
pub(crate) fn describe(node: &crate::base::node::ExprNode) -> String {
    let dbg = format!("{node:?}");
    dbg.split(['(', ' ']).next().unwrap_or("node").to_string()
}

// ═══════════════════════════════════════════════════════════════════════════
// The size of a printed text
// ═══════════════════════════════════════════════════════════════════════════

// A shared part of a formula is stored once and written at every place it
// occurs: `e -> sin(e) + cos(e)`, 60 times, has 181 nodes in memory and some
// 10^19 characters in print.  So the size is asked before a text is formed.

/// The largest formula a printer writes, in nodes, a shared part counted at
/// every occurrence and a name or number of more than ten characters as one
/// node per ten.  Measured on `e -> sin(e) + cos(e)`, 21 times, 8.4 million
/// nodes: 29 million characters and 0.5 s of CPU as plain text, 80 million
/// and 1.8 s as LaTeX, 384 million and 3.9 s as MathML, 3.0 s for `pretty`.
/// The longest text of the golden corpus (200,000 formulas) has 72,959
/// characters.
pub(crate) const MAX_PRINTED_NODES: u64 = 10_000_000;

/// A formula of so few nodes is printed without a count: its names and
/// numbers are written no more often than this.
const FEW_NODES: u64 = 1_000;

/// The size of the text of the formulas `roots` together, when it is beyond
/// [`MAX_PRINTED_NODES`] (which says how it is counted; saturating).  The
/// count is linear in the distinct nodes.
pub(crate) fn beyond_print(arena: &Arena, roots: &[ExprId]) -> Option<u64> {
    let written = roots.iter().fold(0u64, |n, &r| {
        n.saturating_add(u64::from(arena.facts(r).tree_size))
    });
    if written <= FEW_NODES {
        return None;
    }
    let mut sizes: rustc_hash::FxHashMap<ExprId, u64> = rustc_hash::FxHashMap::default();
    let mut total = 0u64;
    for &root in roots {
        for id in crate::base::walk::post_order_ids(arena, root) {
            let node = arena.node(id);
            let mut size = match node {
                // 33 bits are ten digits.
                ExprNode::Num(n) => {
                    let q = arena.num(*n);
                    1 + (q.numer().bits() + q.denom().bits()) / 33
                }
                ExprNode::Symbol(s) | ExprNode::PhysicalConstant(s, _) => {
                    1 + u64::try_from(arena.symbol_name(*s).len() / 11).unwrap_or(u64::MAX)
                }
                _ => 1,
            };
            node.for_each_child(|c| {
                size = size.saturating_add(sizes.get(&c).copied().unwrap_or(1));
            });
            sizes.insert(id, size);
        }
        total = total.saturating_add(sizes.get(&root).copied().unwrap_or(1));
    }
    (total > MAX_PRINTED_NODES).then_some(total)
}

/// The size error of a printer that returns `Result`, for formulas beyond
/// [`MAX_PRINTED_NODES`].
pub(crate) fn check_printable(
    arena: &Arena,
    roots: &[ExprId],
    operation: &'static str,
) -> Result<(), SymplexError> {
    match beyond_print(arena, roots) {
        Some(size) => Err(SymplexError::size_limit(
            operation,
            LimitKind::ExpressionNodes,
            MAX_PRINTED_NODES,
            (size < u64::MAX).then_some(size),
        )),
        None => Ok(()),
    }
}

/// What a printer that cannot fail says of a formula of `size` nodes, beyond
/// [`MAX_PRINTED_NODES`].  The digest (the end of the sort key of a long
/// formula) tells two such formulas apart.
pub(crate) fn oversize_note(arena: &Arena, id: ExprId, size: u64) -> String {
    let digits = size.to_string();
    let (first, rest) = digits.split_at(1);
    let more = if size == u64::MAX { "more than " } else { "" };
    let key = arena.sort_key(id);
    let digest: String = key
        .iter()
        .skip(key.len().saturating_sub(8))
        .map(|b| format!("{b:02x}"))
        .collect();
    format!(
        "formula too large to print: {more}{first}.{}e{} nodes written out, the maximum is \
         {MAX_PRINTED_NODES}; digest {digest}",
        rest.get(..1).unwrap_or("0"),
        rest.len(),
    )
}
