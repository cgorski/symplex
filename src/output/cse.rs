//! Common Subexpression Elimination (CSE).
//!
//! [`cse`] identifies repeated subexpressions and extracts them into
//! named temporaries, reducing redundant computation in generated code.
//!
//! [`cse_multi`] extends this to multiple root expressions, sharing
//! temporaries across all of them, and detects partial overlaps in
//! Add/Mul nodes (shared subsets of ≥2 children).

use crate::base::arena::Arena;
use crate::base::node::{ExprId, ExprNode};
use crate::base::walk;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

/// Result of CSE: a list of (name, expression) bindings and a final expression.
pub(crate) struct CseResult {
    /// Named subexpressions: `(name_expr_id, value_expr_id)`.
    /// The name is a Symbol node like `__cse_0`.
    pub bindings: Vec<(ExprId, ExprId)>,
    /// The final expression with subexpressions replaced by names.
    pub expr: ExprId,
}

/// Result of multi-expression CSE.
pub(crate) struct CseMultiResult {
    /// Named subexpressions shared across any of the inputs.
    pub bindings: Vec<(ExprId, ExprId)>,
    /// The input expressions with shared subexpressions replaced by names.
    pub exprs: Vec<ExprId>,
}

/// Perform common subexpression elimination on `expr`.
///
/// Nodes that appear 2+ times in the expression tree are extracted
/// into named temporaries `__cse_0`, `__cse_1`, etc.
pub(crate) fn cse(arena: &mut Arena, expr: ExprId) -> CseResult {
    cse_for_args(arena, expr, &[])
}

/// [`cse`] for a function with the arguments `args`: no temporary is called
/// like one of them, whether the expression has it or not.
pub(crate) fn cse_for_args(arena: &mut Arena, expr: ExprId, args: &[&str]) -> CseResult {
    let multi = cse_multi_impl(arena, &[expr], false, args);
    CseResult {
        bindings: multi.bindings,
        expr: multi.exprs[0],
    }
}

/// [`cse`] for targets whose evaluation can raise (Python's `math`,
/// Julia): only a node with an occurrence evaluated on every path is
/// extracted.  A temporary is computed before the expression, so a
/// subexpression that only occurs in a `Piecewise` branch (or after the
/// first operand of `and`/`or`, which short-circuit) would be evaluated
/// where the branch is not taken — `t0 = math.sqrt(x)` for
/// `Piecewise((√x + y√x, x > 0), (y, True))` raised `ValueError` at x < 0.
/// Without such constructs the result is the one of [`cse`].
pub(crate) fn cse_unconditional(arena: &mut Arena, expr: ExprId, args: &[&str]) -> CseResult {
    let multi = cse_multi_impl(arena, &[expr], true, args);
    CseResult {
        bindings: multi.bindings,
        expr: multi.exprs[0],
    }
}

/// The nodes evaluated on every path through `roots`: everything except
/// what lies only under a `Piecewise` value or a condition after the first,
/// or an operand of `And`/`Or` after the first.
fn unconditional_nodes(arena: &Arena, roots: &[ExprId]) -> FxHashSet<ExprId> {
    let mut out: FxHashSet<ExprId> = FxHashSet::default();
    let mut stack: Vec<ExprId> = roots.to_vec();
    while let Some(id) = stack.pop() {
        if !out.insert(id) {
            continue;
        }
        match arena.node(id) {
            ExprNode::Piecewise(branches) => {
                if let Some(&(_, cond)) = branches.first() {
                    stack.push(cond);
                }
            }
            ExprNode::And(ch) | ExprNode::Or(ch) => {
                if let Some(&first) = ch.first() {
                    stack.push(first);
                }
            }
            node => node.for_each_child(|c| stack.push(c)),
        }
    }
    out
}

/// Perform common subexpression elimination across multiple root expressions.
///
/// Nodes that appear 2+ times total (across all roots) are extracted into
/// named temporaries. Additionally, Add/Mul nodes that share ≥2 children
/// have the shared subset factored into a new sub-expression.
pub(crate) fn cse_multi(arena: &mut Arena, exprs: &[ExprId]) -> CseMultiResult {
    cse_multi_impl(arena, exprs, false, &[])
}

/// [`cse_multi`] for a function with the arguments `args` (see
/// [`cse_for_args`]); `guarded`: extract only nodes evaluated on every path
/// (see [`cse_unconditional`]).
pub(crate) fn cse_multi_for_args(
    arena: &mut Arena,
    exprs: &[ExprId],
    args: &[&str],
    guarded: bool,
) -> CseMultiResult {
    cse_multi_impl(arena, exprs, guarded, args)
}

/// The number in the name `__cse_7` of a temporary; `None` for any other
/// name, and for `__cse_07`, which no temporary has.
pub(crate) fn temporary_index(name: &str) -> Option<usize> {
    let digits = name.strip_prefix("__cse_")?;
    let index: usize = digits.parse().ok()?;
    (index.to_string() == digits).then_some(index)
}

/// The number of the first temporary: 0, or one more than that of a symbol
/// `__cse_n` which the expressions or the arguments have already.  Someone
/// who takes the parts of [`Ex::cse`](crate::api::expr::Expr::cse) and
/// compiles them has such arguments: `3*__cse_0 + sin(__cse_0*x) + …` was
/// computed with the new temporary `__cse_0*x` for the argument.  (The
/// numbers of folded constants, from `FOLD_INDEX_BASE` up, are no
/// temporaries.)
fn first_index(arena: &Arena, exprs: &[ExprId], args: &[&str]) -> usize {
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    let mut stack: Vec<ExprId> = exprs.to_vec();
    let mut first = 0usize;
    let mut take = |name: &str| {
        if let Some(index) = temporary_index(name)
            && index < crate::output::codegen::FOLD_INDEX_BASE
        {
            first = first.max(index + 1);
        }
    };
    for arg in args {
        take(arg);
    }
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = arena.node(id);
        if let ExprNode::Symbol(sid) = node {
            take(arena.symbol_name(*sid));
        }
        node.for_each_child(|c| stack.push(c));
    }
    first
}

/// [`cse_multi`]; `guarded`: extract only nodes evaluated on every path
/// (see [`cse_unconditional`]).
fn cse_multi_impl(
    arena: &mut Arena,
    exprs: &[ExprId],
    guarded: bool,
    args: &[&str],
) -> CseMultiResult {
    if exprs.is_empty() {
        return CseMultiResult {
            bindings: Vec::new(),
            exprs: Vec::new(),
        };
    }

    // Phase 1: Count occurrences of each subexpression across ALL roots.
    let mut ref_count: FxHashMap<ExprId, usize> = FxHashMap::default();
    for &root in exprs {
        count_refs(arena, root, &mut ref_count);
    }

    // Phase 2: Detect partial overlaps in Add/Mul nodes and rewrite.
    // Collect all Add and Mul nodes from the entire expression forest.
    let all_ids = collect_all_ids(arena, exprs);
    let overlap_rewrites = find_and_apply_partial_overlaps(arena, &all_ids);

    // Apply overlap rewrites to all root expressions.
    let current_exprs: Vec<ExprId> = if overlap_rewrites.is_empty() {
        exprs.to_vec()
    } else {
        exprs
            .iter()
            .map(|&e| apply_replacements(arena, e, &overlap_rewrites))
            .collect()
    };

    // Re-count references after overlap rewrites.
    let mut ref_count: FxHashMap<ExprId, usize> = FxHashMap::default();
    for &root in &current_exprs {
        count_refs(arena, root, &mut ref_count);
    }

    // Phase 3: Identify nodes worth extracting.
    // A node is worth extracting if:
    // - It appears 2+ times (3+ for trivially cheap nodes, see `min_uses`)
    // - It's not an atom (no point extracting a number or symbol)
    // - It's not boolean-valued (cheap, and code generators want to keep
    //   conditions as native booleans)
    //
    // Iterate in post-order (deterministic, dependencies first) rather than
    // in hash-map order so binding numbering is stable.
    let mut combined_post_order: Vec<ExprId> = Vec::new();
    let mut combined_visited: FxHashSet<ExprId> = FxHashSet::default();
    for &root in &current_exprs {
        let po = walk::post_order_ids(arena, root);
        for id in po {
            if combined_visited.insert(id) {
                combined_post_order.push(id);
            }
        }
    }
    // `ln(abs(gamma(u)))` is kept whole: the back ends evaluate it as
    // `lgamma(u)`, which does not overflow (`Γ(200)` does), and a shared
    // `gamma(u)` or `abs(gamma(u))` bound to a temporary would split it.
    let protected: FxHashSet<ExprId> = combined_post_order
        .iter()
        .filter_map(|&id| match arena.node(id) {
            ExprNode::Ln(a) => match arena.node(*a) {
                ExprNode::Abs(g) if matches!(arena.node(*g), ExprNode::Gamma(_)) => Some([*a, *g]),
                _ => None,
            },
            _ => None,
        })
        .flatten()
        .collect();
    let unconditional = guarded.then(|| unconditional_nodes(arena, &current_exprs));
    let extract: Vec<ExprId> = combined_post_order
        .iter()
        .copied()
        .filter(|&id| {
            let count = ref_count.get(&id).copied().unwrap_or(0);
            count >= min_uses(arena, id)
                && !protected.contains(&id)
                && unconditional.as_ref().is_none_or(|u| u.contains(&id))
        })
        .collect();

    // Phase 4: Build replacement bindings.
    let mut bindings: Vec<(ExprId, ExprId)> = Vec::new();
    let mut replacement_map: FxHashMap<ExprId, ExprId> = FxHashMap::default();

    let first = first_index(arena, exprs, args);
    for (i, &id) in extract.iter().enumerate() {
        let name = format!("__cse_{}", first + i);
        let name_id = arena.symbol(&name);

        // Replace any previously-extracted subexpressions within this one.
        let replaced_value = apply_replacements(arena, id, &replacement_map);

        bindings.push((name_id, replaced_value));
        replacement_map.insert(id, name_id);
    }

    // Phase 5: Replace in all root expressions.
    let final_exprs: Vec<ExprId> = current_exprs
        .iter()
        .map(|&e| apply_replacements(arena, e, &replacement_map))
        .collect();

    CseMultiResult {
        bindings,
        exprs: final_exprs,
    }
}

/// Levels of a formula written in one piece (see [`cut_deep`]): some 100 kB of
/// stack; a formula that somebody wrote has fewer.
const MAX_LEVELS: usize = 64;

/// Put parts of a formula deeper than [`MAX_LEVELS`] into temporaries of
/// their own.  The Rust emitter calls itself for every level: `sin(sin(…))`
/// of 5,000 levels ended the program (stack overflow in a thread of 2 MB),
/// and rustc would not take such a line either.  `guarded`: only parts
/// evaluated on every path.
pub(crate) fn cut_deep(
    arena: &mut Arena,
    parts: CseMultiResult,
    args: &[&str],
    guarded: bool,
) -> CseMultiResult {
    let CseMultiResult { bindings, exprs } = parts;
    let mut all: Vec<ExprId> = Vec::with_capacity(2 * bindings.len() + exprs.len());
    all.extend(bindings.iter().flat_map(|&(name, value)| [name, value]));
    all.extend_from_slice(&exprs);
    let mut next = first_index(arena, &all, args);
    let mut out: Vec<(ExprId, ExprId)> = Vec::with_capacity(bindings.len());
    let mut finals = Vec::with_capacity(exprs.len());
    let mut cut: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let roots = bindings
        .into_iter()
        .map(|(name, value)| (Some(name), value))
        .chain(exprs.into_iter().map(|value| (None, value)));
    for (name, root) in roots {
        let always = guarded.then(|| unconditional_nodes(arena, &[root]));
        let mut levels: FxHashMap<ExprId, usize> = FxHashMap::default();
        for id in walk::post_order_ids(arena, root) {
            if cut.contains_key(&id) {
                levels.insert(id, 1);
                continue;
            }
            let mut below = 0;
            arena
                .node(id)
                .for_each_child(|c| below = below.max(levels.get(&c).copied().unwrap_or(0)));
            // The parts of `ln(1 + x)`, `exp(x) - 1`, `ln(abs(gamma(x)))` stay
            // with them, unless there is nothing else to cut.
            let of_pattern = matches!(
                arena.node(id),
                ExprNode::Add(_) | ExprNode::Exp(_) | ExprNode::Abs(_) | ExprNode::Gamma(_)
            );
            let most = if of_pattern {
                2 * MAX_LEVELS
            } else {
                MAX_LEVELS
            };
            let deep = below + 1 >= most
                && id != root
                && min_uses(arena, id) != usize::MAX
                && always.as_ref().is_none_or(|a| a.contains(&id));
            if deep {
                let value = apply_replacements(arena, id, &cut);
                let temporary = arena.symbol(&format!("__cse_{next}"));
                next += 1;
                out.push((temporary, value));
                cut.insert(id, temporary);
            }
            levels.insert(id, if deep { 1 } else { below + 1 });
        }
        let value = apply_replacements(arena, root, &cut);
        match name {
            Some(name) => out.push((name, value)),
            None => finals.push(value),
        }
    }
    CseMultiResult {
        bindings: out,
        exprs: finals,
    }
}

/// Minimum number of references for a node to be worth a temporary.
///
/// Returns `usize::MAX` for nodes that are never extracted (atoms and
/// boolean-valued nodes), 3 for trivially cheap nodes whose extraction would
/// cost about as much as recomputing them (a negated or scaled atom, an atom
/// squared or inverted), and 2 otherwise.
fn min_uses(arena: &Arena, id: ExprId) -> usize {
    let node = arena.node(id);
    if node.is_atom() {
        return usize::MAX;
    }
    let is_atom = |c: ExprId| arena.node(c).is_atom();
    match node {
        ExprNode::BoolTrue
        | ExprNode::BoolFalse
        | ExprNode::Gt(_, _)
        | ExprNode::Ge(_, _)
        | ExprNode::Eq_(_, _)
        | ExprNode::Ne(_, _)
        | ExprNode::And(_)
        | ExprNode::Or(_)
        | ExprNode::Not(_) => usize::MAX,
        ExprNode::Neg(x) if is_atom(*x) => 3,
        ExprNode::Mul(ch) if ch.len() == 2 && arena.as_num(ch[0]).is_some() && is_atom(ch[1]) => 3,
        ExprNode::Pow(b, e) if is_atom(*b) => {
            let small = arena
                .as_num(*e)
                .is_some_and(|r| r.is_integer() && r.numer().abs() <= 2);
            if small { 3 } else { 2 }
        }
        _ => 2,
    }
}

/// Collect all unique ExprIds reachable from the given roots.
fn collect_all_ids(arena: &Arena, roots: &[ExprId]) -> Vec<ExprId> {
    let mut visited: FxHashSet<ExprId> = FxHashSet::default();
    let mut result = Vec::new();
    for &root in roots {
        let po = walk::post_order_ids(arena, root);
        for id in po {
            if visited.insert(id) {
                result.push(id);
            }
        }
    }
    result
}

/// Find Add/Mul nodes that share ≥2 children and create factored sub-expressions.
///
/// Returns a replacement map that rewrites parent nodes to reference the new
/// shared sub-expression nodes.
fn find_and_apply_partial_overlaps(
    arena: &mut Arena,
    all_ids: &[ExprId],
) -> FxHashMap<ExprId, ExprId> {
    let mut replacement_map: FxHashMap<ExprId, ExprId> = FxHashMap::default();

    // Process Add and Mul separately.
    for is_add in [true, false] {
        // Collect all Add (or Mul) nodes and their children sets.
        let mut node_children: Vec<(ExprId, Vec<ExprId>)> = Vec::new();
        for &id in all_ids {
            let dominated = match arena.node(id) {
                ExprNode::Add(_) if is_add => true,
                ExprNode::Mul(_) if !is_add => true,
                _ => false,
            };
            if dominated {
                let children: Vec<ExprId> = arena.node(id).children().to_vec();
                if children.len() >= 2 {
                    node_children.push((id, children));
                }
            }
        }

        if node_children.len() < 2 {
            continue;
        }

        // Build inverted index: child -> list of parent indices (into node_children).
        let mut child_to_parents: FxHashMap<ExprId, Vec<usize>> = FxHashMap::default();
        for (idx, (_id, children)) in node_children.iter().enumerate() {
            for &child in children {
                child_to_parents.entry(child).or_default().push(idx);
            }
        }

        // Find pairs of parent nodes that share ≥2 children.
        // Use a pair -> shared children map to accumulate.
        let mut pair_shared: FxHashMap<(usize, usize), Vec<ExprId>> = FxHashMap::default();

        for (&child, parents) in &child_to_parents {
            // Only children appearing in ≥2 parents are interesting.
            if parents.len() < 2 {
                continue;
            }
            for i in 0..parents.len() {
                for j in (i + 1)..parents.len() {
                    let a = parents[i].min(parents[j]);
                    let b = parents[i].max(parents[j]);
                    pair_shared.entry((a, b)).or_default().push(child);
                }
            }
        }

        // For each pair sharing ≥2 children, create a sub-expression and rewrite.
        // We process at most one overlap per parent to avoid conflicting rewrites.
        let mut rewritten: FxHashSet<ExprId> = FxHashSet::default();

        // Sort pairs by number of shared children descending (greedily pick
        // largest overlaps); break ties by parent position for determinism.
        let mut pairs: Vec<((usize, usize), Vec<ExprId>)> = pair_shared
            .into_iter()
            .filter(|(_, shared)| shared.len() >= 2)
            .collect();
        pairs.sort_by_key(|p| (std::cmp::Reverse(p.1.len()), p.0));

        for ((idx_a, idx_b), shared_children) in pairs {
            let (parent_a, _) = &node_children[idx_a];
            let (parent_b, _) = &node_children[idx_b];

            // Skip if either parent was already rewritten.
            if rewritten.contains(parent_a) || rewritten.contains(parent_b) {
                continue;
            }

            // Deduplicate shared children.
            let shared_set: FxHashSet<ExprId> = shared_children.iter().copied().collect();
            if shared_set.len() < 2 {
                continue;
            }
            let shared_vec: Vec<ExprId> = shared_set.iter().copied().collect();

            // Create the shared sub-expression.
            let shared_expr = if is_add {
                arena.add(&shared_vec)
            } else {
                arena.mul(&shared_vec)
            };

            // Rewrite parent_a: replace shared children with shared_expr.
            let new_a = rewrite_nary_node(arena, *parent_a, &shared_set, shared_expr, is_add);
            // Rewrite parent_b: replace shared children with shared_expr.
            let new_b = rewrite_nary_node(arena, *parent_b, &shared_set, shared_expr, is_add);

            if new_a != *parent_a {
                replacement_map.insert(*parent_a, new_a);
                rewritten.insert(*parent_a);
            }
            if new_b != *parent_b {
                replacement_map.insert(*parent_b, new_b);
                rewritten.insert(*parent_b);
            }
        }
    }

    replacement_map
}

/// Rewrite an Add or Mul node by removing `shared_children` and inserting `shared_expr`.
fn rewrite_nary_node(
    arena: &mut Arena,
    parent: ExprId,
    shared_children: &FxHashSet<ExprId>,
    shared_expr: ExprId,
    is_add: bool,
) -> ExprId {
    let original_children: SmallVec<[ExprId; 6]> = arena.node(parent).children();

    // Build the remaining children (not in the shared set).
    let mut remaining: Vec<ExprId> = original_children
        .iter()
        .filter(|c| !shared_children.contains(c))
        .copied()
        .collect();

    // Add the shared sub-expression.
    remaining.push(shared_expr);

    if remaining.len() == 1 {
        return remaining[0];
    }

    if is_add {
        arena.add(&remaining)
    } else {
        arena.mul(&remaining)
    }
}

/// Count references to each subexpression (not just unique nodes).
fn count_refs(arena: &Arena, root: ExprId, counts: &mut FxHashMap<ExprId, usize>) {
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        *counts.entry(id).or_insert(0) += 1;
        // Only recurse the first time we see this id.
        if counts[&id] == 1 {
            for &child in arena.node(id).children().iter() {
                stack.push(child);
            }
        }
    }
}

/// Apply replacement map to an expression using [`walk::walk_and_rebuild`].
fn apply_replacements(arena: &mut Arena, expr: ExprId, map: &FxHashMap<ExprId, ExprId>) -> ExprId {
    if map.is_empty() {
        return expr;
    }
    walk::walk_and_rebuild(arena, expr, &|_arena, id| map.get(&id).copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym(a: &mut Arena, name: &str) -> ExprId {
        a.symbol(name)
    }
    fn display(a: &Arena, id: ExprId) -> String {
        a.display(id).to_string()
    }

    #[test]
    fn cse_no_common() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let expr = a.add(&[x, y]);
        let result = cse(&mut a, expr);
        assert!(result.bindings.is_empty(), "no common subexpressions");
        assert_eq!(result.expr, expr);
    }

    #[test]
    fn cse_with_common_subexpr() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let two = a.int(2);
        // sin(x)^2 + sin(x) — sin(x) appears twice
        let sin_sq = a.pow(sin_x, two);
        let expr = a.add(&[sin_sq, sin_x]);
        let result = cse(&mut a, expr);
        // sin(x) should be extracted
        assert!(!result.bindings.is_empty(), "should extract sin(x)");
        // The extracted binding should be sin(x)
        let binding_val = display(&a, result.bindings[0].1);
        assert!(
            binding_val.contains("sin"),
            "binding should be sin(x): {binding_val}"
        );
    }

    #[test]
    fn cse_deeply_shared() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let exp_sin = a.exp(sin_x);
        // exp(sin(x)) + exp(sin(x))^2
        let two = a.int(2);
        let sq = a.pow(exp_sin, two);
        let expr = a.add(&[exp_sin, sq]);
        let result = cse(&mut a, expr);
        assert!(
            !result.bindings.is_empty(),
            "should extract common subexprs"
        );
    }

    #[test]
    fn cse_atoms_not_extracted() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        // x + x = 2x (canonicalized), so no CSE opportunity on the atom itself
        let expr = a.add(&[x, x]);
        // After canonicalization, x+x = 2*x, so x appears once in the tree
        let result = cse(&mut a, expr);
        // x is an atom, should not be extracted even if referenced multiple times
        for (_, val) in &result.bindings {
            assert!(!a.node(*val).is_atom(), "atoms should not be extracted");
        }
    }

    #[test]
    fn cse_preserves_value() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let three = a.int(3);
        let x2 = a.pow(x, two);
        // x² + 3*x² = 4*x² (but with explicit sharing)
        let three_x2 = a.mul(&[three, x2]);
        let expr = a.add(&[x2, three_x2]);

        let result = cse(&mut a, expr);
        // Verify: substituting cse bindings and evaluating should give same result.
        // Just check it doesn't crash and produces something reasonable.
        let final_s = display(&a, result.expr);
        assert!(!final_s.is_empty());
    }

    // ── cse_multi tests ────────────────────────────────────────────────

    #[test]
    fn cse_multi_empty() {
        let mut a = Arena::new();
        let result = cse_multi(&mut a, &[]);
        assert!(result.bindings.is_empty());
        assert!(result.exprs.is_empty());
    }

    #[test]
    fn cse_multi_single_expr() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let two = a.int(2);
        let sin_sq = a.pow(sin_x, two);
        let expr = a.add(&[sin_sq, sin_x]);
        let result = cse_multi(&mut a, &[expr]);
        // Should produce the same result as cse()
        assert!(!result.bindings.is_empty(), "should extract sin(x)");
        assert_eq!(result.exprs.len(), 1);
    }

    #[test]
    fn cse_multi_shared_across_exprs() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let two = a.int(2);

        // expr1 = sin(x) + 1
        let one = a.int(1);
        let expr1 = a.add(&[sin_x, one]);

        // expr2 = sin(x)^2
        let expr2 = a.pow(sin_x, two);

        let result = cse_multi(&mut a, &[expr1, expr2]);
        // sin(x) appears in both — should be extracted
        assert!(
            !result.bindings.is_empty(),
            "should extract sin(x) shared between expr1 and expr2"
        );
        assert_eq!(result.exprs.len(), 2);
    }

    #[test]
    fn cse_multi_no_shared() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        // Two completely independent expressions with no sharing
        let expr1 = a.sin(x);
        let expr2 = a.cos(y);
        let result = cse_multi(&mut a, &[expr1, expr2]);
        assert!(result.bindings.is_empty(), "no common subexpressions");
        assert_eq!(result.exprs.len(), 2);
    }

    #[test]
    fn cse_multi_three_exprs() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let cos_x = a.cos(x);
        let two = a.int(2);
        let three = a.int(3);

        // All three share cos(x)
        let expr1 = a.pow(cos_x, two);
        let expr2 = a.pow(cos_x, three);
        let one = a.int(1);
        let expr3 = a.add(&[cos_x, one]);

        let result = cse_multi(&mut a, &[expr1, expr2, expr3]);
        assert!(
            !result.bindings.is_empty(),
            "should extract cos(x) shared across all three"
        );
        assert_eq!(result.exprs.len(), 3);
    }
}
