//! Polynomial system solving via Gröbner bases.
//!
//! Pipeline: grevlex Buchberger → FGLM to lex → back-substitution.
//!
//! This module also re-exports the other system solvers so that they are
//! reachable from one place: [`linsolve`] / [`linsolve_matrix`] for linear
//! systems and [`solve_numeric_system`] for Newton iteration.

pub use crate::api::expr_solve_ext::{
    GeneralSolution, LinearSolution, NewtonOpts, ZeroForm, linsolve, linsolve_matrix,
    solve_numeric_system, solve_numeric_system_with,
};

use crate::base::arena::Arena;
use crate::poly::groebner;
use crate::poly::multipoly::*;
use num_bigint::BigInt;
use num_rational::Ratio;
use num_traits::Zero;

use crate::api::expr::Ex;
use crate::base::errors::SymplexError;
use crate::base::node::{ExprId, ExprNode};
use crate::base::walk;
use rustc_hash::FxHashMap;

/// Solve a system of multivariate polynomial equations over ℚ.
///
/// Given polynomials p₁, …, pₖ in ℚ[x₀, …, x_{n-1}], finds all common
/// rational roots: points (a₀, …, a_{n-1}) ∈ ℚⁿ with pᵢ(a) = 0 for all i.
///
/// # Algorithm
///
/// 1. Compute a grevlex Gröbner basis (Buchberger).
/// 2. Convert to lex ordering via FGLM (requires zero-dimensional ideal).
/// 3. Back-substitute using the triangular structure of the lex basis.
///
/// # Returns
///
/// - `Ok(solutions)` where each solution is a vector `[x₀, x₁, …, x_{n-1}]`.
///   An empty vec means the system is inconsistent (no rational solutions).
/// - `Err(msg)` if the ideal is not zero-dimensional (infinitely many solutions),
///   or if a Gröbner basis needs more than its work budget
///   ([`try_groebner_basis`](crate::groebner::try_groebner_basis); up to
///   0.60.0 such a call did not return).
pub fn solve_polynomial_system(
    polys: &[MultiPoly<GrevLex>],
) -> Result<Vec<Vec<Ratio<BigInt>>>, String> {
    if polys.is_empty() {
        return Ok(vec![vec![]]);
    }

    let nonzero: Vec<_> = polys.iter().filter(|p| !p.is_zero()).cloned().collect();
    if nonzero.is_empty() {
        return Ok(vec![vec![]]);
    }

    let num_vars = nonzero[0].num_vars();
    if num_vars == 0 {
        // Constant polynomials — check if any is nonzero
        for p in &nonzero {
            if !p.is_zero() {
                return Ok(vec![]); // inconsistent
            }
        }
        return Ok(vec![vec![]]);
    }

    // Step 1: Compute grevlex Gröbner basis
    let grevlex_gb = groebner::try_groebner_basis(&nonzero).map_err(|e| e.to_string())?;

    if grevlex_gb.is_empty() {
        // Ideal is {0}, every point is a solution — not zero-dimensional
        return Err("trivial ideal: system is underdetermined".into());
    }

    // Step 2: Check for inconsistency (basis contains a nonzero constant)
    for p in &grevlex_gb {
        if let Some(0) = p.total_degree() {
            // Nonzero constant in basis → ideal = whole ring → no solutions
            return Ok(vec![]);
        }
    }

    // Step 3: Check zero-dimensionality
    if !groebner::is_zero_dimensional(&grevlex_gb) {
        return Err("ideal is not zero-dimensional: infinitely many solutions".into());
    }

    // Step 4: FGLM to lex ordering
    let lex_gb = groebner::try_groebner_basis_lex(&nonzero).map_err(|e| e.to_string())?;

    if lex_gb.is_empty() {
        return Ok(vec![]);
    }

    // Step 5: Back-substitute
    solve_triangular(&lex_gb, num_vars)
}

/// Back-substitute through a lex Gröbner basis to find all rational solutions.
///
/// In lex order with x₀ > x₁ > … > x_{n-1}, the basis has a triangular
/// structure. The last element is univariate in x_{n-1}. We find its rational
/// roots, substitute each back, and recurse.
fn solve_triangular(
    basis: &[MultiPoly<Lex>],
    num_vars: usize,
) -> Result<Vec<Vec<Ratio<BigInt>>>, String> {
    if num_vars == 0 {
        return Ok(vec![vec![]]);
    }
    if basis.is_empty() {
        // No constraints — underdetermined for this sub-problem.
        // Return empty; a zero-dimensional system shouldn't reach here.
        return Ok(vec![vec![]]);
    }

    let last_var = num_vars - 1;

    // The polynomials that involve only x_{last_var}: a value of x_{last_var}
    // must be a common root of all of them, i.e. a root of their gcd, and a
    // non-zero constant (left by an earlier substitution) means this branch
    // has no solution.  Before, the roots of the first such polynomial were
    // taken alone: `x² − 1, y² − 1, (x − 1)(y − 1)` gave the non-solution
    // `(−1, −1)` (at `y = −1` the lex basis holds `x² − 1` and `−2x + 2`).
    let mut common: Option<crate::poly::Poly> = None;
    for p in basis {
        if p.is_zero()
            || !p.terms().all(|(exp, _)| {
                exp.iter()
                    .enumerate()
                    .all(|(i, &e)| i == last_var || e == 0)
            })
        {
            continue;
        }
        let Some(u) = univariate_in(p, last_var) else {
            return Err("a univariate basis element beyond the dense degree cap".into());
        };
        if u.degree() == Some(0) {
            return Ok(vec![]);
        }
        common = Some(match common {
            None => u,
            Some(g) => crate::poly::Poly::gcd(&g, &u),
        });
    }

    let Some(univariate) = common else {
        return Err(format!(
            "no univariate polynomial found in variable {last_var} for back-substitution"
        ));
    };

    // Find rational roots of the univariate polynomial
    let roots = rational_roots_of_poly(&univariate);

    let mut all_solutions = Vec::new();

    for root in &roots {
        if num_vars == 1 {
            // Base case: single variable
            all_solutions.push(vec![root.clone()]);
        } else {
            // Substitute this root into all basis elements.
            // MultiPoly::substitute removes the variable dimension and shifts
            // higher indices down. Since last_var is the last index, no
            // shifting occurs for variables 0..last_var-1.
            let reduced: Vec<MultiPoly<Lex>> = basis
                .iter()
                .map(|p| p.substitute(last_var, root))
                .filter(|p| !p.is_zero())
                .collect();

            match solve_triangular(&reduced, num_vars - 1) {
                Ok(sub_sols) => {
                    for mut sol in sub_sols {
                        // sol has values for variables 0..last_var-1
                        // Append the root for variable last_var
                        sol.push(root.clone());
                        all_solutions.push(sol);
                    }
                }
                Err(_) => {
                    // This root doesn't extend to a full solution; skip.
                    continue;
                }
            }
        }
    }

    Ok(all_solutions)
}

/// A multivariate polynomial that only involves `var_idx`, as a dense
/// univariate polynomial; `None` beyond degree
/// [`MAX_DENSE_DEGREE`](crate::base::cast::MAX_DENSE_DEGREE).
fn univariate_in(poly: &MultiPoly<Lex>, var_idx: usize) -> Option<crate::poly::Poly> {
    let max_deg = poly.terms().map(|(exp, _)| exp[var_idx]).max().unwrap_or(0);
    let len = crate::base::cast::bounded_len(max_deg, crate::base::cast::MAX_DENSE_DEGREE)? + 1;
    let mut coeffs = vec![Ratio::<BigInt>::zero(); len];
    for (exp, coeff) in poly.terms() {
        coeffs[exp[var_idx] as usize] += coeff;
    }
    Some(crate::poly::Poly::from_coeffs(coeffs))
}

/// Find all rational roots of a univariate polynomial: the linear factors
/// of its factorisation over ℤ.
///
/// Before 0.31 the candidates `p/q` of the rational root theorem were
/// enumerated from the divisors of the constant term and the leading
/// coefficient read as `i64` and capped at `MAX_DIVISOR_COEFFICIENT`: a
/// root beyond the cap was missed, and a constant term beyond `i64` read as
/// `0`, so the roots of `(p(y) − p(0))/y` were returned unchecked (`0` for
/// `y² − 2⁷¹`).
fn rational_roots_of_poly(poly: &crate::poly::Poly) -> Vec<Ratio<BigInt>> {
    if poly.is_zero() || poly.is_constant() {
        return vec![];
    }
    let (_, factors) = poly.factor_over_z();
    let mut roots = Vec::new();
    for (f, _) in factors {
        if f.degree() == Some(1) {
            let r = -f.coeff(0) / f.coeff(1);
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
    }
    roots
}

/// Return all positive divisors of `n` (including 1 and n itself).
#[cfg(test)]
///
/// Returns `[1]` for n = 0.
fn divisors(n: i64) -> Vec<i64> {
    if n == 0 {
        return vec![1];
    }
    let n = n.abs();
    let mut result = Vec::new();
    let mut d = 1i64;
    while d * d <= n {
        if n % d == 0 {
            result.push(d);
            if d != n / d {
                result.push(n / d);
            }
        }
        d += 1;
    }
    result.sort();
    result
}

// ═══════════════════════════════════════════════════════════════════════════
// Symbolic expression → MultiPoly bridge
// ═══════════════════════════════════════════════════════════════════════════

/// Convert a symbolic expression to a multivariate polynomial.
///
/// `var_map` maps each variable's [`ExprId`] to its column index in the
/// exponent vector.  Returns `None` if the expression is not polynomial
/// in the listed variables (e.g. contains `sin`, fractional powers, or
/// symbols not in `var_map`).
fn expr_to_multipoly(
    arena: &crate::base::arena::Arena,
    expr: ExprId,
    num_vars: usize,
    var_map: &FxHashMap<ExprId, usize>,
) -> Option<MultiPoly<GrevLex>> {
    // Trivial case: the expression is one of the variables.
    if let Some(&idx) = var_map.get(&expr) {
        return Some(MultiPoly::var(num_vars, idx));
    }

    let post_order = walk::post_order_ids(arena, expr);
    let mut cache: FxHashMap<ExprId, MultiPoly<GrevLex>> = FxHashMap::default();

    for &id in &post_order {
        let poly = convert_node_multi(arena, id, num_vars, var_map, &cache)?;
        cache.insert(id, poly);
    }

    cache.remove(&expr)
}

/// Convert a single expression node to a [`MultiPoly`], using previously
/// converted children from `cache`.
fn convert_node_multi(
    arena: &crate::base::arena::Arena,
    id: ExprId,
    num_vars: usize,
    var_map: &FxHashMap<ExprId, usize>,
    cache: &FxHashMap<ExprId, MultiPoly<GrevLex>>,
) -> Option<MultiPoly<GrevLex>> {
    // The variable itself.
    if let Some(&idx) = var_map.get(&id) {
        return Some(MultiPoly::var(num_vars, idx));
    }

    let node = arena.node(id);

    match node {
        // Numeric literal → constant polynomial.
        ExprNode::Num(nid) => {
            let r = arena.num(*nid).clone();
            Some(MultiPoly::constant(num_vars, r))
        }

        // Symbol not in var_map — cannot represent as polynomial.
        ExprNode::Symbol(_) => None,

        // Add: sum of child polynomials.
        ExprNode::Add(children) => {
            let mut result = MultiPoly::zero(num_vars);
            for &child in children.iter() {
                let child_poly = cache.get(&child)?;
                result = result.add(child_poly);
            }
            Some(result)
        }

        // Mul: product of child polynomials.
        ExprNode::Mul(children) => {
            let mut result = MultiPoly::from_int(num_vars, 1);
            for &child in children.iter() {
                let child_poly = cache.get(&child)?;
                result = result.mul(child_poly);
            }
            Some(result)
        }

        // Pow: base^exp where exp must be a non-negative integer constant.
        ExprNode::Pow(base, exp) => {
            let base_poly = cache.get(base)?;

            // Exponent must not be one of the solve-variables.
            if var_map.contains_key(exp) {
                return None;
            }

            let exp_val = match arena.node(*exp) {
                ExprNode::Num(nid) => arena.num(*nid).clone(),
                _ => return None,
            };
            if !exp_val.is_integer() {
                return None;
            }
            let n: u32 = exp_val.to_integer().try_into().ok()?;
            // The degree cap of the univariate conversion: `x^1000000000`
            // was a billion multiplications (`solve_system_ex` hung).
            let cap = crate::poly::polybridge::MAX_EXPR_POLY_DEGREE;
            let base_degree = base_poly.total_degree().unwrap_or(0) as usize;
            if n as usize > cap || base_degree.checked_mul(n as usize)? > cap {
                return None;
            }
            base_poly.try_pow(n)
        }

        // Neg: negate the child polynomial.
        ExprNode::Neg(inner_id) => {
            let inner_poly = cache.get(inner_id)?;
            let neg_one = MultiPoly::from_int(num_vars, -1);
            Some(neg_one.mul(inner_poly))
        }

        // Everything else is not polynomial.
        _ => None,
    }
}

/// Solve a system of polynomial equations given as symbolic expressions.
///
/// Converts each expression to a multivariate polynomial over ℚ, computes
/// a lex Gröbner basis (grevlex Buchberger + FGLM), and back-substitutes
/// through its triangular structure.  The univariate polynomial in the
/// last variable is solved with the full univariate solver (exact
/// radicals through degree 4, all roots of `xⁿ = c`, `RootOf` beyond),
/// each root is substituted into the remaining basis elements, and the
/// process repeats for the next variable — so **algebraic** (not just
/// rational) solutions are found.  Every value is simplified.
///
/// The result is complete: the number of distinct complex solutions is
/// computed exactly (the dimension of the quotient algebra of the radical
/// ideal) and compared with the tuples found.  When back-substitution
/// falls short — a fibre polynomial with algebraic coefficients that the
/// univariate solver cannot solve, or a solution it cannot verify — every
/// solution is taken from the rational univariate representation instead:
/// one coordinate (or a small integer combination of them) is
/// `RootOf(q, k)` for the irreducible factors `q` of its eliminant, and the
/// other coordinates are polynomials in it.  Before 0.39 such solutions
/// were dropped silently (`y² = 2, x³ + yx + 1 = 0` gave no solution).
/// Systems of more than 512 solutions (counted with multiplicity) are not
/// certified this way.
///
/// Linear systems are delegated to [`linsolve`].
///
/// The solutions are those in the declared domains of the variables, as
/// SymPy's `solve` checks the assumptions of each symbol: a tuple with a
/// coordinate that certainly violates an assumption of its variable is
/// left out (`x, y` positive: `x² + y² = 2, y = x` gives `(1, 1)` only),
/// one whose membership is not decided is kept.  Up to 0.42 the
/// assumptions were ignored (`(1, 1), (−1, −1)`).
///
/// # Arguments
///
/// * `eqs` — slice of symbolic expressions, each treated as `expr = 0`.
/// * `vars` — slice of symbolic variables to solve for.
///
/// # Returns
///
/// A vector of solution vectors.  Each inner vector has one entry per
/// variable in `vars`, in the same order.  An empty outer vector means
/// the system is inconsistent (no solutions).
///
/// # Errors
///
/// - [`SymplexError::ComputationFailed`] if an expression is not
///   polynomial in the given variables.
/// - [`SymplexError::InfiniteSolutions`] if the ideal is
///   positive-dimensional (infinitely many solutions), e.g. an
///   under-determined system.
/// - [`SymplexError::ComputationFailed`] if the system has more than 2048
///   solutions counted with multiplicity, or (not observed) no separating
///   linear form is found for the univariate representation.
///   Powers above the 10,000th of a variable make an equation
///   non-polynomial for this routine, as for the univariate conversions.
/// - [`SymplexError::BudgetExhausted`] of kind
///   [`BudgetKind::GroebnerBasis`](crate::BudgetKind::GroebnerBasis) if a
///   Gröbner basis of the system needs more than its work budget (the
///   cyclic system in six variables; up to 0.60.0 such a call did not
///   return).
///
/// # Example
///
/// ```
/// use symplex::prelude::*;
/// use symplex::polysys::solve_system_ex;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let y = ctx.symbol("y");
/// // Circle ∩ line: x² + y² = 1, y = x  →  (±1/√2, ±1/√2)
/// let solutions = solve_system_ex(
///     &[&x.powi(2) + &y.powi(2) - 1, &y - &x],
///     &[x.clone(), y.clone()],
/// ).unwrap();
/// assert_eq!(solutions.len(), 2);
/// for sol in &solutions {
///     let v = sol[0].eval_f64().unwrap();
///     assert!((v.abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
///     assert_eq!(sol[0], sol[1]);
/// }
/// ```
pub fn solve_system_ex(eqs: &[Ex], vars: &[Ex]) -> Result<Vec<Vec<Ex>>, SymplexError> {
    let all = solve_system_over_all_values(eqs, vars)?;
    let Some(first) = eqs.first() else {
        return Ok(all);
    };
    let var_ids: Vec<ExprId> = vars.iter().map(|v| first.checked_id(v)).collect();
    let tuples: Vec<Vec<ExprId>> = all
        .iter()
        .map(|t| t.iter().map(|c| first.checked_id(c)).collect())
        .collect();
    let keep: Vec<bool> = {
        let mut guard = first.inner.write();
        let arena = &mut guard.arena;
        tuples
            .iter()
            .map(|t| {
                t.iter().zip(&var_ids).all(|(&c, &v)| {
                    crate::transforms::solve::assumptions_hold(arena, v, c) != Some(false)
                })
            })
            .collect()
    };
    Ok(all
        .into_iter()
        .zip(keep)
        .filter_map(|(t, k)| k.then_some(t))
        .collect())
}

/// [`solve_system_ex`] without the restriction to the declared domains of
/// the variables.
fn solve_system_over_all_values(eqs: &[Ex], vars: &[Ex]) -> Result<Vec<Vec<Ex>>, SymplexError> {
    if eqs.is_empty() {
        return Ok(vec![vec![]]);
    }
    // No unknowns: the empty assignment solves the system exactly when every
    // equation holds.  Up to 0.46 it was returned whatever the equations
    // (`solve_system_ex([42], [])` was `[[]]`, one solution; SymPy 1.14
    // `solve(42)` is `[]`).
    if vars.is_empty() {
        for e in eqs {
            match e.expand().is_zero() {
                Some(true) => {}
                Some(false) => return Ok(vec![]),
                None => {
                    return Err(SymplexError::computation_failed(
                        "solve_system_ex",
                        format!("cannot decide whether {e} = 0 (no unknowns)"),
                    ));
                }
            }
        }
        return Ok(vec![vec![]]);
    }

    let first = &eqs[0];
    let num_vars = vars.len();

    // Build variable ExprId → column-index map (validating contexts).
    let var_ids: Vec<ExprId> = vars.iter().map(|v| first.checked_id(v)).collect();
    let eq_ids: Vec<ExprId> = eqs.iter().map(|e| first.checked_id(e)).collect();
    let var_map: FxHashMap<ExprId, usize> =
        var_ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();

    // Convert each equation to MultiPoly<GrevLex>.
    let mut polys = Vec::with_capacity(eqs.len());
    {
        let inner = first.inner.read();
        let arena = &inner.arena;
        for &eq_id in &eq_ids {
            match expr_to_multipoly(arena, eq_id, num_vars, &var_map) {
                Some(p) => polys.push(p),
                None => {
                    let shown = arena.display(eq_id).to_string();
                    return Err(SymplexError::computation_failed(
                        "solve_system_ex",
                        format!("expression is not polynomial in the given variables: {shown}"),
                    ));
                }
            }
        }
    }

    let nonzero: Vec<MultiPoly<GrevLex>> = polys.into_iter().filter(|p| !p.is_zero()).collect();
    if nonzero.is_empty() {
        return Err(SymplexError::infinite_solutions(
            "solve_system_ex",
            "every equation is identically zero",
        ));
    }

    // Linear systems: delegate to the symbolic linear solver.
    if nonzero.iter().all(|p| p.total_degree().unwrap_or(0) <= 1) {
        return match linsolve(eqs, vars)? {
            LinearSolution::Unique(pairs) => Ok(vec![pairs.into_iter().map(|(_, v)| v).collect()]),
            LinearSolution::Inconsistent => Ok(vec![]),
            LinearSolution::Parametric { free, .. } => {
                let names: Vec<String> = free.iter().map(|f| format!("{f}")).collect();
                Err(SymplexError::infinite_solutions(
                    "solve_system_ex",
                    format!(
                        "linear system is under-determined (free variables: {})",
                        names.join(", ")
                    ),
                ))
            }
        };
    }

    // Gröbner basis (grevlex) for structural checks.
    let grevlex_gb = groebner::try_groebner_basis(&nonzero)?;
    if grevlex_gb.is_empty() {
        return Err(SymplexError::infinite_solutions(
            "solve_system_ex",
            "trivial ideal: system is under-determined",
        ));
    }
    if grevlex_gb.iter().any(|p| p.total_degree() == Some(0)) {
        return Ok(vec![]); // 1 ∈ ideal ⇒ inconsistent
    }
    if !groebner::is_zero_dimensional(&grevlex_gb) {
        return Err(SymplexError::infinite_solutions(
            "solve_system_ex",
            "ideal is positive-dimensional: infinitely many solutions",
        ));
    }
    // More solutions than can be written out: `x¹⁰⁰⁰⁰⁰ = 1, y = 1` ran out of
    // memory (the FGLM matrices are `D × D`).
    if groebner::standard_monomial_count(&grevlex_gb, num_vars, MAX_SYSTEM_SOLUTIONS).is_none() {
        return Err(SymplexError::computation_failed(
            "solve_system_ex",
            format!(
                "the system has more than {MAX_SYSTEM_SOLUTIONS} solutions counted with multiplicity"
            ),
        ));
    }

    // Lex basis for triangular back-substitution.
    let lex_gb = groebner::try_groebner_basis_lex(&nonzero)?;
    if lex_gb.is_empty() {
        return Ok(vec![]);
    }

    // The number of distinct complex solutions, exactly: the dimension of
    // the quotient by the radical (`zerodim`).  It certifies that the
    // back-substitution below found every solution.
    let mut radical = crate::poly::zerodim::Radical::try_new(&grevlex_gb)?;
    // Beyond the size of the radical: an upper bound of that number, from
    // the same solutions with the square-free parts known without it.
    let mut most = 0;
    if radical.is_none() {
        let reduced = crate::poly::zerodim::with_squarefree_parts(&grevlex_gb, &lex_gb)?;
        most = groebner::standard_monomial_count(&reduced, num_vars, MAX_SYSTEM_SOLUTIONS)
            .unwrap_or(usize::MAX);
        radical = crate::poly::zerodim::Radical::try_new(&reduced)?;
    }

    let solutions = {
        let mut guard = first.inner.write();
        let arena = &mut guard.arena;
        let basis_exprs: Vec<ExprId> = lex_gb
            .iter()
            .map(|p| multipoly_to_expr(arena, p, &var_ids))
            .collect();
        let candidates = solve_triangular_symbolic(arena, &basis_exprs, &var_ids);
        // Never return an unverified tuple: every candidate must satisfy
        // every *original* equation exactly.  Back-substitution through
        // radicals can produce spurious combinations (a root of the
        // eliminant paired with the wrong branch of another variable).
        let checks: Vec<ExprId> = eq_ids
            .iter()
            .copied()
            .filter(|&id| !arena.is_zero_structural(id))
            .collect();
        let mut verified: Vec<Vec<ExprId>> = Vec::new();
        for sol in candidates {
            if !verified.contains(&sol)
                && tuple_satisfies_all(arena, &checks, &var_ids, &sol) == Some(true)
            {
                verified.push(sol);
            }
        }
        match &radical {
            // Back-substitution misses solutions when a fibre polynomial has
            // algebraic coefficients the univariate solver cannot handle
            // (`y² = 2, x³ + yx + 1 = 0` gave no solution at all), and drops
            // a true solution it cannot verify.  Every solution is then
            // given by the rational univariate representation instead,
            // exact by construction (`RootOf` of an irreducible factor of the
            // eliminant of a separating linear form).
            Some(rad) if verified.len() != rad.distinct() => {
                let Some(all) = univariate_solutions(arena, rad, &var_ids) else {
                    return Err(SymplexError::computation_failed(
                        "solve_system_ex",
                        format!(
                            "the system has {} distinct solutions, but only {} could be \
                             expressed and no separating linear form was found",
                            rad.distinct(),
                            verified.len()
                        ),
                    ));
                };
                if all
                    .iter()
                    .any(|sol| tuple_satisfies_all(arena, &checks, &var_ids, sol) == Some(false))
                {
                    return Err(SymplexError::computation_failed(
                        "solve_system_ex",
                        "the univariate representation failed its check",
                    ));
                }
                all
            }
            Some(_) => verified,
            // Complete when as many different solutions are found as there
            // can be.  Up to 0.62.0 what was found was returned as it was:
            // `y² = 2, x²⁵⁷ + yx + 1 = 0` had no solutions for its 514.
            None => {
                let found = count_different(arena, &verified);
                if found < most {
                    return Err(SymplexError::computation_failed(
                        "solve_system_ex",
                        format!(
                            "the system may have {most} distinct solutions, but only {found} \
                             were found and it is too large to count them"
                        ),
                    ));
                }
                verified
            }
        }
    };

    // Wrap and simplify.
    let result: Vec<Vec<Ex>> = solutions
        .into_iter()
        .map(|sol| {
            sol.into_iter()
                .map(|id| first.wrap(id).eval().simplify())
                .collect()
        })
        .collect();
    Ok(result)
}

/// Largest number of solutions, counted with multiplicity (the dimension
/// of the quotient algebra), that [`solve_system_ex`] writes out.
const MAX_SYSTEM_SOLUTIONS: usize = 2048;

/// How many of `solutions` are certainly different from those before: in some
/// coordinate the certified 16-digit values are far apart, or the difference
/// is proved nonzero ([`constant_is_zero`]).
fn count_different(arena: &mut Arena, solutions: &[Vec<ExprId>]) -> usize {
    use crate::transforms::evalf::evalf_complex64;
    let mut values: FxHashMap<ExprId, Option<num_complex::Complex64>> = FxHashMap::default();
    for &id in solutions.iter().flatten() {
        values
            .entry(id)
            .or_insert_with(|| evalf_complex64(arena, id).ok().filter(|z| z.is_finite()));
    }
    let mut kept: Vec<&Vec<ExprId>> = Vec::with_capacity(solutions.len());
    for sol in solutions {
        let differs = |arena: &mut Arena, other: &[ExprId]| {
            sol.iter().zip(other).any(|(&a, &b)| {
                if a == b {
                    return false;
                }
                if let (Some(v), Some(w)) = (values[&a], values[&b])
                    && !crate::transforms::solve::near_values(v, w)
                {
                    return true;
                }
                let d = arena.sub(a, b);
                crate::base::truth::Truth::from(constant_is_zero(arena, d)).is_false()
            })
        };
        if kept.iter().all(|other| differs(arena, other)) {
            kept.push(sol);
        }
    }
    kept.len()
}

/// Every solution of the zero-dimensional system whose radical is `rad`,
/// from its rational univariate representation `xᵢ = gᵢ(t)`, `μ(t) = 0`:
/// for each irreducible factor `q` of `μ` over ℤ, a rational root gives
/// rational coordinates, and otherwise each `RootOf(q, k)` (bound in the
/// separating variable, or the last one for a linear combination) gives
/// the coordinates `gᵢ mod q` at that root.  `None`
/// if no separating linear form was found.
fn univariate_solutions(
    arena: &mut Arena,
    rad: &crate::poly::zerodim::Radical,
    var_ids: &[ExprId],
) -> Option<Vec<Vec<ExprId>>> {
    let (mu, coords, single) = rad.univariate_representation()?;
    // `RootOf` binds the separating variable itself when there is one.
    let bound = match single {
        Some(j) => *var_ids.get(j)?,
        None => *var_ids.last()?,
    };
    let (_, factors) = mu.factor_over_z();
    let mut out = Vec::with_capacity(rad.distinct());
    for (q, _) in factors {
        let d = q.degree()?;
        if d == 1 {
            let t = -q.coeff(0) / q.coeff(1);
            out.push(coords.iter().map(|g| arena.num_ratio(g.eval(&t))).collect());
            continue;
        }
        let q_expr = crate::poly::polybridge::poly_to_expr(arena, &q, bound);
        let reduced: Vec<crate::poly::Poly> = coords.iter().map(|g| g.rem(&q)).collect();
        for k in 0..d {
            let idx = arena.int(k as i64);
            let root = arena.intern(ExprNode::RootOf(q_expr, bound, idx));
            let vals: Vec<ExprId> = reduced
                .iter()
                .map(|g| {
                    let ge = crate::poly::polybridge::poly_to_expr(arena, g, bound);
                    crate::transforms::subs::subs(arena, ge, bound, root)
                })
                .collect();
            out.push(vals);
        }
    }
    (out.len() == rad.distinct()).then_some(out)
}

/// Verify that `vals` (one value per entry of `vars`) satisfies every
/// equation in `eqs`, exactly.
///
/// Each equation is substituted and evaluated; a residual that does not
/// fold to a number goes to [`constant_is_zero`] (certified digits, the
/// minimal polynomial of an algebraic number, the deep zero search).
///
/// Returns `Some(true)` when every residual is zero, `Some(false)` when
/// some residual is certainly nonzero or undefined, and `None` when a
/// residual could not be decided (callers treat `None` as *unverified*).
///
/// Before 0.31 the residual was an `evalf` string at 30 digits compared
/// with `10⁻⁸·(1 + max|vᵢ|)^deg`: an exact zero that `evalf` cannot certify
/// (`PrecisionExhausted`, the rule for a true zero with radicals that
/// `eval` does not fold) made the tuple unverified, and the complex
/// solutions of `(y³ − 3)² = 0, x = 7y/5 + 1/5` written in shifted
/// variables were dropped; and a residual below the tolerance was accepted
/// whatever its value.
fn tuple_satisfies_all(
    arena: &mut Arena,
    eqs: &[ExprId],
    vars: &[ExprId],
    vals: &[ExprId],
) -> Option<bool> {
    if vars.len() != vals.len() {
        return None;
    }
    let pairs: Vec<(ExprId, ExprId)> = vars.iter().copied().zip(vals.iter().copied()).collect();
    let mut undecided = false;
    for &eq in eqs {
        let s = crate::transforms::subs::subs_map(arena, eq, &pairs);
        let s = crate::transforms::eval::eval(arena, s);
        if crate::base::walk::post_order_ids(arena, s)
            .into_iter()
            .any(|id| {
                matches!(
                    arena.node(id),
                    ExprNode::Infinity
                        | ExprNode::NegInfinity
                        | ExprNode::ComplexInfinity
                        | ExprNode::NaN
                )
            })
        {
            return Some(false);
        }
        match constant_is_zero(arena, s) {
            Some(true) => {}
            Some(false) => return Some(false),
            None => undecided = true,
        }
    }
    if undecided { None } else { Some(true) }
}

// ═══════════════════════════════════════════════════════════════════════════
// Symbolic triangular back-substitution
// ═══════════════════════════════════════════════════════════════════════════

/// Decide whether an expression (free of the solve variables) is zero.
///
/// `Some(true)` — zero (provably, or to the tolerance below); `Some(false)`
/// — provably nonzero; `None` — undecidable (symbolic parameters remain,
/// or `evalf` fails and the exact test cannot decide).
///
/// A constant that does not fold to a number is evaluated with certified
/// digits and the deep zero search of `evalf` ([`RESIDUAL_DIGITS`],
/// [`ZeroSearch::Deep`](crate::transforms::evalf::ZeroSearch)): a certified
/// digit means nonzero; a value whose error ball still contains 0 after
/// the search — at least [`ZERO_SEARCH_BITS`](crate::transforms::evalf::ZERO_SEARCH_BITS)
/// (1,024) bits beyond the working precision, so `|e|` is below
/// `2⁻¹¹⁰⁰` times the size of its terms — is taken as zero.  That is
/// the documented tolerance of the check; the candidates it judges are
/// exact algebraic numbers from the back-substitution, whose spurious
/// combinations have residuals of the size of their terms.  Only when the
/// evaluation fails is the minimal polynomial tried
/// ([`exact_is_zero`](crate::poly::algebraic::exact_is_zero)), which is
/// exact but can take seconds for nested complex radicals of degree 8.
///
/// Before 0.31 it was `|evalf(e, 20)| < 10⁻¹⁰`, an absolute tolerance: a
/// nonzero constant below it was zero, a zero of terms of size `10¹²` that
/// `evalf` rounded to more than it was nonzero, and a true zero that
/// `evalf` refuses to certify (`PrecisionExhausted`) was undecided.
///
/// The tolerance is relative to the terms, and only a zero ball the deep
/// search could not shrink is taken as 0.  Before 0.34 `evalf_settled` also
/// reported a nonzero number below the exponent range (`exp(−10¹⁰)`,
/// `K₀(10¹⁰)`) as zero to the precision, which this test took as 0; it is
/// now certified nonzero, or an error when its sign is not known.  (The
/// systems solved here are over ℚ, so their residuals are algebraic and
/// such a constant does not arise from them.)
fn constant_is_zero(arena: &mut Arena, e: ExprId) -> Option<bool> {
    let e1 = crate::transforms::eval::eval(arena, e);
    if arena.is_zero_structural(e1) {
        return Some(true);
    }
    if let Some(r) = arena.as_num(e1) {
        return Some(r.is_zero());
    }
    if !crate::base::walk::free_symbols(arena, e1).is_empty() {
        // Symbolic parameters: only an expansion to 0 decides.
        let e2 = crate::transforms::expand::expand(arena, e1);
        let e2 = crate::transforms::eval::eval(arena, e2);
        return arena.is_zero_structural(e2).then_some(true);
    }
    use crate::transforms::evalf::{Settled, ZeroSearch, evalf_settled};
    match evalf_settled(arena, e1, RESIDUAL_DIGITS, ZeroSearch::Deep) {
        Ok((z, Settled::Certified)) => Some(z.0.is_zero() && z.1.is_zero()),
        Ok((_, Settled::ZeroToPrecision)) => Some(true),
        Err(_) => {
            let e2 = crate::transforms::expand::expand(arena, e1);
            let e2 = crate::transforms::eval::eval(arena, e2);
            if arena.is_zero_structural(e2) {
                return Some(true);
            }
            if let Some(r) = arena.as_num(e2) {
                return Some(r.is_zero());
            }
            crate::poly::algebraic::exact_is_zero(arena, e2)
        }
    }
}

/// Digits certified by [`constant_is_zero`] before a value counts as
/// nonzero.
const RESIDUAL_DIGITS: u32 = 20;

/// Does `p`, viewed as a polynomial in `var`, have coefficients that are
/// all (exactly or numerically) zero?  Such a polynomial is the result of
/// substituting an algebraic root whose radical form `eval` could not
/// reduce to `0`; it must not be used as a pivot.
fn poly_vanishes_numerically(arena: &mut Arena, p: ExprId, var: ExprId) -> bool {
    let Some(coeffs) = crate::transforms::solve::symbolic_poly_coeffs(arena, p, var) else {
        return false;
    };
    if coeffs.is_empty() {
        return true;
    }
    coeffs
        .iter()
        .all(|&c| constant_is_zero(arena, c) == Some(true))
}

/// Substitute `var := value` into `exprs`, evaluate, and drop the ones
/// that become zero.  Returns `None` if some expression becomes a
/// provably **nonzero** constant (the branch is inconsistent).
fn substitute_and_filter(
    arena: &mut Arena,
    exprs: &[ExprId],
    var: ExprId,
    value: ExprId,
    remaining_vars: &[ExprId],
) -> Option<Vec<ExprId>> {
    let mut out = Vec::with_capacity(exprs.len());
    for &e in exprs {
        let s = crate::transforms::subs::subs(arena, e, var, value);
        let s = crate::transforms::eval::eval(arena, s);
        let s = crate::transforms::expand::expand(arena, s);
        let s = crate::transforms::eval::eval(arena, s);
        let involves_var = remaining_vars
            .iter()
            .any(|&v| crate::base::walk::contains(arena, s, v));
        if involves_var {
            out.push(s);
        } else {
            match constant_is_zero(arena, s) {
                Some(true) => {}
                Some(false) => return None,
                None => {} // undecidable constant: assume consistent
            }
        }
    }
    Some(out)
}

/// Symbolic triangular back-substitution through (the expression form of)
/// a lex Gröbner basis.
///
/// Solves for the **last** variable first: picks the lowest-degree
/// polynomial that involves only that variable, solves it with the
/// univariate solver, checks each root against the other univariate
/// constraints, substitutes it everywhere, and recurses on the remaining
/// variables.  If no purely univariate polynomial is available (after
/// earlier substitutions made one vanish) the lowest-degree polynomial in
/// that variable is solved with symbolic coefficients and the result is
/// back-substituted once the earlier variables are known.
fn solve_triangular_symbolic(
    arena: &mut Arena,
    polys: &[ExprId],
    var_ids: &[ExprId],
) -> Vec<Vec<ExprId>> {
    if var_ids.is_empty() {
        // Consistent iff every remaining constraint is zero.
        for &p in polys {
            if constant_is_zero(arena, p) == Some(false) {
                return vec![];
            }
        }
        return vec![vec![]];
    }
    let last_idx = var_ids.len() - 1;
    let last = var_ids[last_idx];
    let earlier = &var_ids[..last_idx];

    // Polynomials that involve `last` and none of the earlier variables.
    let mut univariate: Vec<(usize, ExprId)> = Vec::new();
    let mut with_last: Vec<(usize, ExprId)> = Vec::new();
    for &p in polys {
        if !crate::base::walk::contains(arena, p, last) {
            continue;
        }
        let deg = arena.degree_of(p, last).unwrap_or(usize::MAX);
        if earlier
            .iter()
            .any(|&v| crate::base::walk::contains(arena, p, v))
        {
            with_last.push((deg, p));
        } else {
            univariate.push((deg, p));
        }
    }

    if !univariate.is_empty() {
        // Lowest degree first.  A polynomial whose coefficients all vanish
        // for the roots substituted so far (exactly or numerically) carries
        // no information about `last`: skip it and use the next one.
        univariate.sort_by_key(|(d, _)| *d);
        let mut chosen: Option<(ExprId, Vec<ExprId>)> = None;
        for &(_, cand) in &univariate {
            if poly_vanishes_numerically(arena, cand, last) {
                continue;
            }
            let outcome = crate::transforms::solve::solve_classified(arena, cand, last);
            if outcome.is_none_proved() {
                return vec![];
            }
            if outcome.has_roots() {
                chosen = Some((cand, outcome.claimed_points()));
                break;
            }
        }
        let Some((pivot, roots)) = chosen else {
            return vec![];
        };
        let mut all = Vec::new();
        for root in roots {
            // The root must satisfy every other univariate constraint.
            let others: Vec<ExprId> = univariate
                .iter()
                .filter(|(_, p)| *p != pivot)
                .map(|(_, p)| *p)
                .collect();
            if substitute_and_filter(arena, &others, last, root, &[]).is_none() {
                continue;
            }
            let rest: Vec<ExprId> = polys
                .iter()
                .copied()
                .filter(|p| !univariate.iter().any(|(_, u)| u == p))
                .collect();
            let Some(reduced) = substitute_and_filter(arena, &rest, last, root, earlier) else {
                continue;
            };
            for mut sub in solve_triangular_symbolic(arena, &reduced, earlier) {
                sub.push(root);
                all.push(sub);
            }
        }
        return all;
    }

    if !with_last.is_empty() {
        // Solve for `last` with coefficients depending on earlier variables.
        with_last.sort_by_key(|(d, _)| *d);
        let mut chosen: Option<(ExprId, Vec<ExprId>)> = None;
        for &(_, cand) in &with_last {
            let outcome = crate::transforms::solve::solve_classified(arena, cand, last);
            if outcome.is_none_proved() {
                return vec![];
            }
            if outcome.has_roots() {
                chosen = Some((cand, outcome.claimed_points()));
                break;
            }
        }
        let Some((pivot, roots)) = chosen else {
            return vec![];
        };
        let mut all = Vec::new();
        for root in roots {
            let rest: Vec<ExprId> = polys.iter().copied().filter(|&p| p != pivot).collect();
            let Some(reduced) = substitute_and_filter(arena, &rest, last, root, earlier) else {
                continue;
            };
            for sub in solve_triangular_symbolic(arena, &reduced, earlier) {
                // Back-substitute the earlier variables into the root.
                let mut val = root;
                for (i, &v) in earlier.iter().enumerate() {
                    val = crate::transforms::subs::subs(arena, val, v, sub[i]);
                }
                let val = crate::transforms::eval::eval(arena, val);
                let mut full = sub;
                full.push(val);
                all.push(full);
            }
        }
        return all;
    }

    // `last` is unconstrained here — the zero-dimensional check should
    // prevent this; treat as no solution rather than inventing one.
    vec![]
}

/// Convert a general [`MultiPoly<Lex>`] to a symbolic expression in the
/// arena, using the given variable ExprIds.
fn multipoly_to_expr(arena: &mut Arena, poly: &MultiPoly<Lex>, var_ids: &[ExprId]) -> ExprId {
    let mut terms = Vec::new();
    for (exp, coeff) in poly.terms() {
        let coeff_id = ratio_to_expr(arena, coeff);
        let mut factors = vec![coeff_id];
        for (i, &e) in exp.iter().enumerate() {
            if e > 0 && i < var_ids.len() {
                if e == 1 {
                    factors.push(var_ids[i]);
                } else {
                    let exp_id = arena.int(i64::from(e));
                    factors.push(arena.pow(var_ids[i], exp_id));
                }
            }
        }
        terms.push(arena.mul(&factors));
    }
    if terms.is_empty() {
        arena.zero
    } else {
        arena.add(&terms)
    }
}

/// Convert a `Ratio<BigInt>` to an expression in the arena.
fn ratio_to_expr(arena: &mut Arena, r: &Ratio<BigInt>) -> ExprId {
    let nid = arena.intern_num(r.clone());
    arena.intern(ExprNode::Num(nid))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rat(n: i64) -> Ratio<BigInt> {
        Ratio::from_integer(BigInt::from(n))
    }

    fn ratio(p: i64, q: i64) -> Ratio<BigInt> {
        Ratio::new(BigInt::from(p), BigInt::from(q))
    }

    /// Rational roots from the factorisation: a constant term beyond `i64`
    /// (read as 0 by the divisor search, which then returned `0` for
    /// `y² − 2⁷¹`) and a root beyond the divisor cap (`10¹²`).
    #[test]
    fn rational_roots_beyond_i64_and_the_divisor_cap() {
        let two71 = Ratio::from_integer(BigInt::from(1u8) << 71usize);
        let p = crate::poly::Poly::from_coeffs(vec![-two71, rat(0), rat(1)]);
        assert!(rational_roots_of_poly(&p).is_empty());
        let big = rat(1_000_000_000_000);
        // (y − 10¹²)(y + 3) = y² + (3 − 10¹²) y − 3·10¹²
        let p = crate::poly::Poly::from_coeffs(vec![
            -(big.clone() * rat(3)),
            rat(3) - big.clone(),
            rat(1),
        ]);
        let mut roots = rational_roots_of_poly(&p);
        roots.sort();
        assert_eq!(roots, vec![rat(-3), big]);
    }

    #[test]
    fn test_divisors_basic() {
        assert_eq!(divisors(1), vec![1]);
        assert_eq!(divisors(6), vec![1, 2, 3, 6]);
        assert_eq!(divisors(0), vec![1]);
    }

    #[test]
    fn test_rational_roots_simple() {
        // x^2 - 4 = 0 → roots ±2
        let poly = crate::poly::Poly::from_coeffs(vec![rat(-4), rat(0), rat(1)]);
        let mut roots = rational_roots_of_poly(&poly);
        roots.sort();
        assert_eq!(roots, vec![rat(-2), rat(2)]);
    }

    #[test]
    fn test_rational_roots_with_rational_root() {
        // 2x - 1 = 0 → root 1/2
        let poly = crate::poly::Poly::from_coeffs(vec![rat(-1), rat(2)]);
        let roots = rational_roots_of_poly(&poly);
        assert_eq!(roots, vec![ratio(1, 2)]);
    }

    #[test]
    fn test_rational_roots_no_rational() {
        // x^2 - 2 = 0 → no rational roots
        let poly = crate::poly::Poly::from_coeffs(vec![rat(-2), rat(0), rat(1)]);
        let roots = rational_roots_of_poly(&poly);
        assert!(roots.is_empty());
    }

    #[test]
    fn test_rational_roots_zero_root() {
        // x^2 - x = x(x-1) = 0 → roots 0, 1
        let poly = crate::poly::Poly::from_coeffs(vec![rat(0), rat(-1), rat(1)]);
        let mut roots = rational_roots_of_poly(&poly);
        roots.sort();
        assert_eq!(roots, vec![rat(0), rat(1)]);
    }

    #[test]
    fn test_solve_linear_single_var() {
        // x - 3 = 0 → x = 3
        let p = MultiPoly::<GrevLex>::var(1, 0).add(&MultiPoly::from_int(1, -3));
        let sols = solve_polynomial_system(&[p]).unwrap();
        assert_eq!(sols.len(), 1);
        assert_eq!(sols[0], vec![rat(3)]);
    }
}
