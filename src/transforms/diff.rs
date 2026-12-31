//! Symbolic differentiation.
//!
//! This module implements [`diff`], which computes the derivative of an
//! expression with respect to a symbol.  All standard differentiation
//! rules are supported:
//!
//! - Linearity: `d/dx(a + b) = da/dx + db/dx`
//! - Product rule (n-ary): `d/dx(a·b·c) = a'bc + ab'c + abc'`
//! - Power rule with chain rule: `d/dx(f^n) = n·f^(n-1)·f'`
//! - General power: `d/dx(f^g) = f^g·(g'·ln(f) + g·f'/f)`
//! - Chain rule for all elementary functions (sin, cos, tan, exp, ln, sqrt)
//! - Constants (numeric, π, e, i, ∞, NaN) differentiate to zero
//!
//! # Design
//!
//! Differentiation is computed **iteratively** using a bottom-up
//! post-order traversal.  The derivative of each sub-expression is
//! computed and cached before its parent is processed, so by the time
//! we reach a composite node, all child derivatives are available in
//! the cache.  **No recursion occurs** — the algorithm uses an explicit
//! stack, matching our Principle 5 (no recursive tree walks).
//!
//! Results are constructed through the canonical `Arena` constructors
//! (`add`, `mul`, `pow`, `neg`, etc.), so all canonical-form invariants
//! (like-term collection, Number*Add distribution, etc.) are preserved.

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::base::arena::Arena;
use crate::base::libfn::LibFn;
use crate::base::node::{ExprId, ExprNode, SymbolId};
use crate::base::truth::Truth;
use crate::transforms::eval::apply_named;

/// Differentiate `expr` with respect to the symbol identified by `var`.
///
/// `var` must be an `ExprId` pointing to a `Symbol` node.  If `var`
/// does not appear in `expr`, the result is `arena.zero`.
///
/// The result is fully canonicalized.
pub(crate) fn diff(arena: &mut Arena, expr: ExprId, var: ExprId) -> ExprId {
    // Extract the SymbolId of the variable we're differentiating with
    // respect to.  If `var` is not a symbol, everything is "constant"
    // w.r.t. it, so the derivative is zero.
    let var_sym = match arena.node(var) {
        ExprNode::Symbol(sid) => *sid,
        _ => return arena.zero,
    };

    // Phase 1: Compute a post-order traversal of the expression DAG.
    let post_order = crate::base::walk::post_order_ids(arena, expr);

    // Phase 2: For each node in post-order, compute its derivative
    // and store it in the cache.
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();

    for &id in &post_order {
        let deriv = diff_node(arena, id, var_sym, &cache);
        cache.insert(id, deriv);
    }

    let result = cache.get(&expr).copied().unwrap_or(arena.zero);
    crate::base::canon::without_idle_guards(arena, result)
}

/// Differentiate `expr` with respect to `var`, treating symbols in `deps`
/// as dependent on `var`.
///
/// For any symbol `y` in `deps`, d/d(var)(y) returns `Derivative(y, var)`
/// instead of zero.  All existing chain/product/sum rules automatically
/// propagate these formal derivatives correctly.
///
/// Callers that don't need dependency awareness should use [`diff`] which
/// passes an empty dependency set.
///
/// A `var` that is not a symbol (a number, `2*x`, `x + 1`) has no derivative
/// taken with respect to it: the answer is the formal `Derivative(expr,
/// var)`, the refusal `Ex::diff` gives for the same input and `Ex::try_diff`
/// reports as an error.  Up to 0.60.0 it was `0`, a value: `(x*y +
/// sin(x)).diff_with_dependent(&2, &[&y])` and the same by `2*x`.  (The
/// crate-internal [`diff`] keeps `0` there: its callers pass symbols.)
pub(crate) fn diff_with_deps(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    deps: &FxHashSet<ExprId>,
) -> ExprId {
    let var_sym = match arena.node(var) {
        ExprNode::Symbol(sid) => *sid,
        _ => return arena.formal_diff(expr, var),
    };

    let post_order = crate::base::walk::post_order_ids(arena, expr);
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();

    // Pre-seed the cache: for dependent symbols, their derivative is
    // a formal Derivative node rather than zero.
    for &dep_id in deps {
        let formal = arena.intern(ExprNode::Derivative(dep_id, var));
        cache.insert(dep_id, formal);
    }

    for &id in &post_order {
        if cache.contains_key(&id) {
            continue; // Already seeded (a dependent symbol)
        }
        let deriv = diff_node(arena, id, var_sym, &cache);
        cache.insert(id, deriv);
    }

    cache.get(&expr).copied().unwrap_or(arena.zero)
}

/// Is `f` real for every real value of the variable of differentiation
/// `var`, under the declared assumptions of its other symbols?  An
/// undeclared `var` counts as real (differentiation is along a real
/// variable); any other symbol keeps its declaration, so an undeclared
/// parameter may be complex (the integrator's convention since 0.31).
///
/// `d|f|/dx = sign(f)·f'`, `d sign(f)/dx = 0` and `d ln|f|/dx = f'/f` hold
/// only for a real `f`: for `f = sinh x − (−1)^(−1/3)` the rule gave a
/// complex derivative of the real function `|f|`, for `f = 1/(2√x)` at
/// `x < 0` (where `f` is imaginary) the wrong sign, and up to 0.30 an
/// undeclared parameter counted as real, so `d ln|a·x + 1|/dx` was
/// `a/(a·x + 1)` (at `a = i`, `x = 1`: `(1 + i)/2`, truly `1/2`).
fn real_for_real_symbols(arena: &Arena, f: ExprId, var: SymbolId) -> bool {
    use crate::base::assumptions::{AssumptionCache, Assumptions, Props};
    let mut cache = AssumptionCache::new();
    for s in crate::base::walk::free_symbols(arena, f) {
        if let ExprNode::Symbol(sid) = *arena.node(s)
            && sid == var
            && arena.symbol_assumptions(sid) == Assumptions::default()
        {
            let mut real = Assumptions::default();
            real.known_true |= Props::REAL;
            cache.set_symbol_assumptions(s, real);
        }
    }
    Truth::from(cache.query(arena, f, Props::REAL)).is_true()
}

/// `d|f|/dx = re(conj(f)·f')/|f|` along a real `x`, for any complex `f`
/// (`|f|² = f·conj(f)`, so `2|f|·d|f| = 2·re(conj(f)·f')`; this is
/// SymPy's `Abs._eval_derivative` for an argument not known to be real).
/// `abs_f` is the node `|f|`.
fn abs_derivative(arena: &mut Arena, abs_f: ExprId, f: ExprId, df: ExprId) -> ExprId {
    let conj_f = arena.conjugate(f);
    let prod = arena.mul(&[conj_f, df]);
    let re = arena.re(prod);
    arena.div(re, abs_f)
}

/// Compute the derivative of a single node, assuming all children's
/// derivatives are already available in `cache`.
fn diff_node(
    arena: &mut Arena,
    id: ExprId,
    var: SymbolId,
    cache: &FxHashMap<ExprId, ExprId>,
) -> ExprId {
    let node = arena.node(id).clone();

    match node {
        // ── Atoms ──────────────────────────────────────────────────

        // d/dx(number) = 0
        ExprNode::Num(_) => arena.zero,

        // d/dx(x) = 1, d/dx(y) = 0
        ExprNode::Symbol(sid) => {
            if sid == var {
                arena.one
            } else {
                arena.zero
            }
        }

        // Constants → 0
        ExprNode::Pi
        | ExprNode::E
        | ExprNode::ImaginaryUnit
        | ExprNode::EulerGamma
        | ExprNode::Catalan
        | ExprNode::GoldenRatio
        | ExprNode::PhysicalConstant(_, _)
        | ExprNode::Infinity
        | ExprNode::NegInfinity
        | ExprNode::ComplexInfinity
        | ExprNode::NaN
        | ExprNode::BoolTrue
        | ExprNode::BoolFalse => arena.zero,

        // Boolean/relational/logic → 0 (not differentiable)
        ExprNode::Gt(..)
        | ExprNode::Ge(..)
        | ExprNode::Eq_(..)
        | ExprNode::Ne(..)
        | ExprNode::And(_)
        | ExprNode::Or(_)
        | ExprNode::Not(_) => arena.zero,

        // Set-valued nodes → 0 (not differentiable)
        ExprNode::EmptySet
        | ExprNode::UniversalSet
        | ExprNode::Interval(..)
        | ExprNode::FiniteSet(_)
        | ExprNode::SetUnion(_)
        | ExprNode::SetIntersection(_)
        | ExprNode::SetComplement(..)
        | ExprNode::ImageSet(..) => arena.zero,

        // Piecewise: differentiate each value piece, keep conditions
        ExprNode::Piecewise(ref pairs) => {
            let pairs = pairs.clone();
            let mut new_pairs = SmallVec::new();
            for &(val, cond) in &pairs {
                // (no value, no derivative: up to 0.61 the derivative of
                // `Piecewise((0, c), (nan, True))` was 0 everywhere)
                let dval = if matches!(arena.node(val), ExprNode::NaN) {
                    val
                } else {
                    get_deriv(cache, val, arena)
                };
                new_pairs.push((dval, cond));
            }
            arena.make(ExprNode::Piecewise(new_pairs))
        }

        // ── Add: linearity ─────────────────────────────────────────
        // d/dx(a + b + c) = da + db + dc
        ExprNode::Add(ref children) => {
            let derivs: SmallVec<[ExprId; 6]> = children
                .iter()
                .map(|&child| get_deriv(cache, child, arena))
                .collect();
            arena.add(&derivs)
        }

        // ── Mul: generalized product rule ──────────────────────────
        // d/dx(f₁·f₂·…·fₙ) = Σᵢ (f₁·…·fᵢ'·…·fₙ)
        ExprNode::Mul(ref children) => {
            let n = children.len();
            if n == 0 {
                return arena.zero;
            }

            let children = children.clone();
            let mut sum_terms: SmallVec<[ExprId; 6]> = SmallVec::new();

            for i in 0..n {
                let di = get_deriv(cache, children[i], arena);
                // Skip zero derivatives (common case: numeric coefficients).
                if arena.is_zero_structural(di) {
                    continue;
                }
                // Build the product: f₁ * … * fᵢ' * … * fₙ
                let mut factors: SmallVec<[ExprId; 6]> = SmallVec::new();
                for (j, &child) in children.iter().enumerate() {
                    if j == i {
                        factors.push(di);
                    } else {
                        factors.push(child);
                    }
                }
                let term = arena.mul(&factors);
                sum_terms.push(term);
            }

            if sum_terms.is_empty() {
                arena.zero
            } else {
                arena.add(&sum_terms)
            }
        }

        // ── Pow: power rule + chain rule ───────────────────────────
        // General: d/dx(f^g) = f^g * (g'·ln(f) + g·f'/f)
        // Special case (g constant): d/dx(f^n) = n·f^(n-1)·f'
        ExprNode::Pow(base, exp) => {
            let dbase = get_deriv(cache, base, arena);
            let dexp = get_deriv(cache, exp, arena);

            let base_is_const = arena.is_zero_structural(dbase);
            let exp_is_const = arena.is_zero_structural(dexp);

            if base_is_const && exp_is_const {
                // Both constant → derivative is 0.
                arena.zero
            } else if exp_is_const {
                // f^n where n is constant w.r.t. x:
                // d/dx = n * f^(n-1) * f'
                let n_minus_1 = arena.sub(exp, arena.one);
                let pow_part = arena.pow(base, n_minus_1);
                arena.mul(&[exp, pow_part, dbase])
            } else if base_is_const {
                // a^g where a is constant w.r.t. x:
                // d/dx = a^g * ln(a) * g'
                let ln_base = arena.ln(base);
                let pow_part = arena.pow(base, exp);
                arena.mul(&[pow_part, ln_base, dexp])
            } else {
                // General case: f^g
                // d/dx = f^g * (g'·ln(f) + g·f'/f)
                let pow_part = arena.pow(base, exp);
                let ln_f = arena.ln(base);
                let term1 = arena.mul(&[dexp, ln_f]);
                let neg_one = arena.neg_one;
                let f_inv = arena.pow(base, neg_one);
                let term2 = arena.mul(&[exp, dbase, f_inv]);
                let inner = arena.add(&[term1, term2]);
                arena.mul(&[pow_part, inner])
            }
        }

        // ── Neg: d/dx(-f) = -f' ───────────────────────────────────
        ExprNode::Neg(inner) => {
            let di = get_deriv(cache, inner, arena);
            arena.neg(di)
        }

        // ── Sin: d/dx(sin(f)) = cos(f) · f' ───────────────────────
        ExprNode::Sin(inner) => {
            let di = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(di) {
                return arena.zero;
            }
            let cos_f = arena.cos(inner);
            arena.mul(&[cos_f, di])
        }

        // ── Cos: d/dx(cos(f)) = -sin(f) · f' ─────────────────────
        ExprNode::Cos(inner) => {
            let di = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(di) {
                return arena.zero;
            }
            let sin_f = arena.sin(inner);
            let neg_sin = arena.neg(sin_f);
            arena.mul(&[neg_sin, di])
        }

        // ── Tan: d/dx(tan(f)) = (1 + tan²(f)) · f' ───────────────
        // Equivalently: sec²(f) · f'
        ExprNode::Tan(inner) => {
            let di = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(di) {
                return arena.zero;
            }
            let tan_f = arena.tan(inner);
            let two = arena.int(2);
            let tan_sq = arena.pow(tan_f, two);
            let one = arena.one;
            let one_plus_tan_sq = arena.add(&[one, tan_sq]);
            arena.mul(&[one_plus_tan_sq, di])
        }

        // ── Exp: d/dx(exp(f)) = exp(f) · f' ───────────────────────
        ExprNode::Exp(inner) => {
            let di = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(di) {
                return arena.zero;
            }
            let exp_f = arena.exp(inner);
            arena.mul(&[exp_f, di])
        }

        // ── Ln: d/dx(ln(f)) = f' / f ──────────────────────────────
        ExprNode::Ln(inner) => {
            let di = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(di) {
                return arena.zero;
            }
            // d/dx ln|g| = g′/g for a real g ≠ 0: the rule for |·| below
            // gives sign(g)·g′/|g|, which is that (sign(g)/|g| = 1/g) but
            // which nothing downstream reduces — `x·(ln|x|)′ − 1` stayed
            // `x·sign(x)/|x| − 1`, and `checkodesol` rejected every solution
            // with a `ln|x|`.
            if let ExprNode::Abs(g) = arena.node(inner).clone()
                && real_for_real_symbols(arena, g, var)
            {
                let dg = get_deriv(cache, g, arena);
                return arena.div(dg, g);
            }
            arena.div(di, inner)
        }

        // d/dx(|f|) = sign(f)·f' for a real f; re(conj(f)·f')/|f| in general.
        ExprNode::Abs(inner) => {
            let inner_diff = cache.get(&inner).copied().unwrap_or(arena.zero);
            if arena.is_zero_structural(inner_diff) {
                return arena.zero;
            }
            if real_for_real_symbols(arena, inner, var) {
                let sign_f = arena.sign(inner);
                arena.mul(&[sign_f, inner_diff])
            } else {
                abs_derivative(arena, id, inner, inner_diff)
            }
        }

        // d/dx(sign(f)) = 0 for a real f (piecewise constant, zero almost
        // everywhere); for a complex f, sign f = f/|f| and
        // d(f/|f|) = f'/|f| − f·(d|f|)/|f|².
        ExprNode::Sign(inner) => {
            let inner_diff = cache.get(&inner).copied().unwrap_or(arena.zero);
            if arena.is_zero_structural(inner_diff) || real_for_real_symbols(arena, inner, var) {
                return arena.zero;
            }
            let abs_f = arena.abs(inner);
            let d_abs = abs_derivative(arena, abs_f, inner, inner_diff);
            let first = arena.div(inner_diff, abs_f);
            let two = arena.int(2);
            let abs_sq = arena.pow(abs_f, two);
            let f_d_abs = arena.mul(&[inner, d_abs]);
            let second = arena.div(f_d_abs, abs_sq);
            arena.sub(first, second)
        }

        // d/dx(H(f)) = δ(f) · f'
        ExprNode::Heaviside(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let delta = arena.intern(ExprNode::DiracDelta(inner));
            arena.mul(&[delta, df])
        }

        // d/dx(δ(f)) = δ'(f) · f'  — we can't represent δ', so leave unevaluated
        ExprNode::DiracDelta(_) => {
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // d/dx(asin(f)) = f' / sqrt(1 - f^2)
        ExprNode::Asin(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let two = arena.int(2);
            let f_sq = arena.pow(inner, two);
            let one_minus_f_sq = arena.sub(one, f_sq);
            let sqrt_denom = arena.sqrt(one_minus_f_sq);
            arena.div(df, sqrt_denom)
        }

        // d/dx(acos(f)) = -f' / sqrt(1 - f^2)
        ExprNode::Acos(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let two = arena.int(2);
            let f_sq = arena.pow(inner, two);
            let one_minus_f_sq = arena.sub(one, f_sq);
            let sqrt_denom = arena.sqrt(one_minus_f_sq);
            let frac = arena.div(df, sqrt_denom);
            arena.neg(frac)
        }

        // d/dx(atan(f)) = f' / (1 + f^2)
        ExprNode::Atan(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let two = arena.int(2);
            let f_sq = arena.pow(inner, two);
            let one_plus_f_sq = arena.add(&[one, f_sq]);
            arena.div(df, one_plus_f_sq)
        }

        // d/dvar(atan2(y, x)) = (x·dy - y·dx) / (x² + y²)
        ExprNode::Atan2(y_id, x_id) => {
            let dy = get_deriv(cache, y_id, arena);
            let dx = get_deriv(cache, x_id, arena);
            let both_zero = arena.is_zero_structural(dy) && arena.is_zero_structural(dx);
            if both_zero {
                return arena.zero;
            }
            let two = arena.int(2);
            let x_sq = arena.pow(x_id, two);
            let y_sq = arena.pow(y_id, two);
            let denom = arena.add(&[x_sq, y_sq]);
            let x_dy = arena.mul(&[x_id, dy]);
            let y_dx = arena.mul(&[y_id, dx]);
            let numer = arena.sub(x_dy, y_dx);
            arena.div(numer, denom)
        }

        // d/dx(sinh(f)) = cosh(f) * f'
        ExprNode::Sinh(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let cosh_f = arena.intern(ExprNode::Cosh(inner));
            arena.mul(&[cosh_f, df])
        }

        // d/dx(cosh(f)) = sinh(f) * f'
        ExprNode::Cosh(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let sinh_f = arena.intern(ExprNode::Sinh(inner));
            arena.mul(&[sinh_f, df])
        }

        // d/dx(tanh(f)) = (1 - tanh^2(f)) * f'
        ExprNode::Tanh(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let tanh_f = arena.intern(ExprNode::Tanh(inner));
            let two = arena.int(2);
            let tanh_sq = arena.pow(tanh_f, two);
            let one = arena.one;
            let one_minus_tanh_sq = arena.sub(one, tanh_sq);
            arena.mul(&[one_minus_tanh_sq, df])
        }

        // d/dx(asinh(f)) = f' / sqrt(f^2 + 1)
        ExprNode::Asinh(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let two = arena.int(2);
            let f_sq = arena.pow(inner, two);
            let f_sq_plus_1 = arena.add(&[f_sq, one]);
            let sqrt_denom = arena.sqrt(f_sq_plus_1);
            arena.div(df, sqrt_denom)
        }

        // d/dx(acosh(f)) = f' / (sqrt(f - 1)·sqrt(f + 1)), SymPy's form: the
        // derivative of the principal acosh everywhere.  The single root
        // sqrt(f² − 1) has the wrong sign for f < −1 (acosh(−2)′ is
        // −1/√3, not 1/√3); found by the Rubi harness's self-test (0.24).
        ExprNode::Acosh(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let f_minus_1 = arena.sub(inner, one);
            let f_plus_1 = arena.add(&[inner, one]);
            let root_minus = arena.sqrt(f_minus_1);
            let root_plus = arena.sqrt(f_plus_1);
            let denom = arena.mul(&[root_minus, root_plus]);
            arena.div(df, denom)
        }

        // d/dx(atanh(f)) = f' / (1 - f^2)
        ExprNode::Atanh(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let two = arena.int(2);
            let f_sq = arena.pow(inner, two);
            let one_minus_f_sq = arena.sub(one, f_sq);
            arena.div(df, one_minus_f_sq)
        }

        // ── Gamma: d/dx(Γ(f)) = Γ(f) · ψ(f) · f' ────────────────
        ExprNode::Gamma(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let gamma_f = arena.gamma(inner);
            let digamma_f = arena.digamma(inner);
            arena.mul(&[gamma_f, digamma_f, df])
        }

        // ── LogGamma: d/dx(lnΓ(f)) = ψ(f) · f' ──────────────────
        ExprNode::LogGamma(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let digamma_f = arena.digamma(inner);
            arena.mul(&[digamma_f, df])
        }

        // ── Digamma: d/dx(ψ(f)) = ψ₁(f) · f'  (trigamma = Polygamma(1, f))
        ExprNode::Digamma(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let trigamma = arena.polygamma(one, inner);
            arena.mul(&[trigamma, df])
        }

        // ── Polygamma: d/dx(ψ⁽ⁿ⁾(f)) = ψ⁽ⁿ⁺¹⁾(f) · f'  (for constant n)
        ExprNode::Polygamma(n, inner) => {
            let dn = get_deriv(cache, n, arena);
            let df = get_deriv(cache, inner, arena);
            if !arena.is_zero_structural(dn) {
                // Differentiating w.r.t. the order is not elementary.
                let v = var_expr(arena, var);
                return arena.intern(ExprNode::Derivative(id, v));
            }
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let one = arena.one;
            let n_plus_1 = arena.add(&[n, one]);
            let next = arena.polygamma(n_plus_1, inner);
            arena.mul(&[next, df])
        }

        // ── Complex analysis ────────────────────────────────────────────
        //
        // re/im/conjugate/arg are not holomorphic, so d/dx only makes sense
        // as a derivative along the real axis.  When the differentiation
        // variable is provably real:
        //   d/dx re(f) = re(f'),  d/dx im(f) = im(f'),
        //   d/dx conj(f) = conj(f'),  d/dx arg(f) = im(f'/f).
        // Otherwise the derivative stays formal.
        ExprNode::Re(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            if !var_is_real(arena, var) {
                let v = var_expr(arena, var);
                return arena.intern(ExprNode::Derivative(id, v));
            }
            arena.re(df)
        }
        ExprNode::Im(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            if !var_is_real(arena, var) {
                let v = var_expr(arena, var);
                return arena.intern(ExprNode::Derivative(id, v));
            }
            arena.im(df)
        }
        ExprNode::Conjugate(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            if !var_is_real(arena, var) {
                let v = var_expr(arena, var);
                return arena.intern(ExprNode::Derivative(id, v));
            }
            arena.conjugate(df)
        }
        ExprNode::Arg(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            if !var_is_real(arena, var) {
                let v = var_expr(arena, var);
                return arena.intern(ExprNode::Derivative(id, v));
            }
            let ratio = arena.div(df, inner);
            arena.im(ratio)
        }

        // ── Si: d/dx Si(f) = sin(f)/f · f' ─────────────────────────────
        ExprNode::Si(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let sin_f = arena.sin(inner);
            let ratio = arena.div(sin_f, inner);
            let d = arena.mul(&[ratio, df]);
            // (0 where `f` is 0 on a region, as the product without a
            // condition: `sin f/f` is entire; the same for `Shi`, `E`, `K`, `Lₙ`)
            crate::base::canon::without_guards(arena, d)
        }

        // ── Ci: d/dx Ci(f) = cos(f)/f · f' ─────────────────────────────
        ExprNode::Ci(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let cos_f = arena.cos(inner);
            let ratio = arena.div(cos_f, inner);
            arena.mul(&[ratio, df])
        }

        // ── Ei: d/dx Ei(f) = e^f/f · f' ───────────────────────────────
        ExprNode::Ei(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let exp_f = arena.exp(inner);
            let ratio = arena.div(exp_f, inner);
            arena.mul(&[ratio, df])
        }

        // ── li: d/dx li(f) = f' / ln(f) ────────────────────────────────
        ExprNode::Li(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let ln_f = arena.ln(inner);
            arena.div(df, ln_f)
        }

        // ── ζ: no elementary derivative → formal (0 if argument is constant)
        ExprNode::Zeta(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // ── Kronecker delta: piecewise constant → 0
        ExprNode::KroneckerDelta(_, _) => arena.zero,

        // ── Erf: d/dx(erf(f)) = 2/√π · exp(-f²) · f' ────────────
        ExprNode::Erf(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let two = arena.int(2);
            let pi = arena.pi;
            let sqrt_pi = arena.sqrt(pi);
            let coeff = arena.div(two, sqrt_pi);
            let two2 = arena.int(2);
            let f_sq = arena.pow(inner, two2);
            let neg_f_sq = arena.neg(f_sq);
            let exp_neg_f_sq = arena.exp(neg_f_sq);
            arena.mul(&[coeff, exp_neg_f_sq, df])
        }

        // ── Erfc: d/dx(erfc(f)) = -2/√π · exp(-f²) · f' ─────────
        ExprNode::Erfc(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let two = arena.int(2);
            let pi = arena.pi;
            let sqrt_pi = arena.sqrt(pi);
            let coeff = arena.div(two, sqrt_pi);
            let neg_coeff = arena.neg(coeff);
            let two2 = arena.int(2);
            let f_sq = arena.pow(inner, two2);
            let neg_f_sq = arena.neg(f_sq);
            let exp_neg_f_sq = arena.exp(neg_f_sq);
            arena.mul(&[neg_coeff, exp_neg_f_sq, df])
        }

        // ── LambertW: d/dx(W(f)) = W(f) / (f · (1 + W(f))) · f' ──
        ExprNode::LambertW(inner) => {
            let df = get_deriv(cache, inner, arena);
            if arena.is_zero_structural(df) {
                return arena.zero;
            }
            let w_f = arena.lambertw(inner);
            let one = arena.one;
            let one_plus_w = arena.add(&[one, w_f]);
            let denom = arena.mul(&[inner, one_plus_w]);
            let frac = arena.div(w_f, denom);
            arena.mul(&[frac, df])
        }

        // ── Beta: leave as unevaluated derivative ──────────────────
        ExprNode::Beta(_, _) => {
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // Factorial: d/dx(n!) — leave as unevaluated derivative
        // (factorial is typically of integer-valued expressions)
        ExprNode::Factorial(_) => {
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // Binomial: leave as unevaluated derivative
        ExprNode::Binomial(_, _) => {
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // ── Apply (user-defined function), library function: chain rule ──
        // d/dx(f(u₁,…,uₙ)) = Σᵢ (∂f/∂uᵢ) · (duᵢ/dx)
        ExprNode::Apply(_, ref args)
        | ExprNode::Lib(_, ref args)
        | ExprNode::Internal(_, ref args) => {
            let args_clone = args.clone();

            // Library special functions with known derivative rules.
            if let ExprNode::Lib(f, _) = *arena.node(id)
                && f.arity().accepts(args_clone.len())
                && let Some(result) = diff_lib_fn(arena, id, f, &args_clone, cache)
            {
                return result;
            }

            let mut terms: SmallVec<[ExprId; 4]> = SmallVec::new();

            for (i, &arg) in args_clone.iter().enumerate() {
                let d_arg = get_deriv(cache, arg, arena);
                if arena.is_zero_structural(d_arg) {
                    continue;
                }
                // ∂f/∂(arg_i) — stays formal since f is unknown
                let partial = slot_partial(arena, id, &args_clone, i);
                terms.push(arena.mul(&[partial, d_arg]));
            }

            if terms.is_empty() {
                // All argument derivatives are zero — f applied to
                // constants is itself a constant.
                arena.zero
            } else if terms.len() == 1 {
                terms[0]
            } else {
                arena.add(&terms)
            }
        }

        // ── Derivative: leave as higher-order derivative ───────────
        // (zero in a variable it does not depend on: ∂/∂y f′(x) = 0).
        ExprNode::Derivative(_, _) => {
            if !crate::base::walk::has_free_symbol(arena, id, var) {
                return arena.zero;
            }
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // ── Integral: fundamental theorem of calculus ───────────────
        // d/dx(∫ f dx) = f when the integration variable matches the
        // differentiation variable.
        ExprNode::Integral(body, int_var) => {
            if let ExprNode::Symbol(int_sym) = arena.node(int_var)
                && *int_sym == var
            {
                return body;
            }
            // Different variable — zero if the integral does not depend
            // on it, else leave as unevaluated derivative.
            if !crate::base::walk::has_free_symbol(arena, id, var) {
                return arena.zero;
            }
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // ── DefiniteIntegral: Leibniz integral rule ─────────────────
        // d/dt ∫_{a(t)}^{b(t)} f(x, t) dx
        //   = f(b, t)·b'(t) − f(a, t)·a'(t) + ∫_{a}^{b} ∂f/∂t dx
        //
        // The integration variable is bound inside the body: when `t` is
        // that variable the body contributes nothing (only bounds that
        // happen to mention `t` do, which the two boundary terms handle).
        ExprNode::DefiniteIntegral(body, int_var, lo, hi) => {
            let var_is_bound = matches!(arena.node(int_var), ExprNode::Symbol(s) if *s == var);
            let mut terms: SmallVec<[ExprId; 3]> = SmallVec::new();

            let d_hi = get_deriv(cache, hi, arena);
            if !arena.is_zero_structural(d_hi) {
                let f_hi = arena.subs_structural(body, int_var, hi);
                terms.push(arena.mul(&[f_hi, d_hi]));
            }
            let d_lo = get_deriv(cache, lo, arena);
            if !arena.is_zero_structural(d_lo) {
                let f_lo = arena.subs_structural(body, int_var, lo);
                let t = arena.mul(&[f_lo, d_lo]);
                terms.push(arena.neg(t));
            }
            if !var_is_bound {
                let d_body = get_deriv(cache, body, arena);
                if !arena.is_zero_structural(d_body) {
                    terms.push(arena.definite_integral(d_body, int_var, lo, hi));
                }
            }

            match terms.len() {
                0 => arena.zero,
                1 => terms[0],
                _ => arena.add(&terms),
            }
        }

        // ── Floor/Ceiling: piecewise constant → derivative is 0 ────
        ExprNode::Floor(_) | ExprNode::Ceiling(_) => arena.zero,

        // ── Min/Max: complex piecewise derivative → leave unevaluated
        ExprNode::Min(_) | ExprNode::Max(_) => {
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // ── Sum: linearity — d/dx Sum(f, k, a, b) = Sum(d/dx f, k, a, b)
        // when the limits do not depend on x.  A sum whose limits depend
        // on x is not differentiable term by term (its number of terms
        // changes with x) and stays formal, as in SymPy; up to 0.28.0
        // `d/dx Σ_{k=0}^{x} k` was `Σ 0`, i.e. 0.  The summation variable is
        // bound in the body: when it is x, the body does not depend on the
        // outer x at all.
        ExprNode::Sum(body, sum_var, lo, hi) => {
            let limits_vary = crate::base::walk::has_free_symbol(arena, lo, var)
                || crate::base::walk::has_free_symbol(arena, hi, var);
            if limits_vary {
                let v = var_expr(arena, var);
                return arena.intern(ExprNode::Derivative(id, v));
            }
            if matches!(arena.node(sum_var), ExprNode::Symbol(s) if *s == var) {
                return arena.zero;
            }
            let dbody = get_deriv(cache, body, arena);
            arena.intern(ExprNode::Sum(dbody, sum_var, lo, hi))
        }

        // ── Product_: constant when x is not free in it, else formal ──
        ExprNode::Product_(_, _, _, _) => {
            if !crate::base::walk::has_free_symbol(arena, id, var) {
                return arena.zero;
            }
            let v = var_expr(arena, var);
            arena.intern(ExprNode::Derivative(id, v))
        }

        // ── RootSum: differentiate the body, keep polynomial and sumvar ──
        // d/dx RootSum(q, body(t,x), t) = RootSum(q, d/dx body(t,x), t)
        //
        // The derivative of a sum over roots is the sum of derivatives.
        // The polynomial q and bound variable t are unchanged; only the
        // body (which depends on x) is differentiated.
        ExprNode::RootSum(poly, body, sumvar) => {
            if let ExprNode::Symbol(sum_sym) = arena.node(sumvar)
                && *sum_sym == var
            {
                // `var` is bound in the polynomial and the body, and a
                // `RootSum` has no other operand: a constant.
                arena.zero
            } else {
                let dbody = get_deriv(cache, body, arena);
                tracing::trace!("diff: RootSum — differentiating body w.r.t. outer variable");
                arena.intern(ExprNode::RootSum(poly, dbody, sumvar))
            }
        }

        // ── Subs: chain rule through the point ──
        // d/dx [g(v, x)]_{v=p(x)} = [∂g/∂v]_{v=p}·p′(x) + [∂g/∂x]_{v=p}
        // (SymPy's `Subs._eval_derivative`); the second term is absent when
        // x is `v`, which is bound in `g`.  `∂g/∂v` for `v ≠ x` is a second
        // `diff` of `g`, taken only when `g` holds no `Subs` of its own, so
        // that nesting cannot recurse; otherwise the derivative stays formal.
        ExprNode::Subs(body, sub_var, point) => {
            let formal = |arena: &mut Arena| {
                let v = var_expr(arena, var);
                arena.intern(ExprNode::Derivative(id, v))
            };
            let ExprNode::Symbol(sub_sym) = *arena.node(sub_var) else {
                return formal(arena);
            };
            let mut terms: SmallVec<[ExprId; 2]> = SmallVec::new();
            let d_point = get_deriv(cache, point, arena);
            if !arena.is_zero_structural(d_point) {
                let d_body_v = if sub_sym == var {
                    get_deriv(cache, body, arena)
                } else if contains_subs(arena, body) {
                    return formal(arena);
                } else {
                    diff(arena, body, sub_var)
                };
                let at = arena.subs_structural(d_body_v, sub_var, point);
                terms.push(arena.mul(&[at, d_point]));
            }
            if sub_sym != var {
                let d_body_x = get_deriv(cache, body, arena);
                if !arena.is_zero_structural(d_body_x) {
                    terms.push(arena.subs_structural(d_body_x, sub_var, point));
                }
            }
            match terms.len() {
                0 => arena.zero,
                1 => terms[0],
                _ => arena.add(&terms),
            }
        }

        // ── Formal / unevaluated nodes: leave as unevaluated derivative ──
        ExprNode::Limit(_, _, _)
        | ExprNode::Series(_, _, _, _)
        | ExprNode::LaplaceTransform(_, _, _)
        | ExprNode::InverseLaplaceTransform(_, _, _)
        | ExprNode::Residue(_, _, _)
        | ExprNode::RootOf(_, _, _)
        | ExprNode::DSolve(_, _, _)
        | ExprNode::ConditionSet(_, _) => {
            // A node in which `var` is not free is a constant: its bound
            // variables (the `RootOf` polynomial's, a `Limit`'s) are not
            // `var`.  0.22 returned `Derivative(RootOf(…), x)` for every
            // `RootOf`, so no antiderivative containing one could be
            // differentiated back or evaluated (fuzz_integrate).
            let v = var_expr(arena, var);
            let free = crate::base::walk::free_symbols(arena, id);
            if !free.contains(&v) {
                return arena.zero;
            }
            arena.intern(ExprNode::Derivative(id, v))
        }
    }
}

/// The partial derivative of the application `id` = `f(a₀, …, aₙ₋₁)` in
/// its `i`-th argument slot, as a formal node (SymPy's form):
///
/// - `Derivative(f(…, x, …), x)` when `aᵢ` is a symbol `x` that no other
///   argument mentions — the derivative in `x` is then the one in slot `i`;
/// - `Subs(Derivative(f(…, ξ, …), ξ), ξ, aᵢ)` otherwise, for a fresh `ξ`:
///   `∂f/∂u (x²)` is `f′` evaluated at `x²`.  Up to 0.28 this was
///   `Derivative(f(x²), x²)`, a derivative in a non-symbol, which every
///   later pass misread (substituting `x = 1` gave `Derivative(f(1), 1)`),
///   and `f(x, x)′` was `2·Derivative(f(x, x), x)`, twice the total
///   derivative.
fn slot_partial(arena: &mut Arena, id: ExprId, args: &[ExprId], i: usize) -> ExprId {
    let arg = args[i];
    if let ExprNode::Symbol(s) = *arena.node(arg)
        && args
            .iter()
            .enumerate()
            .all(|(j, &a)| j == i || !crate::base::walk::has_free_symbol(arena, a, s))
    {
        return arena.intern(ExprNode::Derivative(id, arg));
    }
    let xi = crate::transforms::subs::fresh_symbol(arena, "_xi", args);
    // `id` with its argument `i` replaced by `xi` (a user function's
    // `Apply` or a library function's node alike).
    let mut k = 0usize;
    let slotted = arena.node(id).map_children(|c| {
        let r = if k == i { xi } else { c };
        k += 1;
        r
    });
    let body = match slotted {
        Some(node) => arena.make(node),
        None => id,
    };
    let d = arena.intern(ExprNode::Derivative(body, xi));
    crate::base::walk::subs_node(arena, d, xi, arg)
}

/// Look up the derivative of `id` from the cache.
/// Returns `arena.zero` if not found (shouldn't happen in correct usage).
#[inline]
fn get_deriv(cache: &FxHashMap<ExprId, ExprId>, id: ExprId, arena: &Arena) -> ExprId {
    cache.get(&id).copied().unwrap_or(arena.zero)
}

/// Does the tree rooted at `root` hold a `Subs` node?
fn contains_subs(arena: &Arena, root: ExprId) -> bool {
    crate::base::walk::post_order_ids(arena, root)
        .into_iter()
        .any(|id| matches!(arena.node(id), ExprNode::Subs(..)))
}

/// Reconstruct the Symbol ExprId for the variable.
fn var_expr(arena: &mut Arena, var: SymbolId) -> ExprId {
    arena.intern(ExprNode::Symbol(var))
}

/// Is the differentiation variable provably real?
///
/// Used by the `re`/`im`/`conjugate`/`arg` rules, which are only valid
/// for derivatives along the real axis.
fn var_is_real(arena: &mut Arena, var: SymbolId) -> bool {
    let v = var_expr(arena, var);
    Truth::from(crate::base::complex::is_real(arena, v)).is_true()
}

/// Derivative of the library function `f` applied to `args` (of the arity
/// `f` declares), with the chain rule applied; `None` when `f` has no rule
/// — the caller then differentiates it as an unknown function.
///
/// Exhaustive over [`LibFn`].  The integer sequences and combinatorial
/// counts (`factorial2`, `fibonacci`, `stirling2`, …) are functions of an
/// integer argument and have no derivative rule; `lambertw(x, k)` is
/// differentiated on its branch (the principal branch is the dedicated
/// `ExprNode::LambertW` node).
fn diff_lib_fn(
    arena: &mut Arena,
    id: ExprId,
    f: LibFn,
    args: &[ExprId],
    cache: &FxHashMap<ExprId, ExprId>,
) -> Option<ExprId> {
    match f {
        LibFn::BesselJ
        | LibFn::BesselY
        | LibFn::BesselI
        | LibFn::BesselK
        | LibFn::Legendre
        | LibFn::ChebyshevT
        | LibFn::ChebyshevU
        | LibFn::Hermite
        | LibFn::Laguerre => diff_known_apply(arena, f, args, cache),
        LibFn::Erfi
        | LibFn::ErfInv
        | LibFn::ErfcInv
        | LibFn::ExpInt
        | LibFn::Shi
        | LibFn::Chi
        | LibFn::FresnelS
        | LibFn::FresnelC
        | LibFn::LowerGamma
        | LibFn::UpperGamma
        | LibFn::PolyLog
        | LibFn::DirichletEta
        | LibFn::AiryAi
        | LibFn::AiryBi
        | LibFn::AiryAiPrime
        | LibFn::AiryBiPrime
        | LibFn::EllipticK
        | LibFn::EllipticE
        | LibFn::EllipticF
        | LibFn::EllipticPi
        | LibFn::Gegenbauer
        | LibFn::Jacobi
        | LibFn::AssocLegendre
        | LibFn::AssocLaguerre
        | LibFn::BetaInc
        | LibFn::BetaIncRegularized => diff_special_09(arena, id, f, args, cache),
        LibFn::Factorial2
        | LibFn::Subfactorial
        | LibFn::RisingFactorial
        | LibFn::FallingFactorial
        | LibFn::Fibonacci
        | LibFn::Lucas
        | LibFn::Bernoulli
        | LibFn::Harmonic
        | LibFn::Catalan
        | LibFn::Bell
        | LibFn::EulerNumber
        | LibFn::Stirling1
        | LibFn::Stirling2
        | LibFn::PartitionCount => None,
        LibFn::LambertW => diff_lambertw_call(arena, args, cache),
    }
}

/// `d/dx W_k(f) = W_k(f)/(f·(1 + W_k(f)))·f′` on every branch `k` (SymPy's
/// `LambertW.fdiff`), for `lambertw(f)` and `lambertw(f, k)`; `None` (a
/// formal derivative) when the branch index depends on the variable.
fn diff_lambertw_call(
    arena: &mut Arena,
    args: &[ExprId],
    cache: &FxHashMap<ExprId, ExprId>,
) -> Option<ExprId> {
    let f = args[0];
    let k = args.get(1).copied().unwrap_or(arena.zero);
    let dk = get_deriv(cache, k, arena);
    if !arena.is_zero_structural(dk) {
        return None;
    }
    let df = get_deriv(cache, f, arena);
    if arena.is_zero_structural(df) {
        return Some(arena.zero);
    }
    let w = arena.lambertw_branch(f, k);
    let one = arena.one;
    let one_plus_w = arena.add(&[one, w]);
    let denom = arena.mul(&[f, one_plus_w]);
    let frac = arena.div(w, denom);
    Some(arena.mul(&[frac, df]))
}

/// Derivative rules for library `Apply` functions whose derivative has a
/// closed form in terms of the same family (chain rule applied):
///
/// * Bessel: `Jᵥ' = (Jᵥ₋₁ − Jᵥ₊₁)/2`, `Yᵥ'` likewise,
///   `Iᵥ' = (Iᵥ₋₁ + Iᵥ₊₁)/2`, `Kᵥ' = −(Kᵥ₋₁ + Kᵥ₊₁)/2`
/// * Legendre: `Pₙ' = n (x Pₙ − Pₙ₋₁) / (x² − 1)`
/// * Chebyshev: `Tₙ' = n Uₙ₋₁`, `Uₙ' = ((n+1) Tₙ₊₁ − x Uₙ) / (x² − 1)`
/// * Hermite: `Hₙ' = 2n Hₙ₋₁`
/// * Laguerre: `Lₙ' = (n Lₙ − n Lₙ₋₁) / x`
///
/// Returns `None` when the function is not one of these or when the
/// order/degree parameter depends on the variable — the caller then falls
/// back to a formal derivative.
fn diff_known_apply(
    arena: &mut Arena,
    f: LibFn,
    args: &[ExprId],
    cache: &FxHashMap<ExprId, ExprId>,
) -> Option<ExprId> {
    let [param, x] = args else {
        return None;
    };
    let (param, x) = (*param, *x);

    // The order / degree must be constant w.r.t. the variable.
    let dparam = get_deriv(cache, param, arena);
    if !arena.is_zero_structural(dparam) {
        return None;
    }
    let dx = get_deriv(cache, x, arena);
    if arena.is_zero_structural(dx) {
        return Some(arena.zero);
    }

    let one = arena.one;
    let two = arena.int(2);
    let half = arena.rational(1, 2);
    let p_minus_1 = arena.sub(param, one);
    let p_plus_1 = arena.add(&[param, one]);

    let outer = match f {
        LibFn::BesselJ => {
            let a = arena.besselj(p_minus_1, x);
            let b = arena.besselj(p_plus_1, x);
            let d = arena.sub(a, b);
            arena.mul(&[half, d])
        }
        LibFn::BesselY => {
            let a = arena.bessely(p_minus_1, x);
            let b = arena.bessely(p_plus_1, x);
            let d = arena.sub(a, b);
            arena.mul(&[half, d])
        }
        LibFn::BesselI => {
            let a = arena.besseli(p_minus_1, x);
            let b = arena.besseli(p_plus_1, x);
            let s = arena.add(&[a, b]);
            arena.mul(&[half, s])
        }
        LibFn::BesselK => {
            let a = arena.besselk(p_minus_1, x);
            let b = arena.besselk(p_plus_1, x);
            let s = arena.add(&[a, b]);
            let neg_half = arena.rational(-1, 2);
            arena.mul(&[neg_half, s])
        }
        LibFn::Legendre => {
            // Pₙ' = n (x Pₙ − Pₙ₋₁) / (x² − 1)
            let pn = arena.legendre(param, x);
            let pn_1 = arena.legendre(p_minus_1, x);
            let x_pn = arena.mul(&[x, pn]);
            let numer_inner = arena.sub(x_pn, pn_1);
            let numer = arena.mul(&[param, numer_inner]);
            let x2 = arena.pow(x, two);
            let denom = arena.sub(x2, one);
            arena.div(numer, denom)
        }
        LibFn::ChebyshevT => {
            // Tₙ' = n Uₙ₋₁
            let u = arena.chebyshev_u(p_minus_1, x);
            arena.mul(&[param, u])
        }
        LibFn::ChebyshevU => {
            // Uₙ' = ((n+1) Tₙ₊₁ − x Uₙ) / (x² − 1)
            let t = arena.chebyshev_t(p_plus_1, x);
            let un = arena.chebyshev_u(param, x);
            let a = arena.mul(&[p_plus_1, t]);
            let b = arena.mul(&[x, un]);
            let numer = arena.sub(a, b);
            let x2 = arena.pow(x, two);
            let denom = arena.sub(x2, one);
            arena.div(numer, denom)
        }
        LibFn::Hermite => {
            // Hₙ' = 2n Hₙ₋₁
            let h = arena.hermite(p_minus_1, x);
            arena.mul(&[two, param, h])
        }
        // (the quotient below has no value where the argument is 0)
        LibFn::Laguerre if arena.is_zero_structural(param) => arena.zero(),
        LibFn::Laguerre => {
            // Lₙ' = (n Lₙ − n Lₙ₋₁) / x
            let ln_ = arena.laguerre(param, x);
            let ln_1 = arena.laguerre(p_minus_1, x);
            let d = arena.sub(ln_, ln_1);
            let numer = arena.mul(&[param, d]);
            arena.div(numer, x)
        }
        _ => return None,
    };

    let d = arena.mul(&[outer, dx]);
    if f == LibFn::Laguerre {
        return Some(crate::base::canon::without_guards(arena, d));
    }
    Some(d)
}

/// `2/√π`.
fn two_over_sqrt_pi(arena: &mut Arena) -> ExprId {
    let two = arena.int(2);
    let sqrt_pi = arena.sqrt(arena.pi);
    arena.div(two, sqrt_pi)
}

/// `π f² / 2`.
fn half_pi_sq(arena: &mut Arena, f: ExprId) -> ExprId {
    let two = arena.int(2);
    let f2 = arena.pow(f, two);
    let half = arena.rational(1, 2);
    arena.mul(&[half, arena.pi, f2])
}

/// Derivative rules for the 0.9 special functions (chain rule applied):
///
/// * `erfi' = 2e^{x²}/√π`, `erfinv' = (√π/2) e^{erfinv²}`, `erfcinv' = −(√π/2) e^{erfcinv²}`
/// * `E_n' = −E_{n−1}`, `Shi' = sinh x / x`, `Chi' = cosh x / x`
/// * `S' = sin(πx²/2)`, `C' = cos(πx²/2)`
/// * `∂ₓ γ(s, x) = x^{s−1} e^{−x}`, `∂ₓ Γ(s, x) = −x^{s−1} e^{−x}`
/// * `Li_s' = Li_{s−1}(z)/z`, `η'` formal
/// * `Ai' = airyaiprime`, `Ai'' = x Ai`, likewise for `Bi`
/// * `K' = (E − (1−m)K)/(2m(1−m))`, `E' = (E − K)/(2m)`
/// * `∂_φ F(φ|m) = 1/√(1 − m sin²φ)`; `∂_m F` formal
/// * `∂_n Π`, `∂_m Π` in terms of `K`, `E`, `Π`
/// * `C_n^{(a)}' = 2a C_{n−1}^{(a+1)}`, `P_n^{(a,b)}' = (n+a+b+1)/2 P_{n−1}^{(a+1,b+1)}`,
///   `P_n^{m}' = (n x P_n^m − (n+m) P_{n−1}^m)/(x²−1)`, `L_n^{(a)}' = −L_{n−1}^{(a+1)}`
/// * `∂_{x₂} B_{(x₁,x₂)}(a,b) = x₂^{a−1}(1−x₂)^{b−1}`, `∂_{x₁} = −x₁^{a−1}(1−x₁)^{b−1}`
///   (divided by `B(a,b)` for the regularised form); `∂_a`, `∂_b` formal
///
/// Parameters (order, degree, `s`, …) must be constant with respect to the
/// variable; otherwise a formal `Derivative` is produced.  Returns `None`
/// for functions outside this family.
fn diff_special_09(
    arena: &mut Arena,
    id: ExprId,
    name: LibFn,
    args: &[ExprId],
    cache: &FxHashMap<ExprId, ExprId>,
) -> Option<ExprId> {
    // Formal derivative of the whole node: used when a parameter depends on
    // the variable (or the rule is unknown, e.g. η).
    // `slot` is the argument's position (see `slot_partial`).
    let formal = |arena: &mut Arena, slot: usize| -> ExprId {
        let partial = slot_partial(arena, id, args, slot);
        let d = get_deriv(cache, args[slot], arena);
        arena.mul(&[partial, d])
    };

    // ── Unary functions of x ──
    let unary_rule = |arena: &mut Arena, f: ExprId| -> Option<ExprId> {
        Some(match name {
            LibFn::Erfi => {
                let two = arena.int(2);
                let f2 = arena.pow(f, two);
                let e = arena.exp(f2);
                let c = two_over_sqrt_pi(arena);
                arena.mul(&[c, e])
            }
            LibFn::ErfInv | LibFn::ErfcInv => {
                let two = arena.int(2);
                let w = apply_named(arena, name, &[f]);
                let w2 = arena.pow(w, two);
                let e = arena.exp(w2);
                let sqrt_pi = arena.sqrt(arena.pi);
                let half = arena.rational(if name == LibFn::ErfInv { 1 } else { -1 }, 2);
                arena.mul(&[half, sqrt_pi, e])
            }
            LibFn::Shi => {
                let s = arena.sinh(f);
                arena.div(s, f)
            }
            LibFn::Chi => {
                let c = arena.cosh(f);
                arena.div(c, f)
            }
            LibFn::FresnelS => {
                let a = half_pi_sq(arena, f);
                arena.sin(a)
            }
            LibFn::FresnelC => {
                let a = half_pi_sq(arena, f);
                arena.cos(a)
            }
            LibFn::AiryAi => apply_named(arena, LibFn::AiryAiPrime, &[f]),
            LibFn::AiryBi => apply_named(arena, LibFn::AiryBiPrime, &[f]),
            LibFn::AiryAiPrime => {
                let ai = apply_named(arena, LibFn::AiryAi, &[f]);
                arena.mul(&[f, ai])
            }
            LibFn::AiryBiPrime => {
                let bi = apply_named(arena, LibFn::AiryBi, &[f]);
                arena.mul(&[f, bi])
            }
            LibFn::EllipticK => {
                // (E − (1−m)K) / (2m(1−m))
                let k = apply_named(arena, LibFn::EllipticK, &[f]);
                let e = apply_named(arena, LibFn::EllipticE, &[f]);
                let one_minus_m = arena.sub(arena.one, f);
                let t = arena.mul(&[one_minus_m, k]);
                let numer = arena.sub(e, t);
                let two = arena.int(2);
                let denom = arena.mul(&[two, f, one_minus_m]);
                arena.div(numer, denom)
            }
            LibFn::EllipticE => {
                // (E − K) / (2m)
                let k = apply_named(arena, LibFn::EllipticK, &[f]);
                let e = apply_named(arena, LibFn::EllipticE, &[f]);
                let numer = arena.sub(e, k);
                let two = arena.int(2);
                let denom = arena.mul(&[two, f]);
                arena.div(numer, denom)
            }
            _ => return None,
        })
    };

    match (name, args.len()) {
        (
            LibFn::Erfi
            | LibFn::ErfInv
            | LibFn::ErfcInv
            | LibFn::Shi
            | LibFn::Chi
            | LibFn::FresnelS
            | LibFn::FresnelC
            | LibFn::AiryAi
            | LibFn::AiryBi
            | LibFn::AiryAiPrime
            | LibFn::AiryBiPrime
            | LibFn::EllipticK
            | LibFn::EllipticE,
            1,
        ) => {
            let f = args[0];
            let df = get_deriv(cache, f, arena);
            if arena.is_zero_structural(df) {
                return Some(arena.zero);
            }
            let outer = unary_rule(arena, f)?;
            let d = arena.mul(&[outer, df]);
            if matches!(name, LibFn::Shi | LibFn::EllipticK | LibFn::EllipticE) {
                return Some(crate::base::canon::without_guards(arena, d));
            }
            Some(d)
        }
        (LibFn::DirichletEta, 1) => {
            let df = get_deriv(cache, args[0], arena);
            if arena.is_zero_structural(df) {
                return Some(arena.zero);
            }
            Some(formal(arena, 0))
        }
        // ── (parameter, x) functions ──
        (LibFn::ExpInt | LibFn::LowerGamma | LibFn::UpperGamma | LibFn::PolyLog, 2) => {
            let (p, f) = (args[0], args[1]);
            let dp = get_deriv(cache, p, arena);
            let df = get_deriv(cache, f, arena);
            if !arena.is_zero_structural(dp) {
                // Parameter derivatives have no elementary form.
                let mut terms: SmallVec<[ExprId; 2]> = SmallVec::new();
                terms.push(formal(arena, 0));
                if !arena.is_zero_structural(df) {
                    terms.push(formal(arena, 1));
                }
                return Some(arena.add(&terms));
            }
            if arena.is_zero_structural(df) {
                return Some(arena.zero);
            }
            let p_minus_1 = arena.sub(p, arena.one);
            let outer = match name {
                LibFn::ExpInt => {
                    let e = apply_named(arena, LibFn::ExpInt, &[p_minus_1, f]);
                    arena.neg(e)
                }
                LibFn::LowerGamma | LibFn::UpperGamma => {
                    let x_pow = arena.pow(f, p_minus_1);
                    let neg_f = arena.neg(f);
                    let e = arena.exp(neg_f);
                    let v = arena.mul(&[x_pow, e]);
                    if name == LibFn::LowerGamma {
                        v
                    } else {
                        arena.neg(v)
                    }
                }
                _ => {
                    let li = apply_named(arena, LibFn::PolyLog, &[p_minus_1, f]);
                    arena.div(li, f)
                }
            };
            Some(arena.mul(&[outer, df]))
        }
        (LibFn::EllipticF, 2) => {
            let (phi, m) = (args[0], args[1]);
            let dphi = get_deriv(cache, phi, arena);
            let dm = get_deriv(cache, m, arena);
            let mut terms: SmallVec<[ExprId; 2]> = SmallVec::new();
            if !arena.is_zero_structural(dphi) {
                // 1/√(1 − m sin²φ)
                let s = arena.sin(phi);
                let two = arena.int(2);
                let s2 = arena.pow(s, two);
                let ms2 = arena.mul(&[m, s2]);
                let inner = arena.sub(arena.one, ms2);
                let root = arena.sqrt(inner);
                let outer = arena.div(arena.one, root);
                terms.push(arena.mul(&[outer, dphi]));
            }
            if !arena.is_zero_structural(dm) {
                terms.push(formal(arena, 1));
            }
            Some(match terms.len() {
                0 => arena.zero,
                1 => terms[0],
                _ => arena.add(&terms),
            })
        }
        (LibFn::EllipticPi, 2) => {
            let (n, m) = (args[0], args[1]);
            let dn = get_deriv(cache, n, arena);
            let dm = get_deriv(cache, m, arena);
            if arena.is_zero_structural(dn) && arena.is_zero_structural(dm) {
                return Some(arena.zero);
            }
            let k = apply_named(arena, LibFn::EllipticK, &[m]);
            let e = apply_named(arena, LibFn::EllipticE, &[m]);
            let pi_nm = apply_named(arena, LibFn::EllipticPi, &[n, m]);
            let two = arena.int(2);
            let m_minus_n = arena.sub(m, n);
            let mut terms: SmallVec<[ExprId; 2]> = SmallVec::new();
            if !arena.is_zero_structural(dn) {
                // (E + (m−n)K/n + (n²−m)Π/n) / (2(m−n)(n−1))
                let t1 = arena.mul(&[m_minus_n, k]);
                let t1 = arena.div(t1, n);
                let n2 = arena.pow(n, two);
                let n2_minus_m = arena.sub(n2, m);
                let t2 = arena.mul(&[n2_minus_m, pi_nm]);
                let t2 = arena.div(t2, n);
                let numer = arena.add(&[e, t1, t2]);
                let n_minus_1 = arena.sub(n, arena.one);
                let denom = arena.mul(&[two, m_minus_n, n_minus_1]);
                let outer = arena.div(numer, denom);
                terms.push(arena.mul(&[outer, dn]));
            }
            if !arena.is_zero_structural(dm) {
                // (E/(m−1) + Π) / (2(n−m))
                let m_minus_1 = arena.sub(m, arena.one);
                let t = arena.div(e, m_minus_1);
                let numer = arena.add(&[t, pi_nm]);
                let n_minus_m = arena.sub(n, m);
                let denom = arena.mul(&[two, n_minus_m]);
                let outer = arena.div(numer, denom);
                terms.push(arena.mul(&[outer, dm]));
            }
            Some(if terms.len() == 1 {
                terms[0]
            } else {
                arena.add(&terms)
            })
        }
        // ── Orthogonal polynomials with parameters: (n, params…, x) ──
        (LibFn::Gegenbauer | LibFn::AssocLegendre | LibFn::AssocLaguerre, 3)
        | (LibFn::Jacobi, 4) => {
            let x = args[args.len() - 1];
            let params = &args[..args.len() - 1];
            for &p in params {
                let dp = get_deriv(cache, p, arena);
                if !arena.is_zero_structural(dp) {
                    // Parameter depends on the variable: formal derivative.
                    let mut terms: SmallVec<[ExprId; 4]> = SmallVec::new();
                    for (slot, &a) in args.iter().enumerate() {
                        let da = get_deriv(cache, a, arena);
                        if !arena.is_zero_structural(da) {
                            terms.push(formal(arena, slot));
                        }
                    }
                    return Some(arena.add(&terms));
                }
            }
            let dx = get_deriv(cache, x, arena);
            if arena.is_zero_structural(dx) {
                return Some(arena.zero);
            }
            let n = params[0];
            let n_minus_1 = arena.sub(n, arena.one);
            let outer = match name {
                LibFn::Gegenbauer => {
                    // 2a C_{n−1}^{(a+1)}
                    let a = params[1];
                    let a_plus_1 = arena.add(&[a, arena.one]);
                    let c = apply_named(arena, LibFn::Gegenbauer, &[n_minus_1, a_plus_1, x]);
                    let two = arena.int(2);
                    arena.mul(&[two, a, c])
                }
                LibFn::Jacobi => {
                    // (n + a + b + 1)/2 · P_{n−1}^{(a+1, b+1)}
                    let (a, b) = (params[1], params[2]);
                    let a_plus_1 = arena.add(&[a, arena.one]);
                    let b_plus_1 = arena.add(&[b, arena.one]);
                    let p = apply_named(arena, LibFn::Jacobi, &[n_minus_1, a_plus_1, b_plus_1, x]);
                    let s = arena.add(&[n, a, b, arena.one]);
                    let half = arena.rational(1, 2);
                    arena.mul(&[half, s, p])
                }
                LibFn::AssocLegendre => {
                    // (n x P_n^m − (n+m) P_{n−1}^m) / (x² − 1)
                    let m = params[1];
                    let pn = apply_named(arena, LibFn::AssocLegendre, &[n, m, x]);
                    let pn1 = apply_named(arena, LibFn::AssocLegendre, &[n_minus_1, m, x]);
                    // (the degree 0 has no such term, whatever `x` is)
                    let t1 = if arena.is_zero_structural(n) {
                        n
                    } else {
                        arena.mul(&[n, x, pn])
                    };
                    let n_plus_m = arena.add(&[n, m]);
                    let t2 = arena.mul(&[n_plus_m, pn1]);
                    let numer = arena.sub(t1, t2);
                    let two = arena.int(2);
                    let x2 = arena.pow(x, two);
                    let denom = arena.sub(x2, arena.one);
                    arena.div(numer, denom)
                }
                _ => {
                    // −L_{n−1}^{(a+1)}
                    let a = params[1];
                    let a_plus_1 = arena.add(&[a, arena.one]);
                    let l = apply_named(arena, LibFn::AssocLaguerre, &[n_minus_1, a_plus_1, x]);
                    arena.neg(l)
                }
            };
            Some(arena.mul(&[outer, dx]))
        }
        // ── Incomplete beta: (a, b, x1, x2) ──
        (LibFn::BetaInc | LibFn::BetaIncRegularized, 4) => {
            let (a, b, x1, x2) = (args[0], args[1], args[2], args[3]);
            let dx1 = get_deriv(cache, x1, arena);
            let dx2 = get_deriv(cache, x2, arena);
            let mut terms: SmallVec<[ExprId; 4]> = SmallVec::new();
            // Parameter derivatives have no elementary form.
            for (slot, p) in [a, b].into_iter().enumerate() {
                let dp = get_deriv(cache, p, arena);
                if !arena.is_zero_structural(dp) {
                    terms.push(formal(arena, slot));
                }
            }
            // ∂/∂x₂ = x₂^{a−1}(1−x₂)^{b−1} [/ B(a,b)],  ∂/∂x₁ = −(same at x₁).
            let integrand = |arena: &mut Arena, t: ExprId| -> ExprId {
                let a_minus_1 = arena.sub(a, arena.one);
                let b_minus_1 = arena.sub(b, arena.one);
                let one_minus_t = arena.sub(arena.one, t);
                let p1 = arena.pow(t, a_minus_1);
                let p2 = arena.pow(one_minus_t, b_minus_1);
                let v = arena.mul(&[p1, p2]);
                if name == LibFn::BetaIncRegularized {
                    let beta = arena.beta(a, b);
                    // (`1/B(a, 0)` is 0 whatever the powers beside it are)
                    let reciprocal = arena.pow(beta, arena.neg_one);
                    if arena.is_zero_structural(reciprocal) {
                        return arena.zero;
                    }
                    arena.div(v, beta)
                } else {
                    v
                }
            };
            if !arena.is_zero_structural(dx2) {
                let f = integrand(arena, x2);
                terms.push(arena.mul(&[f, dx2]));
            }
            if !arena.is_zero_structural(dx1) {
                let f = integrand(arena, x1);
                let neg_f = arena.neg(f);
                terms.push(arena.mul(&[neg_f, dx1]));
            }
            Some(match terms.len() {
                0 => arena.zero,
                1 => terms[0],
                _ => arena.add(&terms),
            })
        }
        _ => None,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::arena::Arena;

    fn sym(a: &mut Arena, name: &str) -> ExprId {
        a.symbol(name)
    }

    fn display(a: &Arena, id: ExprId) -> String {
        a.display(id).to_string()
    }

    // ── Constants ───────────────────────────────────────────────────

    #[test]
    fn diff_constant_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let five = a.int(5);
        assert_eq!(diff(&mut a, five, x), a.zero);
    }

    #[test]
    fn diff_pi_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let pi = a.pi;
        let result = diff(&mut a, pi, x);
        assert_eq!(result, a.zero);
    }

    #[test]
    fn diff_other_symbol_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        assert_eq!(diff(&mut a, y, x), a.zero);
    }

    // ── d/dx(x) = 1 ────────────────────────────────────────────────

    #[test]
    fn diff_x_is_one() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        assert_eq!(diff(&mut a, x, x), a.one);
    }

    // ── Linearity: Add ──────────────────────────────────────────────

    #[test]
    fn diff_add() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let three = a.int(3);
        // d/dx(x + 3) = 1
        let expr = a.add(&[x, three]);
        let result = diff(&mut a, expr, x);
        assert_eq!(result, a.one);
    }

    #[test]
    fn diff_add_two_xs() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        // d/dx(x + x) = d/dx(2x) = 2
        let expr = a.add(&[x, x]);
        let result = diff(&mut a, expr, x);
        let two = a.int(2);
        assert_eq!(result, two);
    }

    // ── Product rule ────────────────────────────────────────────────

    #[test]
    fn diff_mul_constant_times_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let three = a.int(3);
        // d/dx(3*x) = 3
        let expr = a.mul(&[three, x]);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "3");
    }

    #[test]
    fn diff_mul_x_times_y() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        // d/dx(x*y) = y
        let expr = a.mul(&[x, y]);
        let result = diff(&mut a, expr, x);
        assert_eq!(result, y);
    }

    #[test]
    fn diff_mul_x_times_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        // d/dx(x*x) = d/dx(x^2) = 2*x
        // But x*x canonicalizes to x^2, and diff of x^2 uses power rule.
        let expr = a.mul(&[x, x]);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "2*x");
    }

    #[test]
    fn diff_product_three_factors() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let z = sym(&mut a, "z");
        // d/dx(x*y*z) = y*z  (only x depends on x)
        let expr = a.mul(&[x, y, z]);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "y*z");
    }

    // ── Power rule ──────────────────────────────────────────────────

    #[test]
    fn diff_x_squared() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let expr = a.pow(x, two);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "2*x");
    }

    #[test]
    fn diff_x_cubed() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let three = a.int(3);
        let expr = a.pow(x, three);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "3*x^2");
    }

    #[test]
    fn diff_x_to_the_one() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        // x^1 canonicalizes to x, so diff gives 1.
        let one = a.one;
        let expr = a.pow(x, one);
        assert_eq!(expr, x); // canonical: x^1 = x
        let result = diff(&mut a, expr, x);
        assert_eq!(result, a.one);
    }

    #[test]
    fn diff_constant_power() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let three = a.int(3);
        // d/dx(2^3) = 0 (constant)
        let expr = a.pow(two, three);
        let result = diff(&mut a, expr, x);
        assert_eq!(result, a.zero);
    }

    // ── Chain rule with power ───────────────────────────────────────

    #[test]
    fn diff_sin_x_squared() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        // d/dx(sin(x)^2) = 2*sin(x)*cos(x)
        let sin_x = a.sin(x);
        let expr = a.pow(sin_x, two);
        let result = diff(&mut a, expr, x);
        let s = display(&a, result);
        assert!(s.contains("2"), "should contain 2, got: {s}");
        assert!(s.contains("sin"), "should contain sin, got: {s}");
        assert!(s.contains("cos"), "should contain cos, got: {s}");
    }

    // ── Neg ─────────────────────────────────────────────────────────

    #[test]
    fn diff_neg_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let expr = a.neg(x);
        let result = diff(&mut a, expr, x);
        assert_eq!(result, a.neg_one);
    }

    // ── Trigonometric functions ──────────────────────────────────────

    #[test]
    fn diff_sin_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let expr = a.sin(x);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "cos(x)");
    }

    #[test]
    fn diff_cos_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let expr = a.cos(x);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "-sin(x)");
    }

    #[test]
    fn diff_tan_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let expr = a.tan(x);
        let result = diff(&mut a, expr, x);
        let s = display(&a, result);
        // Should be 1 + tan(x)^2
        assert!(s.contains("tan"), "should contain tan, got: {s}");
    }

    #[test]
    fn diff_sin_chain_rule() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x_sq = a.pow(x, two);
        // d/dx(sin(x^2)) = cos(x^2) * 2*x = 2*x*cos(x^2)
        let expr = a.sin(x_sq);
        let result = diff(&mut a, expr, x);
        let s = display(&a, result);
        assert!(s.contains("cos"), "should contain cos, got: {s}");
        assert!(s.contains("2"), "should contain 2, got: {s}");
        assert!(s.contains("x"), "should contain x, got: {s}");
    }

    // ── Exponential and logarithm ───────────────────────────────────

    #[test]
    fn diff_exp_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let expr = a.exp(x);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "exp(x)");
    }

    #[test]
    fn diff_ln_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let expr = a.ln(x);
        let result = diff(&mut a, expr, x);
        assert_eq!(display(&a, result), "1/x");
    }

    #[test]
    fn diff_exp_chain_rule() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let two_x = a.mul(&[two, x]);
        // d/dx(exp(2*x)) = 2*exp(2*x)
        let expr = a.exp(two_x);
        let result = diff(&mut a, expr, x);
        let s = display(&a, result);
        assert!(s.contains("exp"), "should contain exp, got: {s}");
        assert!(s.contains("2"), "should contain 2, got: {s}");
    }

    // ── Sqrt ────────────────────────────────────────────────────────

    #[test]
    fn diff_sqrt_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let expr = a.sqrt(x);
        let result = diff(&mut a, expr, x);
        let s = display(&a, result);
        // Should be 1/(2*sqrt(x)) = (1/2) * sqrt(x)^(-1)
        assert!(s.contains("sqrt") || s.contains("1/2"), "got: {s}");
    }

    // ── Polynomial differentiation ──────────────────────────────────

    #[test]
    fn diff_polynomial() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let three = a.int(3);

        // d/dx(x^3 + 2*x^2 + x + 5)
        let x3 = a.pow(x, three);
        let x2 = a.pow(x, two);
        let two_x2 = a.mul(&[two, x2]);
        let five = a.int(5);
        let expr = a.add(&[x3, two_x2, x, five]);
        let result = diff(&mut a, expr, x);
        // = 3*x^2 + 4*x + 1
        let s = display(&a, result);
        assert!(s.contains("3*x^2"), "should contain 3*x^2, got: {s}");
        assert!(s.contains("4*x"), "should contain 4*x, got: {s}");
        assert!(s.contains('1'), "should contain 1, got: {s}");
    }

    // ── Higher-order derivatives ─────────────────────────────────────

    #[test]
    fn diff_second_derivative() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let three = a.int(3);
        // d²/dx²(x^3) = d/dx(3*x^2) = 6*x
        let expr = a.pow(x, three);
        let first = diff(&mut a, expr, x);
        let second = diff(&mut a, first, x);
        assert_eq!(display(&a, second), "6*x");
    }

    // ── Deep expression (stack safety) ──────────────────────────────

    #[test]
    fn diff_deep_expression_no_stack_overflow() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");

        // Build sin(sin(sin(...sin(x)...))) 100 levels deep.
        let mut expr = x;
        for _ in 0..100 {
            expr = a.sin(expr);
        }

        // Should not stack-overflow.
        let result = diff(&mut a, expr, x);
        assert_ne!(
            result, a.zero,
            "derivative of sin^100(x) should not be zero"
        );
    }

    // ── Product rule: x * sin(x) ────────────────────────────────────

    #[test]
    fn diff_x_times_sin_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        // d/dx(x * sin(x)) = sin(x) + x*cos(x)
        let sin_x = a.sin(x);
        let expr = a.mul(&[x, sin_x]);
        let result = diff(&mut a, expr, x);
        let s = display(&a, result);
        assert!(s.contains("sin"), "should contain sin, got: {s}");
        assert!(s.contains("cos"), "should contain cos, got: {s}");
    }

    // ── Fundamental theorem of calculus ──────────────────────────────

    #[test]
    fn diff_integral_fundamental_theorem() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        // d/dx(∫ x^2 dx) = x^2
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let integral = a.intern(crate::base::node::ExprNode::Integral(x2, x));
        let result = diff(&mut a, integral, x);
        assert_eq!(display(&a, result), "x^2");
    }

    #[test]
    fn diff_integral_different_var_is_zero_or_stays_unevaluated() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        // d/dx(∫ y dy) = 0: the integral does not depend on x (SymPy 1.14:
        // `Integral(y, y).diff(x)` is 0; up to 0.28 it stayed formal).
        let integral = a.intern(crate::base::node::ExprNode::Integral(y, y));
        let result = diff(&mut a, integral, x);
        assert_eq!(display(&a, result), "0");
        // d/dx(∫ x·y dy) stays as Derivative(Integral(x*y, y), x).
        let xy = a.mul(&[x, y]);
        let integral = a.intern(crate::base::node::ExprNode::Integral(xy, y));
        let result = diff(&mut a, integral, x);
        assert_eq!(display(&a, result), "Derivative(Integral(x*y, y), x)");
    }

    // ── Apply chain rule (Wave C) ───────────────────────────────────

    #[test]
    fn diff_apply_constant_arg_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let three = a.int(3);
        let f_sid = a.symbols.intern("f");
        let apply = a.intern(ExprNode::Apply(f_sid, smallvec::smallvec![three]));
        let result = diff(&mut a, apply, x);
        assert_eq!(result, a.zero, "d/dx(f(3)) should be 0");
    }

    #[test]
    fn diff_apply_identity_is_formal_derivative() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let f_sid = a.symbols.intern("f");
        let apply = a.intern(ExprNode::Apply(f_sid, smallvec::smallvec![x]));
        let result = diff(&mut a, apply, x);
        let s = display(&a, result);
        // d/dx(f(x)) = Derivative(f(x), x) · 1 = Derivative(f(x), x)
        assert!(
            s.contains("Derivative") && s.contains("f(x)"),
            "d/dx(f(x)) should be Derivative(f(x), x), got: {s}"
        );
    }

    #[test]
    fn diff_apply_chain_rule_x_squared() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x_sq = a.pow(x, two);
        let f_sid = a.symbols.intern("f");
        let apply = a.intern(ExprNode::Apply(f_sid, smallvec::smallvec![x_sq]));
        let result = diff(&mut a, apply, x);
        let s = display(&a, result);
        // Should contain 2, x, and Derivative
        assert!(
            s.contains('2') && s.contains('x') && s.contains("Derivative"),
            "d/dx(f(x²)) should contain 2, x, Derivative, got: {s}"
        );
    }

    #[test]
    fn diff_apply_chain_sin_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let f_sid = a.symbols.intern("f");
        let apply = a.intern(ExprNode::Apply(f_sid, smallvec::smallvec![sin_x]));
        let result = diff(&mut a, apply, x);
        let s = display(&a, result);
        assert!(
            s.contains("cos"),
            "d/dx(f(sin(x))) should contain cos(x), got: {s}"
        );
    }

    #[test]
    fn diff_apply_other_symbol_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let f_sid = a.symbols.intern("f");
        let apply = a.intern(ExprNode::Apply(f_sid, smallvec::smallvec![y]));
        let result = diff(&mut a, apply, x);
        assert_eq!(result, a.zero, "d/dx(f(y)) should be 0");
    }

    #[test]
    fn diff_known_apply_fibonacci_constant() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let ten = a.int(10);
        let fib = a.fibonacci(ten);
        let result = diff(&mut a, fib, x);
        assert_eq!(result, a.zero, "d/dx(fibonacci(10)) should be 0");
    }

    #[test]
    fn diff_known_apply_fibonacci_variable() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let fib = a.fibonacci(x);
        let result = diff(&mut a, fib, x);
        let s = display(&a, result);
        assert!(
            s.contains("Derivative") && s.contains("fibonacci"),
            "d/dx(fibonacci(x)) should be formal Derivative, got: {s}"
        );
    }

    #[test]
    fn diff_apply_multiarg_chain_rule() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x_sq = a.pow(x, two);
        let f_sid = a.symbols.intern("f");
        // f(x, x²)
        let apply = a.intern(ExprNode::Apply(f_sid, smallvec::smallvec![x, x_sq]));
        let result = diff(&mut a, apply, x);
        let s = display(&a, result);
        assert!(
            s.contains("Derivative"),
            "d/dx(f(x, x²)) should contain Derivative terms, got: {s}"
        );
    }

    #[test]
    fn diff_apply_all_constant_args_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let five = a.int(5);
        let seven = a.int(7);
        let g_sid = a.symbols.intern("g");
        let apply = a.intern(ExprNode::Apply(g_sid, smallvec::smallvec![five, seven]));
        let result = diff(&mut a, apply, x);
        assert_eq!(result, a.zero, "d/dx(g(5,7)) should be 0");
    }

    #[test]
    fn diff_apply_no_args_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let h_sid = a.symbols.intern("h");
        let apply = a.intern(ExprNode::Apply(h_sid, smallvec::smallvec![]));
        let result = diff(&mut a, apply, x);
        assert_eq!(result, a.zero, "d/dx(h()) should be 0");
    }

    // ── Dependency-aware differentiation (Wave D) ───────────────────

    #[test]
    fn diff_with_deps_y_depends_on_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let mut deps = FxHashSet::default();
        deps.insert(y);
        let result = diff_with_deps(&mut a, y, x, &deps);
        let s = display(&a, result);
        assert!(
            s.contains("Derivative") && s.contains('y') && s.contains('x'),
            "d/dx(y) with deps={{y}} should be Derivative(y, x), got: {s}"
        );
    }

    #[test]
    fn diff_with_deps_y_squared() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let two = a.int(2);
        let y_sq = a.pow(y, two);
        let mut deps = FxHashSet::default();
        deps.insert(y);
        let result = diff_with_deps(&mut a, y_sq, x, &deps);
        let s = display(&a, result);
        assert!(
            s.contains('2') && s.contains('y') && s.contains("Derivative"),
            "d/dx(y²) with deps={{y}} should be 2*y*Derivative(y,x), got: {s}"
        );
    }

    #[test]
    fn diff_with_deps_implicit() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let two = a.int(2);
        let x_sq = a.pow(x, two);
        let y_sq = a.pow(y, two);
        let expr = a.add(&[x_sq, y_sq]);
        let mut deps = FxHashSet::default();
        deps.insert(y);
        let result = diff_with_deps(&mut a, expr, x, &deps);
        let s = display(&a, result);
        assert!(
            s.contains('2') && s.contains('x') && s.contains("Derivative"),
            "d/dx(x²+y²) with deps={{y}} should have 2*x and Derivative, got: {s}"
        );
    }

    #[test]
    fn diff_with_deps_sin_y() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let sin_y = a.sin(y);
        let mut deps = FxHashSet::default();
        deps.insert(y);
        let result = diff_with_deps(&mut a, sin_y, x, &deps);
        let s = display(&a, result);
        assert!(
            s.contains("cos") && s.contains("Derivative"),
            "d/dx(sin(y)) with deps={{y}} should contain cos and Derivative, got: {s}"
        );
    }

    #[test]
    fn diff_with_deps_product_xy() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let xy = a.mul(&[x, y]);
        let mut deps = FxHashSet::default();
        deps.insert(y);
        let result = diff_with_deps(&mut a, xy, x, &deps);
        let s = display(&a, result);
        assert!(
            s.contains('y') && s.contains("Derivative"),
            "d/dx(x*y) with deps={{y}} should contain y and Derivative, got: {s}"
        );
    }

    #[test]
    fn diff_with_deps_empty_is_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let deps = FxHashSet::default();
        let result = diff_with_deps(&mut a, y, x, &deps);
        assert_eq!(result, a.zero, "d/dx(y) with empty deps should be 0");
    }

    #[test]
    fn diff_with_deps_matches_plain_diff() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x_sq = a.pow(x, two);
        let sin_x2 = a.sin(x_sq);
        let deps = FxHashSet::default();
        let r1 = diff_with_deps(&mut a, sin_x2, x, &deps);
        let r2 = diff(&mut a, sin_x2, x);
        assert_eq!(r1, r2, "diff_with_deps with empty deps should match diff");
    }

    #[test]
    fn diff_with_deps_var_not_symbol_is_the_formal_derivative() {
        let mut a = Arena::new();
        let three = a.int(3);
        let y = sym(&mut a, "y");
        let deps = FxHashSet::default();
        // var is a number, not a symbol: no derivative exists, and `0` would
        // be a value (0.60.0 returned it).  The refusal is the formal node.
        let result = diff_with_deps(&mut a, y, three, &deps);
        assert_eq!(result, a.formal_diff(y, three));
        assert_ne!(result, a.zero);
    }

    // ── 0.2 nodes ────────────────────────────────────────────────────────────

    fn real_sym(a: &mut Arena, name: &str) -> ExprId {
        use crate::base::assumptions::{Assumptions, Props};
        let id = a.symbol(name);
        if let ExprNode::Symbol(sid) = a.node(id).clone() {
            let mut asm = Assumptions::default();
            asm.assert_true(Props::REAL);
            a.set_symbol_assumptions(sid, asm);
        }
        id
    }

    #[test]
    fn diff_named_constants_are_zero() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        for c in [a.euler_gamma, a.catalan, a.golden_ratio] {
            assert_eq!(diff(&mut a, c, x), a.zero);
        }
    }

    /// Differentiate and render.
    fn dd(a: &mut Arena, f: ExprId, x: ExprId) -> String {
        let d = diff(a, f, x);
        display(a, d)
    }

    #[test]
    fn diff_special_functions() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let si = a.si(x);
        assert_eq!(dd(&mut a, si, x), "sin(x)/x");
        let ci = a.ci(x);
        assert_eq!(dd(&mut a, ci, x), "cos(x)/x");
        let ei = a.ei(x);
        assert_eq!(dd(&mut a, ei, x), "exp(x)/x");
        let li = a.li(x);
        assert_eq!(dd(&mut a, li, x), "1/ln(x)");
        let dg = a.digamma(x);
        assert_eq!(dd(&mut a, dg, x), "polygamma(1, x)");
        let two = a.int(2);
        let pg = a.polygamma(two, x);
        assert_eq!(dd(&mut a, pg, x), "polygamma(3, x)");
        let z = a.zeta(x);
        let dz = diff(&mut a, z, x);
        assert!(matches!(a.node(dz), ExprNode::Derivative(_, _)));
        let y = sym(&mut a, "y");
        let kd = a.kronecker_delta(x, y);
        assert_eq!(diff(&mut a, kd, x), a.zero);
        // chain rule through Si(x²)
        let x2 = a.pow(x, two);
        let si_x2 = a.si(x2);
        assert_eq!(dd(&mut a, si_x2, x), "2*sin(x^2)/x");
    }

    #[test]
    fn diff_complex_nodes_require_real_variable() {
        let mut a = Arena::new();
        let t = real_sym(&mut a, "t");
        let z = sym(&mut a, "z");
        let two = a.int(2);
        let t2 = a.pow(t, two);
        let f = a.mul(&[z, t2]);
        let re_f = a.re(f);
        assert_eq!(dd(&mut a, re_f, t), "2*t*re(z)");
        let im_f = a.im(f);
        assert_eq!(dd(&mut a, im_f, t), "2*t*im(z)");
        let cf = a.conjugate(f);
        assert_eq!(dd(&mut a, cf, t), "2*t*conjugate(z)");
        // arg(z·e^t)' = im(1) = 0
        let et = a.exp(t);
        let g = a.mul(&[z, et]);
        let ag = a.arg(g);
        assert_eq!(diff(&mut a, ag, t), a.zero);
        // Non-real variable → formal derivative.
        let x = sym(&mut a, "x");
        let re_x = a.re(x);
        let d = diff(&mut a, re_x, x);
        assert!(matches!(a.node(d), ExprNode::Derivative(_, _)));
    }

    #[test]
    fn diff_bessel_and_orthogonal_apply() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let nu = sym(&mut a, "nu");
        let j = a.besselj(nu, x);
        let dj = diff(&mut a, j, x);
        let half = a.rational(1, 2);
        let nm1 = a.sub(nu, a.one);
        let np1 = a.add(&[nu, a.one]);
        let jm = a.besselj(nm1, x);
        let jp = a.besselj(np1, x);
        let diffj = a.sub(jm, jp);
        let expected = a.mul(&[half, diffj]);
        assert_eq!(dj, expected);
        let k = a.besselk(nu, x);
        let dk = diff(&mut a, k, x);
        let km = a.besselk(nm1, x);
        let kp = a.besselk(np1, x);
        let sumk = a.add(&[km, kp]);
        let neg_half = a.rational(-1, 2);
        let expected = a.mul(&[neg_half, sumk]);
        assert_eq!(dk, expected);
        let n = sym(&mut a, "n");
        let t = a.chebyshev_t(n, x);
        assert_eq!(dd(&mut a, t, x), "n*chebyshev_u(n - 1, x)");
        let h = a.hermite(n, x);
        assert_eq!(dd(&mut a, h, x), "2*n*hermite(n - 1, x)");
        // Order depending on the variable falls back to a formal derivative.
        let jx = a.besselj(x, x);
        let d = diff(&mut a, jx, x);
        assert!(crate::base::walk::has_unevaluated(&a, d));
    }
}
