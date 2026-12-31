//! Powers of powers: a locally constant factor (part of [`integrate`](super)).

use super::*;

// ═══════════════════════════════════════════════════════════════════════════
// (κ·gᵖ)^r = C·g^{p·r} with a factor C that is constant between the zeros of g
// ═══════════════════════════════════════════════════════════════════════════

/// Distinct radicals [`try_nested_powers`] takes out of one integrand.
const MAX_NESTED_RADICALS: usize = 4;

/// Terms of the integrand multiplied out ([`by_constants`]).
const MAX_NESTED_TERMS: usize = 32;

thread_local! {
    /// Has [`try_nested_powers`] given an answer during the current top-level
    /// `integrate`?  A substitution may carry such an answer to the outer
    /// call, where it looks like one of another stage.
    pub(super) static NESTED_POWERS_USED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `(gⱼ, eⱼ)` of a product `∏ gⱼ^{eⱼ}`.
type Atoms = Vec<(ExprId, Q)>;

/// A radical `node = C·∏ gⱼ^{eⱼ}` of the integrand.
struct NestedRadical {
    node: ExprId,
    atoms: Atoms,
    /// The symbol that stands for `C`.
    c: ExprId,
}

/// `∫ f(x, (κ·gᵖ)^r, …) dx` for radicals of powers and of products
/// (`√(x³)`, `(c·x³)^{1/3}`, `√(x²·(1 + x))`, `|x|^{2/3}`).
///
/// `(κ·gᵖ)^r` is not `κ^r·g^{p·r}` for principal powers (`√(x³) = −x^{3/2}` for
/// `x < 0`), but the quotient `C = (κ·gᵖ)^r·g^{−p·r}` has derivative 0, and for
/// a real `g` it is constant between the zeros of `g`.  So with `C` as a
/// constant, `∫ C·g^{p·r}·h dx = C·G`, and `C·G = (κ·gᵖ)^r·(g^{−p·r}·G)`, where
/// the powers of `g` cancel: `∫ √(x³) dx = ⅖·x·√(x³)`, for both signs of `x`.
/// Where `C` changes at a zero of `g`, `C·G` is continuous for the `G` that is
/// 0 there (or with a step function added, [`steps_between`]).  Up to 0.63
/// such powers were merged by the substitutions (`⅖·x^{5/2}`, whose
/// derivative at `x = −2` is `−√8·i` for `+√8·i`).
///
/// An integrand that is not a sum of products of the `C` (`1/(1 + √(x³))`) is
/// integrated on each side of the zero with the value `C` has there
/// ([`on_both_sides`]).
pub(super) fn try_nested_powers(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    let found = nested_radicals(arena, expr, var, var_sym);
    // (`√(x·∞)` is no function of `x`.)
    if found.is_empty() || found.len() > MAX_NESTED_RADICALS || contains_non_finite(arena, expr) {
        return None;
    }
    let mut radicals: Vec<NestedRadical> = Vec::with_capacity(found.len());
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::with_capacity(found.len());
    for (i, (node, atoms)) in found.into_iter().enumerate() {
        let c = crate::transforms::subs::fresh_symbol(arena, &format!("__np{i}"), &[expr, var]);
        let mut parts: SmallVec<[ExprId; 4]> = SmallVec::from_slice(&[c]);
        for (g, e) in &atoms {
            let e = arena.num_ratio(e.clone());
            parts.push(arena.pow(*g, e));
        }
        pairs.push((node, arena.mul(&parts)));
        radicals.push(NestedRadical { node, atoms, c });
    }
    let flat = arena.subs_map_structural(expr, &pairs);
    let flat = crate::transforms::eval::eval(arena, flat);
    tracing::debug!(flat = %arena.display(flat), "integrate: powers of powers with a constant factor");
    let result = match by_constants(arena, flat, &radicals) {
        Some(parts) => in_the_linear_atom(arena, flat, &radicals, var, var_sym)
            .or_else(|| constants_put_back(arena, &parts, &radicals, var, var_sym, true))?,
        None => on_both_sides(arena, flat, &radicals, var, var_sym)?,
    };
    // The steps are those of the form that `integrate` returns: `ln|c·x|` has
    // none at `x = −1/c`, the `ln(c·x)` of an undeclared `c` can bring one.
    let result = analytic_log_of_complex_arguments(arena, result, var_sym);
    if candidate_rejected(arena, expr, result, var, var_sym)
        || flaw(arena, expr, result, var, var_sym, true).is_some()
        || steps_anywhere(arena, expr, result, var, var_sym)
    {
        tracing::debug!("integrate: rejecting unverified nested-power closed form");
        return None;
    }
    NESTED_POWERS_USED.with(|u| u.set(true));
    Some(result)
}

/// The outermost radicals of `expr` that are a product of powers only up to
/// a locally constant factor, with their atoms ([`atoms_of`]).
fn nested_radicals(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Vec<(ExprId, Atoms)> {
    let has_parameters = crate::base::walk::free_symbols(arena, expr)
        .iter()
        .any(|&s| s != var);
    let mut found: Vec<(ExprId, Atoms)> = Vec::new();
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) || !contains_var(arena, id, var_sym) {
            continue;
        }
        let radical = match arena.node(id) {
            ExprNode::Pow(_, e) => arena.as_num(*e).is_some_and(|r| !r.is_integer()),
            ExprNode::Abs(_) | ExprNode::Sign(_) => true,
            _ => false,
        };
        if radical && let Some(atoms) = atoms_of(arena, id, var, var_sym, has_parameters) {
            found.push((id, atoms));
            continue;
        }
        arena.node(id).for_each_child(|c| stack.push(c));
    }
    found
}

/// Does `expr` have a radical that is a product of powers only up to a
/// locally constant factor?
pub(super) fn has_nested_radicals(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> bool {
    !nested_radicals(arena, expr, var, var_sym).is_empty()
}

/// The numeric real zeros of the atoms of the nested radicals of `f`: where
/// an antiderivative built from their locally constant factors may step.
/// Not the singular points of its logarithms (`li(x)` for `∫ dx/ln x` steps
/// by `iπ` at 0).
pub(super) fn zeros_of_nested_radicals(
    arena: &mut Arena,
    f: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Vec<ExprId> {
    let mut out = Vec::new();
    for (_, atoms) in nested_radicals(arena, f, var, var_sym) {
        for (g, _) in atoms {
            for r in real_roots(arena, g, var).unwrap_or_default() {
                if !out.contains(&r) {
                    out.push(r);
                }
            }
        }
    }
    if out.is_empty() {
        return out;
    }
    let logs: Vec<ExprId> = crate::base::walk::post_order_ids(arena, f)
        .into_iter()
        .filter_map(|id| match *arena.node(id) {
            ExprNode::Ln(a) if contains_var(arena, a, var_sym) => Some(a),
            _ => None,
        })
        .collect();
    out.retain(|&r| {
        logs.iter().all(|&a| {
            let at = crate::transforms::subs::subs(arena, a, var, r);
            let at = crate::transforms::eval::eval(arena, at);
            !arena.is_zero_structural(at) && !contains_non_finite(arena, at)
        })
    });
    out
}

/// `(gⱼ, eⱼ)` with `id = C·∏ gⱼ^{eⱼ}`, `C` constant between the zeros of the
/// `gⱼ`.  `None` when `id` is such a power itself, or a `gⱼ` is neither
/// analytic nor real for every real value of the variable.
fn atoms_of(
    arena: &mut Arena,
    id: ExprId,
    var: ExprId,
    var_sym: SymbolId,
    has_parameters: bool,
) -> Option<Atoms> {
    let mut atoms: Atoms = Vec::new();
    let mut stack: Vec<(ExprId, Q)> = vec![(id, Q::one())];
    while let Some((e, k)) = stack.pop() {
        if !contains_var(arena, e, var_sym) {
            continue;
        }
        match arena.node(e).clone() {
            ExprNode::Neg(a) => {
                stack.push((a, k));
                continue;
            }
            ExprNode::Mul(children) => {
                stack.extend(children.iter().map(|&c| (c, k.clone())));
                continue;
            }
            ExprNode::Pow(b, n) if arena.as_num(n).is_some() => {
                let n = arena.as_num(n)?.clone();
                stack.push((b, k * n));
                continue;
            }
            ExprNode::Abs(g) if real_on_reals(arena, g, var_sym) => {
                stack.push((g, k));
                continue;
            }
            // Constant between the zeros of `g`: the exponent 0.
            ExprNode::Sign(g) if real_on_reals(arena, g, var_sym) => {
                stack.push((g, Q::zero()));
                continue;
            }
            ExprNode::Add(_) => {
                let (common, rest) = arena.factor_terms_pair_expr(e);
                if contains_var(arena, common, var_sym) {
                    stack.push((common, k.clone()));
                    stack.push((rest, k));
                    continue;
                }
            }
            _ => {}
        }
        // `(gᵖ)^r·g^{−p·r}` is locally constant for every analytic `g`
        // (`√(ln²x)/ln x`).  With parameters only for a `g` that is real or
        // linear: the others (`√(cot(c + d·x)³)·(a + b·tan(c + d·x))^{1/2}`) cost
        // the Rubi suite's tangent chapters 300 s and gave no answer.
        let accepted = real_on_reals(arena, e, var_sym)
            || symbolic_linear_coeff_of(arena, e, var, var_sym).is_some()
            || (!has_parameters && !non_analytic_in(arena, e, var_sym));
        if !accepted {
            return None;
        }
        match atoms.iter_mut().find(|(g, _)| *g == e) {
            Some((_, n)) => *n += k,
            None => atoms.push((e, k)),
        }
    }
    let plain = matches!((arena.node(id), &atoms[..]), (ExprNode::Pow(b, _), [(g, _)]) if b == g);
    (!plain && !atoms.is_empty()).then_some(atoms)
}

/// The terms of the integrand with one monomial in the constants: their
/// exponents, and the terms without them.
type ByConstants = Vec<(Vec<i64>, Vec<ExprId>)>;

/// `flat` as `Σ C^m·f_m` with `f_m` free of the constants, multiplied out only
/// if it has to be; `None` when it is not of that form.
fn by_constants(
    arena: &mut Arena,
    flat: ExprId,
    radicals: &[NestedRadical],
) -> Option<ByConstants> {
    if let Some(parts) = terms_by_constants(arena, flat, radicals) {
        return Some(parts);
    }
    let expanded = crate::transforms::expand::expand(arena, flat);
    let expanded = crate::transforms::eval::eval(arena, expanded);
    terms_by_constants(arena, expanded, radicals)
}

fn terms_by_constants(
    arena: &mut Arena,
    e: ExprId,
    radicals: &[NestedRadical],
) -> Option<ByConstants> {
    let terms: Vec<ExprId> = match arena.node(e) {
        ExprNode::Add(children) => children.to_vec(),
        _ => vec![e],
    };
    if terms.len() > MAX_NESTED_TERMS {
        return None;
    }
    let mut out: ByConstants = Vec::new();
    for t in terms {
        let factors: Vec<ExprId> = match arena.node(t) {
            ExprNode::Mul(children) => children.to_vec(),
            _ => vec![t],
        };
        let mut m = vec![0i64; radicals.len()];
        let mut rest: SmallVec<[ExprId; 6]> = SmallVec::new();
        for f in factors {
            let (b, k) = match *arena.node(f) {
                ExprNode::Pow(b, k) => {
                    let k = arena.as_num(k).filter(|k| k.is_integer());
                    (b, k.and_then(|k| i64::try_from(k.to_integer()).ok()))
                }
                _ => (f, Some(1)),
            };
            if let Some(i) = radicals.iter().position(|r| r.c == b)
                && let Some(k) = k
            {
                m[i] += k;
            } else if radicals
                .iter()
                .any(|r| crate::base::walk::contains(arena, f, r.c))
            {
                return None;
            } else {
                rest.push(f);
            }
        }
        let rest = arena.mul(&rest);
        match out.iter_mut().find(|(n, _)| *n == m) {
            Some((_, ts)) => ts.push(rest),
            None => out.push((m, vec![rest])),
        }
    }
    Some(out)
}

/// [`constants_put_back`] in `u = g` when every radical is one of powers of
/// the same linear `g = a·x + b`: `∫ x·√((x − 1)³) dx` is a sum of powers of
/// `x − 1` then, and the zero of `u` needs no sign of a parameter.
fn in_the_linear_atom(
    arena: &mut Arena,
    flat: ExprId,
    radicals: &[NestedRadical],
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    let [(g, _)] = radicals.first()?.atoms[..] else {
        return None;
    };
    if g == var
        || radicals
            .iter()
            .any(|r| r.atoms.len() != 1 || r.atoms[0].0 != g)
    {
        return None;
    }
    let (a, b) = symbolic_linear_coeff_of(arena, g, var, var_sym)?;
    let u = crate::transforms::subs::fresh_symbol(arena, "__npu", &[flat, var]);
    let ExprNode::Symbol(u_sym) = *arena.node(u) else {
        return None;
    };
    let mut in_u: Vec<NestedRadical> = Vec::with_capacity(radicals.len());
    for r in radicals {
        let node = arena.subs_structural(r.node, g, u);
        if contains_var(arena, node, var_sym) {
            return None;
        }
        in_u.push(NestedRadical {
            node,
            atoms: vec![(u, r.atoms[0].1.clone())],
            c: r.c,
        });
    }
    let f = arena.subs_structural(flat, g, u);
    let x = arena.sub(u, b);
    let x = arena.div(x, a);
    let f = arena.subs_structural(f, var, x);
    let f = arena.div(f, a);
    let f = crate::transforms::eval::eval(arena, f);
    let parts = by_constants(arena, f, &in_u)?;
    let real = real_on_reals(arena, g, var_sym);
    let result = constants_put_back(arena, &parts, &in_u, u, u_sym, real)?;
    let result = steps_in_the_variable(arena, result, u, a, b, var)?;
    let result = arena.subs_structural(result, u, g);
    Some(crate::transforms::eval::eval(arena, result))
}

/// `e` with a step at `u = a·x + b = 0` ([`steps_between`]) written as one at
/// `x = −b/a`, in the form `x < r` that the definite integral splits at.
fn steps_in_the_variable(
    arena: &mut Arena,
    e: ExprId,
    u: ExprId,
    a: ExprId,
    b: ExprId,
    var: ExprId,
) -> Option<ExprId> {
    let zero = arena.zero;
    let before = arena.gt(zero, u);
    let mut out = e;
    for id in crate::base::walk::post_order_ids(arena, e) {
        let ExprNode::Piecewise(pairs) = arena.node(id).clone() else {
            continue;
        };
        let [(left, cond), (right, _)] = pairs[..] else {
            continue;
        };
        if cond != before {
            continue;
        }
        let (left, right) = match crate::poly::algebraic::sign_checked(arena, a)? {
            0 => return None,
            s if s > 0 => (left, right),
            _ => (right, left),
        };
        let r = arena.div(b, a);
        let r = arena.neg(r);
        let r = crate::transforms::eval::eval(arena, r);
        let (before, otherwise) = (arena.gt(r, var), arena.bool_true);
        let step = arena.piecewise(&[(left, before), (right, otherwise)]);
        out = arena.subs_structural(out, id, step);
    }
    Some(out)
}

/// `Σ C^m·G_m` with `G_m = ∫ f_m`, every `C` written as the radical it came
/// from and the powers of its `g` joined with those of `G_m`.
///
/// `real`: does `var` stand for a real number?  Not when it is the `u = c·x + 1`
/// of an undeclared `c`: `ln|u − 1|` is returned as `ln(c·x)` then, and the
/// value to subtract at `u = 0` is that of `ln(u − 1)`, `iπ` and not 0.
fn constants_put_back(
    arena: &mut Arena,
    parts: &ByConstants,
    radicals: &[NestedRadical],
    var: ExprId,
    var_sym: SymbolId,
    real: bool,
) -> Option<ExprId> {
    let mut sum: Vec<ExprId> = Vec::with_capacity(parts.len());
    for (m, terms) in parts {
        let f = arena.add(terms);
        let mut g = if contains_var(arena, f, var_sym) {
            integrate_nested_generic(arena, f, var)?
        } else {
            arena.mul(&[f, var])
        };
        if !real {
            g = crate::transforms::trig_integ::plain_logs(arena, g, var_sym, true);
        }
        if m.iter().all(|&k| k == 0) {
            sum.push(g);
            continue;
        }
        let mut front: SmallVec<[ExprId; 4]> = SmallVec::new();
        let mut powers: Vec<(ExprId, Q)> = Vec::new();
        for (r, &k) in radicals.iter().zip(m) {
            if k == 0 {
                continue;
            }
            let k_id = arena.int(k);
            front.push(arena.pow(r.node, k_id));
            for (a, e) in &r.atoms {
                let e = -(e * Q::from_integer(k.into()));
                match powers.iter_mut().find(|(b, _)| b == a) {
                    Some((_, n)) => *n += e,
                    None => powers.push((*a, e)),
                }
            }
        }
        let mut cancel: SmallVec<[ExprId; 4]> = SmallVec::new();
        for (a, e) in &powers {
            let e = arena.num_ratio(e.clone());
            cancel.push(arena.pow(*a, e));
        }
        let c: SmallVec<[ExprId; 8]> = front.iter().chain(&cancel).copied().collect();
        let c = arena.mul(&c);
        // Continuous where `C` changes: `C·(G − G(r))`, or a step function
        // when `G` has several values at such points, or one that is not
        // real (`∫ √(x⁴ − x²) dx` is real for `x > 1`).
        let zeros = values_where_constant_changes(arena, c, &powers, terms, g, var, var_sym)?;
        if let Some(&(_, first)) = zeros.first() {
            let one_value = zeros.iter().all(|&(_, v)| v == first);
            // (A step function in `u = c·x + 1` needs the sign of `c`.  An `i` in
            // `G` itself: the way in `x` has the shorter `atan x`.)
            let i = arena.i_unit();
            let plain = !crate::base::walk::contains(arena, first, i)
                || (!real && !crate::base::walk::contains(arena, g, i));
            if one_value && arena.is_zero_structural(first) {
                // `C·G` is continuous.
            } else if one_value && plain {
                g = arena.sub(g, first);
            } else if let Some(steps) = steps_between(arena, c, &zeros, var) {
                sum.push(steps);
            } else if one_value && SUBST_DEPTH.with(std::cell::Cell::get) == 0 {
                g = arena.sub(g, first);
            } else {
                return None;
            }
        }
        front.push(joined_with_powers(arena, g, &cancel));
        sum.push(arena.mul(&front));
    }
    let out = arena.add(&sum);
    Some(crate::transforms::eval::eval(arena, out))
}

/// `g·∏ cancel` with the product carried into the terms of `g`, where the
/// powers join; `g` as it is or multiplied out, whichever gets shorter.
fn joined_with_powers(arena: &mut Arena, g: ExprId, cancel: &[ExprId]) -> ExprId {
    let expanded = crate::transforms::expand::expand(arena, g);
    let mut best: Option<(usize, ExprId)> = None;
    for form in [g, expanded] {
        let terms: Vec<ExprId> = match arena.node(form) {
            ExprNode::Add(children) => children.to_vec(),
            _ => vec![form],
        };
        let mut joined = Vec::with_capacity(terms.len());
        for t in terms {
            let mut factors: SmallVec<[ExprId; 6]> = SmallVec::from_slice(cancel);
            factors.push(t);
            joined.push(arena.mul(&factors));
        }
        let e = arena.add(&joined);
        let e = crate::transforms::eval::eval(arena, e);
        let size = written_size(arena, e, 1 << 16);
        if best.is_none_or(|(s, _)| size < s) {
            best = Some((size, e));
        }
    }
    best.map_or(g, |(_, e)| e)
}

/// `(r, G(r))` for the zeros `r` of the atoms where the constant `c` changes
/// and `G` is bounded (elsewhere the integrand is not integrable); `None` when
/// a zero or a `G(r)` is not found.
fn values_where_constant_changes(
    arena: &mut Arena,
    c: ExprId,
    atoms: &[(ExprId, Q)],
    terms: &[ExprId],
    g: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<Vec<(ExprId, ExprId)>> {
    let mut out: Vec<(ExprId, ExprId)> = Vec::new();
    for &(a, _) in atoms {
        if terms
            .iter()
            .any(|&t| exponent_of(arena, t, a) <= Q::from_integer((-1).into()))
        {
            continue;
        }
        // `x² + a²` for a positive `a`, at every real `x`.
        let real = crate::base::assumptions::Assumptions::default()
            .with(crate::base::assumptions::Assumption::Real);
        let t = arena.fresh_internal_symbol("__npr", real, &[a]);
        let at_t = arena.subs_structural(a, var, t);
        if constant_nonzero(arena, at_t) {
            continue;
        }
        let roots = match symbolic_linear_coeff_of(arena, a, var, var_sym) {
            Some((k, b)) => {
                let r = arena.div(b, k);
                let r = arena.neg(r);
                vec![crate::transforms::eval::eval(arena, r)]
            }
            None => real_roots(arena, a, var)?,
        };
        for r in roots {
            if constant_on_both_sides(arena, c, var, r) {
                continue;
            }
            let at = match value_at(arena, g, var, r) {
                Some(Some(at)) => at,
                Some(None) => continue,
                // `x^{4/3}·(x²)^{−2/3}·γ(⅔, x²)`, 0 at 0, has no limit here.
                // Without parameters the check of the steps
                // ([`zeros_of_nested_radicals`]) decides about it.
                None if crate::base::walk::free_symbols(arena, g)
                    .iter()
                    .all(|&s| s == var) =>
                {
                    arena.zero
                }
                None => return None,
            };
            if !out.iter().any(|&(known, _)| known == r) {
                out.push((r, at));
            }
        }
    }
    Some(out)
}

/// The step function that makes `c·G` continuous at the zeros `(r, G(r))`
/// where `c` changes: 0 right of the last one, and `(c(r⁺) − c(r⁻))·G(r)` more
/// before each.  For numeric zeros of an integrand without parameters, and
/// not inside a substitution (a `Piecewise` is for real values).
fn steps_between(
    arena: &mut Arena,
    c: ExprId,
    zeros: &[(ExprId, ExprId)],
    var: ExprId,
) -> Option<ExprId> {
    if SUBST_DEPTH.with(std::cell::Cell::get) != 0
        || zeros.len() > MAX_NESTED_RADICALS
        || crate::base::walk::free_symbols(arena, c)
            .iter()
            .any(|&s| s != var)
    {
        return None;
    }
    let mut sorted: Vec<(ExprId, ExprId)> = Vec::with_capacity(zeros.len());
    for &(r, v) in zeros {
        let mut at = sorted.len();
        for (k, &(w, _)) in sorted.iter().enumerate() {
            if cmp_roots(arena, r, w)? == std::cmp::Ordering::Less {
                at = k;
                break;
            }
        }
        sorted.insert(at, (r, v));
    }
    // `c` between the zeros, exactly; at a zero where `c` does not change it
    // has no value, and another point is taken.
    let mut between: Vec<ExprId> = Vec::with_capacity(sorted.len() + 1);
    for j in 0..=sorted.len() {
        let mut found = None;
        for (p, q) in [(1, 2), (1, 3), (2, 5), (1, 7)] {
            let t = arena.rational(p, q);
            let x = if j == 0 {
                arena.sub(sorted[0].0, t)
            } else if j == sorted.len() {
                arena.add(&[sorted[j - 1].0, t])
            } else {
                let width = arena.sub(sorted[j].0, sorted[j - 1].0);
                let part = arena.mul(&[t, width]);
                arena.add(&[sorted[j - 1].0, part])
            };
            let v = crate::transforms::subs::subs(arena, c, var, x);
            let v = crate::transforms::eval::eval(arena, v);
            if !contains_non_finite(arena, v) {
                found = Some(v);
                break;
            }
        }
        between.push(found?);
    }
    let mut level = arena.zero;
    let mut levels = vec![level];
    for (j, &(_, v)) in sorted.iter().enumerate().rev() {
        let change = arena.sub(between[j + 1], between[j]);
        let step = arena.mul(&[change, v]);
        level = arena.add(&[level, step]);
        level = crate::transforms::expand::expand(arena, level);
        level = crate::transforms::eval::eval(arena, level);
        if contains_non_finite(arena, level) {
            return None;
        }
        levels.push(level);
    }
    levels.reverse();
    if levels.iter().all(|&l| l == level) {
        return Some(level);
    }
    let mut pieces: Vec<(ExprId, ExprId)> = Vec::with_capacity(levels.len());
    for (j, &l) in levels.iter().enumerate() {
        if levels.get(j + 1) == Some(&l) {
            continue;
        }
        let cond = match sorted.get(j) {
            Some(&(r, _)) => arena.gt(r, var),
            None => arena.bool_true,
        };
        pieces.push((l, cond));
    }
    Some(arena.piecewise(&pieces))
}

/// The exponent of `a` as a factor of the product `t`.
fn exponent_of(arena: &Arena, t: ExprId, a: ExprId) -> Q {
    let exponent = |f: ExprId| match *arena.node(f) {
        _ if f == a => Q::one(),
        ExprNode::Pow(b, e) if b == a => arena.as_num(e).cloned().unwrap_or_else(Q::zero),
        _ => Q::zero(),
    };
    match arena.node(t) {
        ExprNode::Mul(children) => children.iter().fold(Q::zero(), |sum, &f| sum + exponent(f)),
        _ => exponent(t),
    }
}

/// Is `c` (locally constant) the same number on both sides of `r`?  `false`
/// when the two are certainly different, or depend on a parameter.
fn constant_on_both_sides(arena: &mut Arena, c: ExprId, var: ExprId, r: ExprId) -> bool {
    // Any distance smaller than that to the next zero will do.
    let step = arena.rational(1, 1 << 20);
    let (left, right) = (arena.sub(r, step), arena.add(&[r, step]));
    let [a, b] = [left, right].map(|x| {
        let v = crate::transforms::subs::subs(arena, c, var, x);
        crate::transforms::eval::eval(arena, v)
    });
    let change = arena.sub(a, b);
    let change = crate::transforms::eval::eval(arena, change);
    crate::base::walk::free_symbols(arena, change).is_empty()
        && !contains_non_finite(arena, change)
        && !constant_nonzero(arena, change)
}

/// `G(r)`, by substitution or as a limit; `Some(None)` when `G`
/// is unbounded there, `None` when it is not found.
fn value_at(arena: &mut Arena, g: ExprId, var: ExprId, r: ExprId) -> Option<Option<ExprId>> {
    let at = crate::transforms::subs::subs(arena, g, var, r);
    let at = crate::transforms::eval::eval(arena, at);
    if !contains_non_finite(arena, at) && !crate::base::walk::has_unevaluated(arena, at) {
        return Some(Some(at));
    }
    let at = arena.limit_expr(g, var, r).ok()?;
    if crate::base::walk::has_unevaluated(arena, at) || matches!(arena.node(at), ExprNode::NaN) {
        return None;
    }
    Some((!contains_non_finite(arena, at)).then_some(at))
}

/// The integral of `flat`, in which the constants stand anywhere, for
/// radicals of one linear `g` with real coefficients: on each side of its
/// zero every `C` has one value (`node = |g|^e·node(±1)` for a node made of
/// powers of `g`), and the two antiderivatives are joined at the zero.
fn on_both_sides(
    arena: &mut Arena,
    flat: ExprId,
    radicals: &[NestedRadical],
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    // A `Piecewise` in the variable is for real values of it: not inside a
    // substitution (see `try_substitution_strategies`).
    if SUBST_DEPTH.with(std::cell::Cell::get) != 0 {
        return None;
    }
    let [(g, _)] = radicals.first()?.atoms[..] else {
        return None;
    };
    if radicals
        .iter()
        .any(|r| r.atoms.len() != 1 || r.atoms[0].0 != g)
        || !real_on_reals(arena, g, var_sym)
    {
        return None;
    }
    let (slope, b) = symbolic_linear_coeff_of(arena, g, var, var_sym)?;
    let rising = match crate::poly::algebraic::sign_checked(arena, slope)? {
        0 => return None,
        s => s > 0,
    };
    let root = arena.div(b, slope);
    let root = arena.neg(root);
    let root = crate::transforms::eval::eval(arena, root);
    let mut sides: SmallVec<[ExprId; 2]> = SmallVec::new();
    for left in [true, false] {
        let sign = arena.int(if left == rising { -1 } else { 1 });
        let mut f = flat;
        for r in radicals {
            let node = arena.subs_structural(r.node, g, sign);
            let minus_e = arena.num_ratio(-r.atoms[0].1.clone());
            let unit = arena.pow(sign, minus_e);
            let c = arena.mul(&[node, unit]);
            let c = crate::transforms::eval::eval(arena, c);
            if contains_var(arena, c, var_sym) {
                return None;
            }
            f = arena.subs_structural(f, r.c, c);
        }
        sides.push(crate::transforms::eval::eval(arena, f));
    }
    let right = integrate_nested_generic(arena, sides[1], var)?;
    if sides[0] == sides[1] {
        return Some(right);
    }
    let mut left = integrate_nested_generic(arena, sides[0], var)?;
    if let (Some(l), Some(r)) = (
        value_at(arena, left, var, root)?,
        value_at(arena, right, var, root)?,
    ) {
        let shift = arena.sub(r, l);
        left = arena.add(&[left, shift]);
        left = crate::transforms::eval::eval(arena, left);
    }
    let before = arena.gt(root, var);
    let otherwise = arena.bool_true;
    Some(arena.piecewise(&[(left, before), (right, otherwise)]))
}
