//! Radicals of a Möbius function: t = B^{1/q}, t = B₁^{1/q}·B₂^{−1/q} (part of [`integrate`](super)).

use super::*;

// ═══════════════════════════════════════════════════════════════════════════
// Radicals of a Möbius function: t = B^{1/q}, t = B₁^{1/q}·B₂^{−1/q}
// ═══════════════════════════════════════════════════════════════════════════

/// Largest root index `q` [`try_mobius_radical_substitution`] takes (that
/// of [`try_radical_substitution`]).
const MAX_MOBIUS_ROOT: i64 = 6;

/// `m = (a·x + b)/(c·x + d)` with `a`, `b`, `c`, `d` free of `x`.
struct Mobius {
    a: ExprId,
    b: ExprId,
    c: ExprId,
    d: ExprId,
}

/// The coefficients of `m` as a Möbius function of `var` (after its
/// fractions are combined and cancelled), or `None`.
fn mobius_parts(arena: &mut Arena, m: ExprId, var: ExprId, var_sym: SymbolId) -> Option<Mobius> {
    let m = clear_nested_fractions(arena, m, var);
    let (numer, denom) = crate::poly::polybridge::as_numer_denom(arena, m);
    let mut linear = |e: ExprId| -> Option<(ExprId, ExprId)> {
        if contains_var(arena, e, var_sym) {
            symbolic_linear_coeff_of(arena, e, var, var_sym)
        } else {
            Some((arena.zero, e))
        }
    };
    let (a, b) = linear(numer)?;
    let (c, d) = linear(denom)?;
    if contains_var(arena, a, var_sym)
        || contains_var(arena, b, var_sym)
        || contains_var(arena, c, var_sym)
        || contains_var(arena, d, var_sym)
    {
        return None;
    }
    Some(Mobius { a, b, c, d })
}

/// `(node, base, e)` for every power `base^e` in `expr` whose base depends
/// on the variable and whose exponent is a rational number that is not an
/// integer; `None` when a power of such a base has a symbolic exponent or
/// one that depends on the variable.
fn radical_powers(
    arena: &Arena,
    expr: ExprId,
    var_sym: SymbolId,
) -> Option<Vec<(ExprId, ExprId, Q)>> {
    let mut out = Vec::new();
    for id in crate::base::walk::post_order_ids(arena, expr) {
        if let ExprNode::Pow(base, e) = *arena.node(id)
            && contains_var(arena, base, var_sym)
        {
            let r = arena.as_num(e)?;
            if !r.is_integer() {
                out.push((id, base, r.clone()));
            }
        } else if let ExprNode::Pow(_, e) = *arena.node(id)
            && contains_var(arena, e, var_sym)
        {
            return None;
        }
    }
    Some(out)
}

/// Denominators of at most this degree go to the rational integrators
/// cancelled and expanded ([`rational_in_factored_form`]); the one over
/// `ℚ(p₁, …)` takes up to this degree in that form.
const FACTORED_FORM_DEGREE: i64 = 10;

/// The largest exponent of `v` in the expanded polynomial `p`.
fn expanded_degree_in(arena: &Arena, p: ExprId, v: ExprId) -> i64 {
    let mut deg = 0;
    for id in crate::base::walk::post_order_ids(arena, p) {
        if id == v {
            deg = deg.max(1);
        } else if let ExprNode::Pow(b, k) = *arena.node(id)
            && b == v
            && let Some(k) = arena
                .as_num(k)
                .and_then(|k| i64::try_from(k.to_integer()).ok())
        {
            deg = deg.max(k);
        }
    }
    deg
}

/// A rational function `e` of `v` as one quotient: with parameters, the
/// numerator multiplied out over the denominator's factors as they come
/// (`(a − c·t²)⁸`), which the rational integrator over `ℚ(p₁, …)` uses
/// as its square-free decomposition; without, cancelled and expanded
/// ([`clear_nested_fractions`]).
fn rational_in_factored_form(arena: &mut Arena, e: ExprId, v: ExprId) -> ExprId {
    let e = crate::transforms::eval::eval(arena, e);
    let cleared = clear_nested_fractions(arena, e, v);
    let has_parameters = crate::base::walk::free_symbols(arena, cleared)
        .into_iter()
        .any(|s| s != v);
    let (_, d) = crate::poly::polybridge::as_numer_denom(arena, cleared);
    if !has_parameters || expanded_degree_in(arena, d, v) <= FACTORED_FORM_DEGREE {
        return cleared;
    }
    let (n, d) = crate::poly::polybridge::fraction_parts(arena, e);
    let n = crate::transforms::expand::expand(arena, n);
    let n = crate::transforms::eval::eval(arena, n);
    // Each factor multiplied out on its own: a Möbius image such as
    // `a·b·t² + a·(1 − b·t²)` is the constant `a`.
    let factors: SmallVec<[ExprId; 6]> = match arena.node(d) {
        ExprNode::Mul(children) => children.clone(),
        _ => SmallVec::from_slice(&[d]),
    };
    let mut expanded: SmallVec<[ExprId; 6]> = SmallVec::new();
    for f in factors {
        let (base, k) = match *arena.node(f) {
            ExprNode::Pow(b, k) => (b, Some(k)),
            _ => (f, None),
        };
        let base = crate::transforms::expand::expand(arena, base);
        let base = crate::transforms::eval::eval(arena, base);
        expanded.push(match k {
            Some(k) => arena.pow(base, k),
            None => base,
        });
    }
    let d = arena.mul(&expanded);
    arena.div(n, d)
}

/// Is `e` a rational function of the symbol `v` (sums, products and
/// integer powers of `v` and of constants)?
pub(super) fn is_rational_in(arena: &Arena, e: ExprId, v: SymbolId) -> bool {
    let mut depends: FxHashMap<ExprId, bool> = FxHashMap::default();
    for id in crate::base::walk::post_order_ids(arena, e) {
        let node = arena.node(id);
        let mut below = matches!(node, ExprNode::Symbol(s) if *s == v);
        node.for_each_child(|c| below |= depends.get(&c).copied().unwrap_or(false));
        if below {
            let ok = match node {
                ExprNode::Symbol(_) | ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Neg(_) => {
                    true
                }
                ExprNode::Pow(_, ex) => arena.as_num(*ex).is_some_and(|r| r.is_integer()),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        depends.insert(id, below);
    }
    true
}

/// `expr` with every product `B₁^{e₁}·B₂^{e₂}·r` (`e₁ + e₂` an integer)
/// written `t^{q·e₁}·B₂^{e₁+e₂}·r` — exact for `t = B₁^{1/q}·B₂^{−1/q}`,
/// since `B₁^{e₁} = (B₁^{1/q})^{q·e₁}` and `B₂^{e₂} = (B₂^{−1/q})^{−q·e₂}`
/// for principal powers, and `(B₂^{−1/q})^{−q·k} = B₂^k` for an integer
/// `k`.  `None` when a radical of `B₁` or `B₂` is left over (one without
/// its partner, or a pair whose exponents do not sum to an integer:
/// `∛(1 + x)·∛(1 − x)` is elliptic).
fn pair_radicals(
    arena: &mut Arena,
    expr: ExprId,
    b1: ExprId,
    b2: ExprId,
    t: ExprId,
    q: i64,
) -> Option<ExprId> {
    let radical_of = |arena: &Arena, id: ExprId, base: ExprId| -> Option<(ExprId, Q)> {
        match *arena.node(id) {
            ExprNode::Pow(b, e) if b == base => {
                let r = arena.as_num(e)?;
                (!r.is_integer()).then(|| (id, r.clone()))
            }
            _ => None,
        }
    };
    let q_ratio = Q::from_integer(q.into());
    let mut cur = expr;
    for _ in 0..64 {
        let mut hit = None;
        for id in crate::base::walk::post_order_ids(arena, cur) {
            if let ExprNode::Mul(children) = arena.node(id) {
                let p1 = children.iter().find_map(|&c| radical_of(arena, c, b1));
                let p2 = children.iter().find_map(|&c| radical_of(arena, c, b2));
                if let (Some(p1), Some(p2)) = (p1, p2) {
                    hit = Some((id, children.clone(), p1, p2));
                    break;
                }
            }
        }
        let Some((id, children, (n1, e1), (n2, e2))) = hit else {
            break;
        };
        let sum = &e1 + &e2;
        if !sum.is_integer() {
            return None;
        }
        let mut rest: SmallVec<[ExprId; 6]> = children
            .iter()
            .copied()
            .filter(|&c| c != n1 && c != n2)
            .collect();
        let k = arena.num_ratio(&e1 * &q_ratio);
        rest.push(arena.pow(t, k));
        let s = arena.num_ratio(sum);
        rest.push(arena.pow(b2, s));
        let replacement = arena.mul(&rest);
        cur = arena.subs_structural(cur, id, replacement);
    }
    let leftover = crate::base::walk::post_order_ids(arena, cur)
        .into_iter()
        .any(|id| radical_of(arena, id, b1).is_some() || radical_of(arena, id, b2).is_some());
    (!leftover).then_some(cur)
}

/// `∫ R(x, B^{p₁/q₁}, …) dx` for one base `B = (a·x + b)/(c·x + d)` (a
/// linear `a + b·x` among them), and `∫ R(x, B₁^{e₁}·B₂^{e₂}, …) dx` for
/// two bases whose quotient is such a function, with the radicals in
/// products whose exponents sum to integers (`√(1 + x)/√(1 − x)`,
/// `x^{−7/2}/√(a + b·x)`, `(a + b/x)^{3/2}`): the substitution
/// `t = B^{1/q}` (`t = B₁^{1/q}·B₂^{−1/q}`), `q` the least common
/// denominator of the exponents, makes the integrand rational,
/// `x = (d·tᵠ − b)/(a − c·tᵠ)` and `dx = q·t^{q−1}·(a·d − b·c)/(a − c·tᵠ)²·dt`
/// (SymPy's `sqrt_fractional_linear_rule` for one base; the pairing is the
/// classical one of Chebyshev's binomial integrals).
///
/// Exact for principal powers wherever `t` is: `tᵠ = B` (`B₁/B₂`) holds
/// as an identity of complex numbers, and every radical of the integrand is
/// an integer power of `t` times a rational function of `x` (see
/// [`pair_radicals`]), so the answer `G(t(x))` is an antiderivative at
/// complex values of the integrand too, and needs no `|·|` or `sign`
/// (SymPy writes `√(x + 1)/√(1 − x)` as `√((x + 1)/(1 − x))`, which differs
/// in sign for `x > 1`).  Where the integrand is real, `t` is real, and the
/// rational antiderivative `G` (logarithms at its poles, `atan` of
/// polynomials) is continuous between the poles of the `t`-integrand,
/// which are singularities of the integrand or `x = ∞`.
///
/// An integrand `xᵐ·h(xⁿ)` (`n ≥ 2` the gcd of the exponents of `x` in
/// `h`, `m` rational) is first written in `w = xⁿ`, `xᵐ·dx =
/// w^{(m+1−n)/n}·dw/n` ([`power_substituted`]): the binomial
/// `xᵐ·(a + b·xⁿ)ᵖ` becomes a radical of a linear function of `w` when
/// `(m + 1)/n` is an integer, and a pair with the radical of `w` itself when
/// `(m + 1)/n + p` is — Chebyshev's two elementary cases besides an
/// integer `p` (Gradshteyn–Ryzhik 2.202; Rubi 1.1.3.2).  The radicals of
/// `w` stand for powers of `x` (`w^{1/q}` is `x^{n/q}`, not `(xⁿ)^{1/q}`),
/// and the identities used hold for those as they do for principal powers
/// of `w`.  `t` then has the radical of `w` in its numerator, so that
/// `x = 0`, where `x^{−1}`-type powers change sign but the integrand may
/// be continuous (`√(a + b·x²)`), maps to the finite `t = 0`, not across
/// `t = ∞` (where an `atan` or a pair of complex logarithms of `G` jumps).
pub(super) fn try_mobius_radical_substitution(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    let back = match power_substituted(arena, expr, var, var_sym) {
        Some((f_w, w, n)) => {
            let ExprNode::Symbol(w_sym) = *arena.node(w) else {
                return None;
            };
            let g = mobius_core(arena, f_w, w, w_sym, true)?;
            unmap_power(arena, g, w, var, n)
        }
        None => match mobius_core(arena, expr, var, var_sym, false) {
            Some(g) => g,
            None => mobius_core_split(arena, expr, var, var_sym)?,
        },
    };
    let back = crate::transforms::eval::eval(arena, back);
    if candidate_rejected(arena, expr, back, var, var_sym) {
        tracing::debug!("integrate: rejecting unverified Möbius-radical closed form");
        return None;
    }
    if SUBST_DEPTH.with(std::cell::Cell::get) == 0
        && let Some(split) = split_between_zeros(arena, expr, var, var_sym)
        && steps_at_a_radicand_zero(arena, split, back, var, var_sym)
        && let Some(g) = mobius_core(arena, split, var, var_sym, false)
    {
        let g = crate::transforms::eval::eval(arena, g);
        let g = arcsines_of_two_roots(arena, g, var, var_sym);
        if !candidate_rejected(arena, expr, g, var, var_sym)
            && !steps_at_a_radicand_zero(arena, split, g, var, var_sym)
        {
            return Some(g);
        }
    }
    if SUBST_DEPTH.with(std::cell::Cell::get) == 0
        && steps_at_a_radicand_zero(arena, expr, back, var, var_sym)
    {
        if let Some(joined) = try_joined_square_roots(arena, expr, var, var_sym)
            && let joined = without_arctangent_steps(arena, expr, joined, var, var_sym)
            && !steps_at_a_radicand_zero(arena, expr, joined, var, var_sym)
        {
            return Some(joined);
        }
        let mended = arcsines_of_two_roots(arena, back, var, var_sym);
        if mended != back
            && !candidate_rejected(arena, expr, mended, var, var_sym)
            && !steps_at_a_radicand_zero(arena, expr, mended, var, var_sym)
        {
            return Some(mended);
        }
    }
    Some(back)
}

/// `f` with every power `Qᵉ` (`2e` odd) of a quadratic over ℚ that is positive
/// between two rational zeros `r₁ < r₂` written `(−α)ᵉ·(r₂ − x)ᵉ·(x − r₁)ᵉ`: an
/// identity at every real `x`, the last two never both negative.  The split
/// of [`mobius_core_split`], into `(x − r₁)ᵉ·(x − r₂)ᵉ` and a factor that is
/// constant on each side of a zero, leaves a step there: `∫ √(1 − x²)/(x + 2) dx`
/// had one at `x = 1` up to 0.64.  `None` without such a power.
fn split_between_zeros(
    arena: &mut Arena,
    f: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    let radicals = radical_powers(arena, f, var_sym)?;
    let two = num_bigint::BigInt::from(2);
    let mut out = f;
    for (node, base, e) in radicals {
        if *e.denom() != two {
            return None;
        }
        let q = crate::poly::polybridge::expr_to_poly(arena, base, var)?;
        let [c0, c1, c2] = q.coeffs() else {
            continue;
        };
        if !c2.is_negative() {
            continue;
        }
        let (c0, c1, c2) = (c0.clone(), c1.clone(), c2.clone());
        let four = Q::from_integer(4.into());
        let disc = &c1 * &c1 - four * &c2 * &c0;
        let root = arena.num_ratio(disc);
        let root = arena.sqrt(root);
        let root = crate::transforms::eval::eval(arena, root);
        let Some(root) = arena.as_num(root).filter(|r| r.is_positive()).cloned() else {
            continue;
        };
        // (`c₂ < 0`: the larger zero has the minus sign)
        let twice = Q::from_integer(2.into()) * &c2;
        let upper = (-&c1 - &root) / &twice;
        let lower = (-&c1 + &root) / &twice;
        let e_id = arena.num_ratio(e);
        let minus_lead = arena.num_ratio(-c2);
        let (upper, minus_lower) = (arena.num_ratio(upper), arena.num_ratio(-lower));
        let minus_x = arena.neg(var);
        let falling = arena.add(&[upper, minus_x]);
        let rising = arena.add(&[var, minus_lower]);
        let factors = [minus_lead, falling, rising].map(|b| arena.pow(b, e_id));
        let split = arena.mul(&factors);
        out = arena.subs_structural(out, node, split);
    }
    (out != f).then(|| crate::transforms::eval::eval(arena, out))
}

/// Does the answer `big_f` step at a zero of a linear radicand of `f` where
/// `f` is continuous ([`steps_at`]), at the sample values of the parameters?
fn steps_at_a_radicand_zero(
    arena: &mut Arena,
    f: ExprId,
    big_f: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> bool {
    let mut linear: SmallVec<[(ExprId, ExprId); 2]> = SmallVec::new();
    for (_, g, _) in radical_powers(arena, f, var_sym).unwrap_or_default() {
        if let Some(ab) = symbolic_linear_coeff_of(arena, g, var, var_sym)
            && !linear.contains(&ab)
        {
            linear.push(ab);
        }
    }
    if linear.len() < 2 {
        return false;
    }
    bound_both_ways(arena, f, big_f, var)
        .into_iter()
        .any(|(_, bound)| {
            let mut zeros: Vec<f64> = Vec::new();
            for (_, g, _) in radical_powers(arena, bound.f, var_sym).unwrap_or_default() {
                if let Some((a, b)) = symbolic_linear_coeff_of(arena, g, var, var_sym) {
                    let r = arena.div(b, a);
                    let r = arena.neg(r);
                    zeros.extend(crate::transforms::evalf::eval_const_f64(arena, r));
                }
            }
            steps_at(arena, bound.f, bound.big_f, var, &zeros).is_some()
        })
}

/// `e` with every `atan(k·√A/√B)`, for linear `A`, `B` over ℚ that are never
/// both negative and a rational `k²`, written `asin(k·√A/√M)`, `M = k²·A + B`,
/// times `sign(M)` where `M < 0` for `A < 0 < B`.  The derivatives are equal
/// (`√M·√(B/M) = ±√B`), and the arcsine is continuous at the zero of `B`, where
/// the arctangent steps by `π`.  `M = 0` is a pole of the derivative.
fn arcsines_of_two_roots(arena: &mut Arena, e: ExprId, var: ExprId, var_sym: SymbolId) -> ExprId {
    let half = Q::new(1.into(), 2.into());
    let mut out = e;
    for id in crate::base::walk::post_order_ids(arena, e) {
        let ExprNode::Atan(u) = *arena.node(id) else {
            continue;
        };
        let ExprNode::Mul(factors) = arena.node(u).clone() else {
            continue;
        };
        let (mut upper, mut lower) = (None, None);
        let mut rest: SmallVec<[ExprId; 6]> = SmallVec::new();
        for c in factors {
            match *arena.node(c) {
                ExprNode::Pow(b, q) if contains_var(arena, b, var_sym) => match arena.as_num(q) {
                    Some(q) if *q == half && upper.is_none() => upper = Some((c, b)),
                    Some(q) if *q == -half.clone() && lower.is_none() => lower = Some(b),
                    _ => rest.push(c),
                },
                _ => rest.push(c),
            }
        }
        let (Some((root_a, a)), Some(b)) = (upper, lower) else {
            continue;
        };
        let k = arena.mul(&rest);
        let two = arena.int(2);
        let k2 = arena.pow(k, two);
        let k2 = crate::transforms::eval::eval(arena, k2);
        let mut linear = |e: ExprId| -> Option<(Q, Q)> {
            let (p, q) = symbolic_linear_coeff_of(arena, e, var, var_sym)?;
            Some((arena.as_num(p)?.clone(), arena.as_num(q)?.clone()))
        };
        let (Some((a1, a0)), Some((b1, b0))) = (linear(a), linear(b)) else {
            continue;
        };
        let Some(k2) = arena.as_num(k2).filter(|q| q.is_positive()).cloned() else {
            continue;
        };
        // (`|b₁|·A + |a₁|·B` is this constant)
        if !(&a1 * &b1).is_negative() || (b1.abs() * &a0 + a1.abs() * &b0).is_negative() {
            continue;
        }
        let (m1, m0) = (&k2 * &a1 + &b1, &k2 * &a0 + &b0);
        if m1.is_zero() && !m0.is_positive() {
            continue;
        }
        // on the ray where `M < 0`, `A` has the sign of `−a₁·m₁`
        let signed = (&a1 * &m1).is_positive();
        let slope = arena.num_ratio(m1);
        let line = arena.mul(&[slope, var]);
        let shift = arena.num_ratio(m0);
        let m = arena.add(&[line, shift]);
        let power = arena.num_ratio(-half.clone());
        let root_m = arena.pow(m, power);
        let sine = arena.mul(&[k, root_a, root_m]);
        let mut arc = arena.asin(sine);
        if signed {
            let sign = arena.sign(m);
            arc = arena.mul(&[sign, arc]);
        }
        out = arena.subs_structural(out, id, arc);
    }
    crate::transforms::eval::eval(arena, out)
}

/// The answer `big_f` for `∫ f` with its arctangents written as arcsines
/// ([`continuous_arctangents`]) where it steps at a zero of one of their
/// radicands and the new form does not, at the sample values of the
/// parameters; else `big_f`.  (Beside a factor that is constant on each side
/// of the zero only, `√(g³)·g^(−3/2)`, the step of the arctangent may be the one
/// that makes the product continuous: `∫ √((4 − x²)³)/x² dx`.)
pub(super) fn without_arctangent_steps(
    arena: &mut Arena,
    f: ExprId,
    big_f: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> ExprId {
    let mended = continuous_arctangents(arena, big_f, var, var_sym);
    if mended == big_f {
        return big_f;
    }
    let old = bound_both_ways(arena, f, big_f, var);
    let new = bound_both_ways(arena, f, mended, var);
    let (mut old_steps, mut new_steps) = (false, false);
    for ((_, old), (_, new)) in old.into_iter().zip(new) {
        let mut zeros: Vec<f64> = Vec::new();
        for (_, d, _) in radical_powers(arena, old.big_f, var_sym).unwrap_or_default() {
            for r in real_roots(arena, d, var).unwrap_or_default() {
                zeros.extend(crate::transforms::evalf::eval_const_f64(arena, r));
            }
        }
        old_steps |= steps_at(arena, old.f, old.big_f, var, &zeros).is_some();
        new_steps |= steps_at(arena, new.f, new.big_f, var, &zeros).is_some();
    }
    if old_steps && !new_steps {
        mended
    } else {
        big_f
    }
}

/// `e` with every `atan(N/√D)` (`N`, `D` real at every real `x`, `D` not proved
/// positive) written `asin(N/√M)`, `M = N² + D`.  The derivatives are equal at
/// every real `x`: `1 − N²/M = D/M`, and `√(D/M) = √D/√M` for `M > 0` and for `M
/// < 0`, where `D < 0` too.  The arctangent passes `∞` where `D = 0` and steps
/// by `π`; the arcsine is `±π/2` there and continuous.  Up to 0.64 `∫ √(1 −
/// x²)/x² dx` held `atan(x/√(1 − x²))`, and fell from `π/2` to `−π/2` at `x = 1`.
fn continuous_arctangents(arena: &mut Arena, e: ExprId, var: ExprId, var_sym: SymbolId) -> ExprId {
    use crate::base::assumptions::{AssumptionCache, Props};
    let mut out = e;
    for id in crate::base::walk::post_order_ids(arena, e) {
        let ExprNode::Atan(u) = *arena.node(id) else {
            continue;
        };
        let ExprNode::Mul(factors) = arena.node(u).clone() else {
            continue;
        };
        let minus_half = Q::new((-1).into(), 2.into());
        let Some((at, d)) = factors.iter().enumerate().find_map(|(i, &c)| {
            let ExprNode::Pow(b, q) = *arena.node(c) else {
                return None;
            };
            (contains_var(arena, b, var_sym) && arena.as_num(q) == Some(&minus_half))
                .then_some((i, b))
        }) else {
            continue;
        };
        let rest: SmallVec<[ExprId; 6]> = factors
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (i != at).then_some(c))
            .collect();
        let n = arena.mul(&rest);
        // (`√(x² + 1)` has no zero: the arctangent is continuous)
        let no_zero = Truth::from(AssumptionCache::new().query(arena, d, Props::NONNEGATIVE))
            .is_true()
            || crate::poly::polybridge::expr_to_poly(arena, d, var).is_some_and(|p| {
                p.is_constant() || crate::poly::sturm::SturmChain::new(&p).has_no_real_roots()
            });
        let mut line = crate::transforms::realness::RealVariable::on_the_line(arena, var);
        if no_zero || !line.is_real(arena, n) || !line.is_real(arena, d) {
            continue;
        }
        let two = arena.int(2);
        let n2 = arena.pow(n, two);
        let m = arena.add(&[n2, d]);
        let m = crate::transforms::expand::expand(arena, m);
        let m = crate::transforms::eval::eval(arena, m);
        if arena.is_zero_structural(m) {
            continue;
        }
        let power = arena.rational(-1, 2);
        let root = arena.pow(m, power);
        let sine = arena.mul(&[n, root]);
        let sine = crate::transforms::eval::eval(arena, sine);
        let arc = arena.asin(sine);
        out = arena.subs_structural(out, id, arc);
    }
    if out == e {
        e
    } else {
        crate::transforms::eval::eval(arena, out)
    }
}

/// [`mobius_core`] with every radical base written as monic linear factors
/// times a locally constant coefficient: `(a + b·x)ᵉ = K·(x + a/b)ᵉ` and,
/// for a quadratic `Q = α·x² + β·x + γ` whose discriminant is a square
/// `s²` in `ℚ[parameters]`, `Qᵉ = K·(x − r₁)ᵉ·(x − r₂)ᵉ` with
/// `r = (−β ± s)/(2α)` (`√(b·x + c·x²)`, `√(d² − e²·x²)`,
/// `√(c − a²·c·x²)`; Rubi 1.2.1, 7.3.6).  `K = Qᵉ·∏(x − rᵢ)^{−e}` has
/// derivative 0: it is integrated as a parameter and put back (Rubi's
/// "piecewise constant extraction").  For real parameters it changes
/// value only at a root, where the integrand passes from real to complex
/// — except at a double root (`√(a² + 2a·b·x + b²·x²) = K·(x + a/b)`,
/// real on both sides): there the antiderivative `K·G` is made continuous
/// by `G(r) = 0`, as the `P·|g|` rule does, or refused when `G(r)` is not
/// finite.
fn mobius_core_split(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    let radicals = radical_powers(arena, expr, var_sym)?;
    if radicals.is_empty() {
        return None;
    }
    let mut replaced: Vec<(ExprId, ExprId)> = Vec::new();
    let mut constants: Vec<(ExprId, ExprId)> = Vec::new();
    let mut double_roots: Vec<(ExprId, ExprId)> = Vec::new();
    let two = arena.int(2);
    for (node, base, e) in &radicals {
        if replaced.iter().any(|&(n, _)| n == *node) {
            continue;
        }
        // Monic linear factors of the base, with multiplicities.
        let mut factors: SmallVec<[(ExprId, i64); 2]> = SmallVec::new();
        let mut double: Option<ExprId> = None;
        if let Some((alpha, beta)) = symbolic_linear_coeff_of(arena, *base, var, var_sym) {
            let r = arena.div(beta, alpha);
            let r = arena.neg(r);
            let r = crate::transforms::eval::eval(arena, r);
            factors.push((arena.sub(var, r), 1));
        } else if let Some((a2, a1, a0)) = symbolic_quadratic_coeffs(arena, *base, var, var_sym) {
            let a1_sq = arena.pow(a1, two);
            let four = arena.int(4);
            let prod = arena.mul(&[four, a2, a0]);
            let disc = arena.sub(a1_sq, prod);
            let disc = crate::transforms::expand::expand(arena, disc);
            let disc = crate::transforms::eval::eval(arena, disc);
            let s = crate::calculus::risch::polynomial_sqrt(arena, disc)?;
            let two_a2 = arena.mul(&[two, a2]);
            let neg_a1 = arena.neg(a1);
            if arena.is_zero_structural(s) {
                let r = arena.div(neg_a1, two_a2);
                let r = crate::transforms::eval::eval(arena, r);
                factors.push((arena.sub(var, r), 2));
                double = Some(r);
            } else {
                for sign_s in [arena.neg(s), s] {
                    let num = arena.add(&[neg_a1, sign_s]);
                    let r = arena.div(num, two_a2);
                    let r = crate::transforms::eval::eval(arena, r);
                    factors.push((arena.sub(var, r), 1));
                }
            }
        } else {
            return None;
        }
        let e_id = arena.num_ratio(e.clone());
        let mut k_parts: SmallVec<[ExprId; 3]> = SmallVec::new();
        k_parts.push(arena.pow(*base, e_id));
        let mut new_parts: SmallVec<[ExprId; 3]> = SmallVec::new();
        for &(l, mult) in &factors {
            let em = e * Q::from_integer(mult.into());
            let em_id = arena.num_ratio(em.clone());
            new_parts.push(arena.pow(l, em_id));
            let neg_em = arena.num_ratio(-em);
            k_parts.push(arena.pow(l, neg_em));
        }
        let k = arena.mul(&k_parts);
        let k = crate::transforms::eval::eval(arena, k);
        if k != arena.one {
            let kappa = crate::transforms::subs::fresh_symbol(
                arena,
                &format!("__mk{}", constants.len()),
                &[expr, var],
            );
            constants.push((kappa, k));
            if let Some(r) = double {
                double_roots.push((kappa, r));
            }
            new_parts.push(kappa);
        } else if double.is_some() {
            return None;
        }
        replaced.push((*node, arena.mul(&new_parts)));
    }
    if constants.is_empty() {
        return None;
    }
    let rewritten = arena.subs_map_structural(expr, &replaced);
    let rewritten = crate::transforms::eval::eval(arena, rewritten);
    let mut g = mobius_core(arena, rewritten, var, var_sym, false)?;
    for &(kappa, r) in &double_roots {
        let g1 = crate::transforms::diff::diff(arena, g, kappa);
        let at = arena.subs_structural(g1, var, r);
        let at = crate::transforms::eval::eval(arena, at);
        if contains_var(arena, at, var_sym)
            || contains_non_finite(arena, at)
            || crate::base::walk::has_unevaluated(arena, at)
        {
            return None;
        }
        let shift = arena.mul(&[kappa, at]);
        g = arena.sub(g, shift);
    }
    for &(kappa, k) in &constants {
        g = arena.subs_structural(g, kappa, k);
    }
    Some(g)
}

/// `(f_w, w, n)` with `∫ f dx = ∫ f_w dw` at `w = xⁿ`, `n ≥ 2`, for
/// `f = xᵐ·h` where `x` occurs in `h` only in integer powers `xᵏ` with
/// `n | k` (`m` rational, the exponent of a top-level factor `xᵐ`, or 0):
/// `f_w = w^{(m+1−n)/n}·h(w)/n`.  `None` when `n < 2` or `h` has `x`
/// elsewhere.
fn power_substituted(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<(ExprId, ExprId, i64)> {
    use num_integer::Integer;
    let monomial_exponent = |arena: &Arena, f: ExprId| -> Option<Q> {
        if f == var {
            return Some(Q::one());
        }
        match *arena.node(f) {
            ExprNode::Pow(b, e) if b == var => arena.as_num(e).cloned(),
            _ => None,
        }
    };
    let (m, rest): (Q, SmallVec<[ExprId; 6]>) = match arena.node(expr) {
        ExprNode::Mul(children) => {
            let children = children.clone();
            let mut m = Q::zero();
            let mut rest = SmallVec::new();
            for c in children {
                match monomial_exponent(arena, c) {
                    Some(k) => m += k,
                    None => rest.push(c),
                }
            }
            (m, rest)
        }
        _ => (Q::zero(), SmallVec::from_slice(&[expr])),
    };
    let mut g = num_bigint::BigInt::zero();
    let mut found = false;
    for &r in &rest {
        for id in crate::base::walk::post_order_ids(arena, r) {
            let node = arena.node(id);
            if let ExprNode::Pow(b, e) = *node
                && b == var
            {
                let k = arena.as_num(e)?;
                if !k.is_integer() {
                    return None;
                }
                g = g.gcd(&k.to_integer());
                found = true;
                continue;
            }
            let mut bare = false;
            node.for_each_child(|c| bare |= c == var);
            if bare {
                return None;
            }
        }
    }
    let n = i64::try_from(&g).ok()?;
    if !found || !(2..=12).contains(&n) {
        return None;
    }
    let w = crate::transforms::subs::fresh_symbol(arena, "__mw", &[expr, var]);
    let n_q = Q::from_integer(n.into());
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
    for &r in &rest {
        for id in crate::base::walk::post_order_ids(arena, r) {
            if let ExprNode::Pow(b, e) = *arena.node(id)
                && b == var
                && let Some(k) = arena.as_num(e).cloned()
                && !pairs.iter().any(|&(old, _)| old == id)
            {
                let k_w = arena.num_ratio(k / &n_q);
                let w_k = arena.pow(w, k_w);
                pairs.push((id, w_k));
            }
        }
    }
    let mut factors: SmallVec<[ExprId; 6]> = SmallVec::new();
    for &r in &rest {
        factors.push(arena.subs_map_structural(r, &pairs));
    }
    let e_w = arena.num_ratio((&m + Q::one() - &n_q) / &n_q);
    factors.push(arena.pow(w, e_w));
    factors.push(arena.rational(1, n));
    let f_w = arena.mul(&factors);
    if contains_var(arena, f_w, var_sym) {
        return None;
    }
    Some((f_w, w, n))
}

/// `e` in `w = xⁿ` written in `x`: `wʳ → x^{n·r}` (the radicals of
/// [`power_substituted`]'s `w` are powers of `x`), then `w → xⁿ`.
fn unmap_power(arena: &mut Arena, e: ExprId, w: ExprId, var: ExprId, n: i64) -> ExprId {
    let n_q = Q::from_integer(n.into());
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
    for id in crate::base::walk::post_order_ids(arena, e) {
        if let ExprNode::Pow(b, r) = *arena.node(id)
            && b == w
            && let Some(r) = arena.as_num(r).cloned()
            && !pairs.iter().any(|&(old, _)| old == id)
        {
            let nr = arena.num_ratio(r * &n_q);
            let x_nr = arena.pow(var, nr);
            pairs.push((id, x_nr));
        }
    }
    let e = arena.subs_map_structural(e, &pairs);
    let n_id = arena.int(n);
    let x_n = arena.pow(var, n_id);
    arena.subs_structural(e, w, x_n)
}

/// The substitution of [`try_mobius_radical_substitution`] in the variable
/// `var` (`x`, or `w = xⁿ`): the antiderivative in `var`, not yet checked.
/// `w_first`: in a pair, the radical of `var` itself goes into the
/// numerator of `t`.
fn mobius_core(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
    w_first: bool,
) -> Option<ExprId> {
    use num_integer::Integer;
    let radicals = radical_powers(arena, expr, var_sym)?;
    let mut bases: SmallVec<[ExprId; 2]> = SmallVec::new();
    let mut q_lcm = num_bigint::BigInt::one();
    for (_, b, e) in &radicals {
        if !bases.contains(b) {
            bases.push(*b);
        }
        q_lcm = q_lcm.lcm(e.denom());
    }
    if bases.is_empty() || bases.len() > 2 {
        return None;
    }
    let q = i64::try_from(&q_lcm).ok()?;
    if !(2..=MAX_MOBIUS_ROOT).contains(&q) {
        return None;
    }
    let t = arena.internal_symbol("__mt");
    let ExprNode::Symbol(t_sym) = *arena.node(t) else {
        return None;
    };
    let q_ratio = Q::from_integer(q.into());
    let inv_q = arena.rational(1, q);
    let (ratio, sub, t_of_x) = if let [b] = bases[..] {
        let mut sub = expr;
        for (node, _, e) in &radicals {
            let k = arena.num_ratio(e * &q_ratio);
            let tk = arena.pow(t, k);
            sub = arena.subs_structural(sub, *node, tk);
        }
        (b, sub, arena.pow(b, inv_q))
    } else {
        let (b1, b2) = if w_first && bases[1] == var {
            (bases[1], bases[0])
        } else {
            (bases[0], bases[1])
        };
        let sub = pair_radicals(arena, expr, b1, b2, t, q)?;
        let neg_inv_q = arena.rational(-1, q);
        let r1 = arena.pow(b1, inv_q);
        let r2 = arena.pow(b2, neg_inv_q);
        (arena.div(b1, b2), sub, arena.mul(&[r1, r2]))
    };
    let Mobius { a, b, c, d } = mobius_parts(arena, ratio, var, var_sym)?;
    let ad = arena.mul(&[a, d]);
    let bc = arena.mul(&[b, c]);
    let det = arena.sub(ad, bc);
    let det = crate::transforms::eval::eval(arena, det);
    if arena.is_zero_structural(det) {
        return None;
    }
    let q_id = arena.int(q);
    let t_q = arena.pow(t, q_id);
    let d_tq = arena.mul(&[d, t_q]);
    let x_num = arena.sub(d_tq, b);
    let c_tq = arena.mul(&[c, t_q]);
    let x_den = arena.sub(a, c_tq);
    let x_of_t = arena.div(x_num, x_den);
    let qm1 = arena.int(q - 1);
    let t_qm1 = arena.pow(t, qm1);
    let two = arena.int(2);
    let den_sq = arena.pow(x_den, two);
    let dx_num = arena.mul(&[q_id, t_qm1, det]);
    let dx_dt = arena.div(dx_num, den_sq);
    let sub = arena.subs_structural(sub, var, x_of_t);
    if contains_var(arena, sub, var_sym) {
        return None;
    }
    let integrand = arena.mul(&[sub, dx_dt]);
    let integrand = rational_in_factored_form(arena, integrand, t);
    if !is_rational_in(arena, integrand, t_sym) {
        return None;
    }
    tracing::debug!(integrand_t = %arena.display(integrand), "integrate: Möbius radical substitution");
    let res = integrate_nested_generic(arena, integrand, t)?;
    let res = analytic_logs(arena, res, t_sym)?;
    let res = logs_off_the_cut_at(arena, res, t, t_of_x, var);
    let res = root_sum_logs_from_zero(arena, res, integrand, t, t_sym);
    Some(arena.subs_structural(res, t, t_of_x))
}

/// `∫ R(x, √g₁·√g₂) dx` for two real linear functions that are never both
/// negative (`1 − x` and `1 + x`): there `g₁^e₁·g₂^e₂ =
/// (g₁·g₂)^m·g₁^(e₁−m)·g₂^(e₂−m)`, `m` the smaller exponent, is an identity
/// at every real `x` (the arguments of the two add up to at most `π`), and
/// the integrand is one with the square root of a quadratic.  `t = √g₁/√g₂`
/// is `∞` where `g₂ = 0`, in the middle of the line: up to 0.64 `∫ √(1 −
/// x)·√(1 + x) dx` held `atan(√(1 + x)/√(1 − x))` and fell from `π/2` to
/// `−π/2` at `x = 1`, where the integrand is continuous.
fn try_joined_square_roots(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    use crate::base::assumptions::{AssumptionCache, Props};
    let radicals = radical_powers(arena, expr, var_sym)?;
    let two = num_bigint::BigInt::from(2);
    let mut bases: SmallVec<[ExprId; 2]> = SmallVec::new();
    for (_, b, e) in &radicals {
        if *e.denom() != two {
            return None;
        }
        if !bases.contains(b) {
            bases.push(*b);
        }
    }
    let [g1, g2] = bases[..] else {
        return None;
    };
    let (a1, b1) = symbolic_linear_coeff_of(arena, g1, var, var_sym)?;
    let (a2, b2) = symbolic_linear_coeff_of(arena, g2, var, var_sym)?;
    let mut cache = AssumptionCache::new();
    let mut holds = |arena: &mut Arena, e: ExprId, p: Props| {
        let e = crate::transforms::eval::eval(arena, e);
        Truth::from(cache.query(arena, e, p)).is_true()
    };
    // (`|a₂|·g₁ + |a₁|·g₂` is the constant `|a₂|·b₁ + |a₁|·b₂` for slopes of
    // opposite sign)
    let slopes = arena.mul(&[a1, a2]);
    let [w1, w2] = [a2, a1].map(|a| arena.abs(a));
    let p = arena.mul(&[w1, b1]);
    let q = arena.mul(&[w2, b2]);
    let constant = arena.add(&[p, q]);
    if !holds(arena, slopes, Props::NONPOSITIVE) || !holds(arena, constant, Props::NONNEGATIVE) {
        return None;
    }
    let product = arena.mul(&[g1, g2]);
    let product = crate::transforms::expand::expand(arena, product);
    let mut joined = expr;
    for _ in 0..radicals.len() {
        let hit = crate::base::walk::post_order_ids(arena, joined)
            .into_iter()
            .find_map(|id| {
                let ExprNode::Mul(children) = arena.node(id) else {
                    return None;
                };
                let radical = |g: ExprId| {
                    children.iter().find_map(|&c| match *arena.node(c) {
                        ExprNode::Pow(b, e) if b == g => {
                            let e = arena.as_num(e)?;
                            (!e.is_integer()).then(|| (c, e.clone()))
                        }
                        _ => None,
                    })
                };
                Some((id, children.clone(), radical(g1)?, radical(g2)?))
            });
        let Some((id, children, (n1, e1), (n2, e2))) = hit else {
            break;
        };
        let m = e1.clone().min(e2.clone());
        let mut factors: SmallVec<[ExprId; 6]> = children
            .iter()
            .copied()
            .filter(|&c| c != n1 && c != n2)
            .collect();
        for (base, e) in [(product, m.clone()), (g1, &e1 - &m), (g2, &e2 - &m)] {
            let e = arena.num_ratio(e);
            factors.push(arena.pow(base, e));
        }
        let replacement = arena.mul(&factors);
        joined = arena.subs_structural(joined, id, replacement);
    }
    // (a radical without its partner)
    if radical_powers(arena, joined, var_sym)?
        .iter()
        .any(|&(_, b, _)| b == g1 || b == g2)
    {
        return None;
    }
    let joined = crate::transforms::eval::eval(arena, joined);
    tracing::debug!(joined = %arena.display(joined), "integrate: square roots of two linear functions joined");
    let back = integrate_nested(arena, joined, var)?;
    (!candidate_rejected(arena, expr, back, var, var_sym)).then_some(back)
}

/// `e` with every `ln(α·s + β)` in the body of a `RootSum` written `ln(1 +
/// s·α/β)`: the same derivative.  `s = g^(1/q)` of a real `g` runs on rays from
/// 0, on which the second meets its cut only beyond its own zero, a pole of
/// the integrand, while the first crosses it wherever `s` passes the height of
/// `β/α`: up to 0.64 `∫ √(x + c)/(1 + x²) dx` stepped at a regular point left of
/// `−c`.  Only where no zero is a positive `s` ([`no_root_on_side`], of the
/// roots or of all the poles of a rational `integrand`): beyond such a pole
/// the first one is real.
pub(super) fn root_sum_logs_from_zero(
    arena: &mut Arena,
    e: ExprId,
    integrand: ExprId,
    s: ExprId,
    s_sym: SymbolId,
) -> ExprId {
    let mut out = e;
    // no positive pole of the integrand at all (asked when first needed)
    let mut no_pole: Option<bool> = None;
    for id in crate::base::walk::post_order_ids(arena, e) {
        let ExprNode::RootSum(poly, body, r) = *arena.node(id) else {
            continue;
        };
        if !contains_var(arena, body, s_sym) {
            continue;
        }
        let mut new_body = body;
        for l in crate::base::walk::post_order_ids(arena, body) {
            let ExprNode::Ln(v) = *arena.node(l) else {
                continue;
            };
            if !contains_var(arena, v, s_sym) {
                continue;
            }
            let Some((alpha, beta)) = symbolic_linear_coeff_of(arena, v, s, s_sym) else {
                continue;
            };
            if arena.is_zero_structural(beta) {
                continue;
            }
            let slope = arena.div(alpha, beta);
            let slope = crate::transforms::eval::eval(arena, slope);
            // the zero of `1 + s·q/r` is `−r/q`
            let scale = arena.mul(&[slope, r]);
            let scale = crate::transforms::eval::eval(arena, scale);
            let side = arena
                .as_num(scale)
                .map(|q| if q.is_negative() { 1 } else { -1 });
            let off = side.is_some_and(|side| no_root_on_side(arena, poly, r, side))
                || *no_pole.get_or_insert_with(|| {
                    // (a logarithm in it has singularities of its own)
                    if !is_rational_in(arena, integrand, s_sym) {
                        return false;
                    }
                    let (_, den) = arena.as_numer_denom_expr(integrand);
                    no_root_on_side(arena, den, s, 1)
                });
            if !off {
                continue;
            }
            let term = arena.mul(&[slope, s]);
            let one = arena.one;
            let v = arena.add(&[one, term]);
            let v = crate::transforms::eval::eval(arena, v);
            let from_zero = arena.ln(v);
            new_body = arena.subs_structural(new_body, l, from_zero);
        }
        if new_body != body {
            let sum = arena.intern(ExprNode::RootSum(poly, new_body, r));
            out = arena.subs_structural(out, id, sum);
        }
    }
    out
}

/// `e` at the sample values of its parameters ([`FTC_PARAMETER_VALUES`] times
/// `sign`, in the order `parameters`), as a polynomial in `v`.
fn polynomial_at(
    arena: &mut Arena,
    e: ExprId,
    v: ExprId,
    parameters: &[ExprId],
    sign: i64,
) -> Option<Poly> {
    let mut at = e;
    for (&p, (n, d)) in parameters.iter().zip(FTC_PARAMETER_VALUES) {
        let value = arena.rational(sign * n, d);
        at = crate::transforms::subs::subs(arena, at, p, value);
    }
    let at = crate::transforms::expand::expand(arena, at);
    let at = crate::transforms::eval::eval(arena, at);
    crate::poly::polybridge::expr_to_poly(arena, at, v).filter(|p| !p.is_zero())
}

/// Has the polynomial `e` in `v` no positive root (`side = 1`; no negative
/// one for `side = −1`), at the sample values of its parameters, both signs?
/// Counted exactly for each.  It chooses between two antiderivatives of one
/// function, so samples of the parameters are enough.
fn no_root_on_side(arena: &mut Arena, e: ExprId, v: ExprId, side: i64) -> bool {
    let mut parameters = crate::base::walk::free_symbols(arena, e);
    parameters.retain(|&p| p != v);
    parameters.sort_by(|&a, &b| arena.canonical_cmp(a, b));
    parameters.dedup();
    if parameters.len() > FTC_PARAMETER_VALUES.len() {
        return false;
    }
    let signs: &[i64] = if parameters.is_empty() {
        &[1]
    } else {
        &[1, -1]
    };
    signs.iter().all(|&sign| {
        polynomial_at(arena, e, v, &parameters, sign).is_some_and(|p| {
            let bound = crate::poly::sturm::cauchy_bound(&p);
            let chain = crate::poly::sturm::SturmChain::new(&p);
            let zero = Q::zero();
            if side > 0 {
                chain.count_roots_in(&zero, &bound) == 0
            } else {
                // (`(−b, 0]`, without a root at 0)
                let at_zero = usize::from(p.eval(&zero).is_zero());
                chain.count_roots_in(&-bound, &zero) == at_zero
            }
        })
    })
}

/// `g` with every `ln(p(t))` whose argument is a negative number at
/// `t₀ = t(0)` (the image of `x = 0`, when that is a number) written
/// `ln(−p(t))`: the same derivative, and continuous where the path `t(x)`
/// passes `t₀`.  `analytic_logs` writes the `ln|t − 1|` of `∫ dt/(1 − t²)`
/// as `ln(t − 1)`, whose argument at `t = 0` is on the cut: for
/// `∫ dx/√(x² + a)` (`t = x/√(x² + a)`, `t(0) = 0`) the answer jumped by
/// `iπ` at `x = 0` for every non-real `a` and for real `a < 0` (where the
/// integrand is imaginary on `|x| < √−a`); on the real path of a real
/// integrand only a constant changes.
fn logs_off_the_cut_at(
    arena: &mut Arena,
    g: ExprId,
    t: ExprId,
    t_of_x: ExprId,
    var: ExprId,
) -> ExprId {
    let zero = arena.zero;
    let t0 = arena.subs_structural(t_of_x, var, zero);
    let t0 = crate::transforms::eval::eval(arena, t0);
    if arena.as_num(t0).is_none() {
        return g;
    }
    let mut out = g;
    for id in crate::base::walk::post_order_ids(arena, g) {
        let ExprNode::Ln(p) = *arena.node(id) else {
            continue;
        };
        if !crate::base::walk::contains(arena, p, t) {
            continue;
        }
        let at = arena.subs_structural(p, t, t0);
        let at = crate::transforms::eval::eval(arena, at);
        if arena.as_num(at).is_some_and(|v| v.is_negative()) {
            let minus_p = arena.neg(p);
            let flipped = arena.ln(minus_p);
            out = arena.subs_structural(out, id, flipped);
        }
    }
    out
}

/// `∫ f` with every `e^{k·atanh(u)}` (`k` rational) written
/// `(1 + u)^{k/2}·(1 − u)^{−k/2}`: `atanh u = ½·(ln(1 + u) − ln(1 − u))`
/// (DLMF 4.37.24; the principal branches symplex and SymPy evaluate, on
/// the cuts `|u| > 1` too), so the two agree as complex numbers.  The
/// rewritten integrand is algebraic — rational for an even `k` — and goes
/// through the whole pipeline (Rubi 7.3.6, and 7.4.2 with `acoth u =
/// atanh(1/u)`; Rubi's rules rewrite `e^{n·atanh(a·x)}` the same way).
pub(super) fn try_exp_atanh_rewrite(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    let mut rewritten = expr;
    for id in crate::base::walk::post_order_ids(arena, expr) {
        let ExprNode::Exp(arg) = *arena.node(id) else {
            continue;
        };
        if !contains_var(arena, arg, var_sym) {
            continue;
        }
        let (k, u) = match arena.node(arg).clone() {
            ExprNode::Atanh(u) => (Q::one(), u),
            ExprNode::Mul(fs) if fs.len() == 2 => {
                let (k, u) = match (arena.as_num(fs[0]), arena.node(fs[1])) {
                    (Some(k), ExprNode::Atanh(u)) => (k.clone(), *u),
                    _ => continue,
                };
                (k, u)
            }
            _ => continue,
        };
        let half_k = arena.num_ratio(&k / Q::from_integer(2.into()));
        let neg_half_k = arena.num_ratio(-&k / Q::from_integer(2.into()));
        let one = arena.one;
        let one_plus = arena.add(&[one, u]);
        let one_minus = arena.sub(one, u);
        let p1 = arena.pow(one_plus, half_k);
        let p2 = arena.pow(one_minus, neg_half_k);
        let repl = arena.mul(&[p1, p2]);
        rewritten = arena.subs_structural(rewritten, id, repl);
    }
    if rewritten == expr {
        return None;
    }
    let rewritten = crate::transforms::eval::eval(arena, rewritten);
    let res = integrate_nested(arena, rewritten, var)?;
    if candidate_rejected(arena, expr, res, var, var_sym) {
        tracing::debug!("integrate: rejecting unverified e^(k·atanh u) closed form");
        return None;
    }
    Some(res)
}

/// Rewrite `sinh`/`cosh`/`tanh` in terms of `exp` and retry (e.g.
/// `1/cosh x = 2e^x/(e^{2x}+1)` → `2 atan(e^x)`).
pub(super) fn try_hyperbolic_to_exp(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    var_sym: SymbolId,
) -> Option<ExprId> {
    let order = crate::base::walk::post_order_ids(arena, expr);
    let has_hyp = order.iter().any(|&id| {
        matches!(
            arena.node(id),
            ExprNode::Sinh(_) | ExprNode::Cosh(_) | ExprNode::Tanh(_)
        ) && contains_var(arena, id, var_sym)
    });
    if !has_hyp {
        return None;
    }
    let rewritten = arena.rewrite_as_exp_expr(expr);
    if rewritten == expr {
        return None;
    }
    let rewritten = crate::transforms::eval::eval(arena, rewritten);
    try_exp_rational_substitution(arena, rewritten, var, var_sym).or_else(|| {
        let r = try_exp_linear_substitution(arena, rewritten, var, var_sym)?;
        (!candidate_rejected(arena, expr, r, var, var_sym)).then_some(r)
    })
}
