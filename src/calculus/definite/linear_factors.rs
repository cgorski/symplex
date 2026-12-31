//! Rational integrands with linear denominators whose parameters have a
//! declared sign (part of [`definite`](super)).
//!
//! `∫ N(x)/∏ Lᵢ(x)^{nᵢ} dx` with `Lᵢ = pᵢ·x + qᵢ`, the `pᵢ`, `qᵢ`, the ends
//! and the coefficients of `N` polynomials over ℚ in the parameters (and in
//! other `x`-free subexpressions, `π` or `√a`, each taken as one more
//! indeterminate).
//!
//! **No zero, before asking where it is.**  The breakpoint analysis solves
//! `Lᵢ = 0` and places `−qᵢ/pᵢ` relative to the interval.  For
//! `a·x + b·(1 − x)` on `[0, 1]` that is `−b/(a − b)`, and the declared signs
//! of `a` and `b` do not give the sign of `a − b`.  They do give those of the
//! two end values `b` and `a`: on the segment between the ends `Lᵢ` is a
//! convex combination of them, so two end values of one strict sign leave
//! no zero there, whatever `pᵢ` is (0 included) and in whatever order the
//! ends are.  At an infinite end the sign of the slope takes the place of
//! the value's.
//!
//! **A value for every admissible parameter.**  An antiderivative divides by
//! `pᵢ` and by the minors `rᵢⱼ = qᵢpⱼ − pᵢqⱼ`, which may be 0 (`a = b`).  Here
//! the integral is computed as a rational function plus logarithms, over
//! ℚ(parameters), and the common factors are divided out: the integral is
//! analytic in the parameters where no `Lᵢ` meets 0, so a minor that is not
//! needed cancels exactly (`∫₀¹ dx/(ax + b(1 − x))² = 1/(ab)`).  One that
//! stays in a denominator (`ln(a/b)/(a − b)`) and is not proved nonzero
//! makes a `Piecewise`, whose other branches are the integrals with the two
//! factors proportional.  Nothing is left out: the last branch is `True`.
//!
//! **Homogeneous coordinates.**  With `x = X/Z` the form `N dx/∏ Lᵢ^{nᵢ}`
//! becomes `N(X, Z)·(Z dX − X dZ)/∏ (pᵢX + qᵢZ)^{nᵢ}`, `N` homogeneous of
//! degree `Σnᵢ − 2`: a finite and an infinite end are treated alike, and a
//! numerator of a higher degree is the case with the further factor `Z`.
//!
//! A single quadratic denominator is in
//! [`quadratic_factor`](super::quadratic_factor).

use std::collections::BTreeMap;

use super::*;
use crate::num::{Integer, Rational};
use crate::poly::factor_zassenhaus::factor_multivariate_many;
use crate::poly::multipoly::{GrevLex, MultiPoly};
use crate::poly::paramfield::factored_expr;
use crate::poly::polybridge::{fraction_parts, multipoly_to_expr};

/// A polynomial in the parameters and `x` (the last variable).
pub(super) type MPoly = MultiPoly<GrevLex>;

/// `apart[i][j]`: the factors `i` and `j` are known not to be proportional.
type Apart = Vec<Vec<bool>>;

/// Largest sum of the exponents of the denominator, and largest degree of
/// the numerator: the value is a sum of about that many terms per factor,
/// and each has a power of a minor of that size in it.  Beyond it the
/// integral stays unevaluated.
const MAX_ORDER: u32 = 24;

/// Most terms of a polynomial met on the way (seven parameters and total
/// degree 8 have 6,435 monomials).  Between two parameters, two factors to
/// the power 9 stay below it and take 0.2 s, three to the power 4 do not.
/// Beyond it the integral stays unevaluated.
const MAX_TERMS: usize = 6_000;

/// Most products of terms in one multiplication: `MAX_TERMS` by 100.
const MAX_PRODUCT: usize = 600_000;

/// Most terms of a numerator that is written in factors: the factorization
/// of a dense one of 160 terms in four parameters took 20 s, and one that
/// long is seldom reducible.
const MAX_FACTORED_TERMS: usize = 24;

/// Most different factors of the denominator, the form `Z` included: each
/// pair that may be proportional is a branch, with branches of its own.
const MAX_FACTORS: usize = 4;

/// Most lines tried by [`line_substituted`]: each takes two integrals.
const MAX_LINES_TRIED: usize = 2;

/// Most indeterminates: what the factorization takes, `x` included.
const MAX_INDETERMINATES: usize = 15;

/// Most summands of an integrand taken one by one.
const MAX_SUMMANDS: usize = 16;

/// The linear form `p·X + q·Z` to the power `−n`, and its values at the two
/// ends of the range.
#[derive(Clone, Debug)]
struct Linear {
    p: MPoly,
    q: MPoly,
    lower: MPoly,
    upper: MPoly,
    n: u32,
}

/// The range in homogeneous coordinates `(X, Z)`: `(c, 1)` for a finite end
/// `c`, `(1, 0)` for `+∞`, `(−1, 0)` for `−∞`.
#[derive(Clone, Debug)]
pub(super) struct Ends {
    pub(super) x: [MPoly; 2],
    pub(super) z: [MPoly; 2],
}

/// A factor of the value: `numer` over end values to their powers.
#[derive(Clone, Debug)]
struct Scale {
    numer: MPoly,
    denom: Vec<(MPoly, u32)>,
}

/// The integrand's numerator and the range.
struct Form {
    /// The parameters in the order of their names, then `x`.
    vars: Vec<ExprId>,
    ends: Ends,
    /// `X₁Z₀ − X₀Z₁`: the length of a finite range, 1 for an infinite one.
    width: MPoly,
    numer: MPoly,
}

/// A linear factor of the denominator, to the power `−n`; `sloped`: its slope
/// is known (or assumed, in a branch) to be nonzero.
#[derive(Clone, Debug)]
struct Line {
    line: MPoly,
    n: u32,
    sloped: bool,
}

/// What the branches with the same lines share.
struct Job<'a> {
    form: &'a Form,
    /// `N`: the coefficient of `X^k·Z^{D−k}` at index `k`, `D + 1` of them.
    numer: Vec<MPoly>,
}

/// A fraction whose denominator is a product of powers of the bases of a
/// [`Table`].
#[derive(Clone, Debug)]
struct Frac {
    numer: MPoly,
    powers: Vec<u32>,
}

/// The factors a denominator is made of: the minors of the pairs of
/// `factors`, then the lower and the upper end value of each.
struct Table {
    pairs: Vec<(usize, usize)>,
    bases: Vec<MPoly>,
    factors: usize,
}

/// A denominator after the common factors were divided out: what is left of
/// the base `source` of the [`Table`] (`None`: an end value from a merged
/// factor), to a power.
type Denominator = Vec<(Option<usize>, MPoly, u32)>;

/// One branch: a value, and the minors (their factors not proved nonzero)
/// that must be nonzero or zero for it.
struct Case {
    value: ExprId,
    nonzero: Vec<Vec<MPoly>>,
    zero: Vec<Vec<MPoly>>,
}

/// `∫ₐᵇ f dx` for a rational `f` with linear denominators that the declared
/// signs of the parameters keep away from 0 on the range, as a value for
/// every admissible value of the parameters (see the module doc); `None`
/// when `f` is not of that form, a sign is not proved, the integral does not
/// converge at an infinite end, or a bound of this file is hit.  A sum is
/// integrated term by term when each term is of that form or is integrated
/// on its own.
///
/// Up to 0.60 `∫₀¹ dx/(ax + b(1 − x))²` was refused for `a, b > 0` ("cannot
/// decide whether the singular point −b/(a − b) lies inside the interval").
pub(super) fn linear_factor_integral(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    a: ExprId,
    b: ExprId,
    depth: usize,
) -> Option<ExprId> {
    let terms = match arena.node(f) {
        ExprNode::Add(children) => children.to_vec(),
        _ => vec![f],
    };
    if terms.len() > MAX_SUMMANDS {
        return None;
    }
    let several = terms.len() > 1;
    let mut parts = Vec::with_capacity(terms.len());
    let mut rational = false;
    for t in terms {
        let product = product_integral(arena, t, x, a, b)
            .or_else(|| quadratic_factor_integral(arena, t, x, a, b, depth));
        parts.push(match product {
            Some(v) => {
                rational = rational || walk::contains(arena, t, x);
                v
            }
            // Another kind of term, integrable on its own.
            None if several => integrate_range(arena, t, x, a, b, depth + 1).ok()?,
            None => return None,
        });
    }
    if !rational {
        return None;
    }
    let s = arena.add(&parts);
    Some(safe_eval(arena, s))
}

/// `∫ₐᵇ f dx` over a finite range for an `f` with a function or a power of a
/// line `L = p·x + q` with parameters: with `y = L`
///
/// ```text
/// ∫ₐᵇ f dx = (1/p)·∫_{L(a)}^{L(b)} f((y − q)/p) dy   for p ≠ 0,
/// ∫ₐᵇ f|_{L = L(a)} dx                               for p = 0
/// ```
///
/// (the second only when `p ≠ 0` is not proved), for real `L(a)` and `L(b)`.
/// The singular points of the first integrand are at places in `y` that do
/// not depend on `p` (`ln y` at 0), and the declared signs of `L(a)` and
/// `L(b)` place them (`y = −L` for two negative end values).  `None` when
/// one of the two integrals is refused, or is divided by something else
/// that may be 0.  Not for the integrals this one leads to (`depth` above
/// 1): four integrals at most.  Up to 0.60 `∫₀¹ ln(ax + b(1 − x)) dx` was refused for `a, b > 0`, as the
/// rational case was.
pub(super) fn line_substituted(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    a: ExprId,
    b: ExprId,
    depth: usize,
) -> Option<ExprId> {
    if depth > 1 || is_infinite(arena, a) || is_infinite(arena, b) {
        return None;
    }
    let mut arguments: Vec<ExprId> = Vec::new();
    for id in walk::post_order_ids(arena, f) {
        if is_polynomial_node(arena, id) || !walk::contains(arena, id, x) {
            continue;
        }
        match arena.node(id) {
            ExprNode::Pow(base, _) => arguments.push(*base),
            node => node.for_each_child(|c| arguments.push(c)),
        }
    }
    let mut tried = 0;
    for l in arguments {
        if l == x || !walk::contains(arena, l, x) {
            continue;
        }
        let Some(LinearCoeffs { slope, intercept }) =
            calculus_util::linear_coeffs_exact(arena, l, x)
        else {
            continue;
        };
        if walk::free_symbols(arena, slope).is_empty()
            && walk::free_symbols(arena, intercept).is_empty()
        {
            continue;
        }
        tried += 1;
        if tried > MAX_LINES_TRIED {
            return None;
        }
        let at = |arena: &mut Arena, e: ExprId| {
            let v = subs::subs(arena, l, x, e);
            let v = expand::expand(arena, v);
            safe_eval(arena, v)
        };
        let (from, to) = (at(arena, a), at(arena, b));
        // Then `L` is real along the range.  Off the real axis its path may
        // cross a branch cut, which the integral in `y` does not see.
        if !is_real(arena, from) || !is_real(arena, to) {
            continue;
        }
        let negative = sign_of(arena, from) == Some(Ordering::Less)
            && sign_of(arena, to) == Some(Ordering::Less);
        // `y = σ·L`.
        let y = fresh_symbol(arena, "line", depth);
        let (line, from_y, to_y, slope_y) = if negative {
            (
                arena.neg(y),
                arena.neg(from),
                arena.neg(to),
                arena.neg(slope),
            )
        } else {
            (y, from, to, slope)
        };
        let (from_y, to_y) = (safe_eval(arena, from_y), safe_eval(arena, to_y));
        let g = subs::subs(arena, f, l, line);
        let shifted = arena.sub(line, intercept);
        let back = arena.div(shifted, slope);
        let g = subs::subs(arena, g, x, back);
        let sloped = integrate_range(arena, g, y, from_y, to_y, depth + 2);
        let Ok(sloped) = sloped else { continue };
        let sloped = arena.div(sloped, slope_y);
        let sloped = safe_eval(arena, sloped);
        if walk::contains(arena, sloped, y) || walk::has_unevaluated(arena, sloped) {
            continue;
        }
        let value = if is_nonzero(arena, slope) {
            sloped
        } else {
            let level = subs::subs(arena, f, l, from);
            let Ok(level) = integrate_range(arena, level, x, a, b, depth + 2) else {
                continue;
            };
            if walk::has_unevaluated(arena, level) {
                continue;
            }
            let vars = variables(arena, &[slope], &[None, None], x)?;
            let p = read_poly(arena, slope, &vars)?;
            let case = Case {
                value: sloped,
                nonzero: vec![undecided_factors(arena, &p, &vars)?],
                zero: Vec::new(),
            };
            let condition = case_condition(arena, &case, &vars);
            let always = arena.bool_true();
            arena.piecewise(&[(sloped, condition), (level, always)])
        };
        if !divided_by_open(arena, value, x) {
            return Some(value);
        }
    }
    None
}

/// Is the closed form `value` of `∫ f dx` divided by something that is not
/// shown to be nonzero for every admissible value of the parameters (or has
/// it a logarithm of such a value)?  A factor `c·s − v` is no concern in a
/// `Piecewise` branch with the condition `s ≠ v/c`.  Asked only for an `f`
/// with parameters and a denominator in `x`, as [`linear_factor_integral`]
/// takes them.  Up to 0.60 `∫_c^∞ dx/((gx + h)³(bx/3 + h/3)³)` for positive
/// parameters came out divided by `(b − g)⁵`, `nan` at `b = g`.
pub(super) fn has_open_denominator(arena: &mut Arena, f: ExprId, x: ExprId, value: ExprId) -> bool {
    let terms = match arena.node(f) {
        ExprNode::Add(children) => children.to_vec(),
        _ => vec![f],
    };
    !walk::free_symbols(arena, value).is_empty()
        && walk::free_symbols(arena, f).iter().any(|&s| s != x)
        && terms.iter().any(|&t| has_rational_pole_factor(arena, t, x))
        && divided_by_open(arena, value, x)
}

/// [`has_open_denominator`] for any integrand.
fn divided_by_open(arena: &mut Arena, value: ExprId, x: ExprId) -> bool {
    // A subexpression with the conditions of the branches it stands in.
    let mut stack: Vec<(ExprId, Vec<(ExprId, ExprId)>)> = vec![(value, Vec::new())];
    let mut seen: FxHashSet<(ExprId, Vec<(ExprId, ExprId)>)> = FxHashSet::default();
    while let Some((id, excluded)) = stack.pop() {
        if !seen.insert((id, excluded.clone())) {
            continue;
        }
        let base = match arena.node(id).clone() {
            ExprNode::Piecewise(pairs) => {
                for (v, condition) in pairs {
                    let mut inside = excluded.clone();
                    let conjuncts = match arena.node(condition) {
                        ExprNode::And(children) => children.to_vec(),
                        _ => vec![condition],
                    };
                    inside.extend(conjuncts.into_iter().filter_map(|c| match *arena.node(c) {
                        ExprNode::Ne(l, r) => Some((l, r)),
                        _ => None,
                    }));
                    stack.push((v, inside));
                }
                continue;
            }
            ExprNode::Pow(base, e) if arena.as_num(e).is_some_and(Rational::is_negative) => base,
            ExprNode::Ln(argument) => argument,
            node => {
                node.for_each_child(|c| stack.push((c, excluded.clone())));
                continue;
            }
        };
        if !walk::free_symbols(arena, base).is_empty()
            && !is_nonzero(arena, base)
            && !excluded_zeros(arena, base, &excluded, x)
        {
            return true;
        }
        stack.push((base, excluded));
    }
    false
}

/// Is every zero of `base` excluded by one of the conditions `l ≠ r`: does each
/// of its factors not proved nonzero divide the numerator of `l − r`, whose
/// denominator is proved nonzero (or the numerator is where the denominator
/// is 0: `h ≠ −a²/(a − b)` for `a² + h(a − b)`)?
fn excluded_zeros(
    arena: &mut Arena,
    base: ExprId,
    excluded: &[(ExprId, ExprId)],
    x: ExprId,
) -> bool {
    let mut sides: Vec<ExprId> = Vec::with_capacity(excluded.len());
    for &(l, r) in excluded {
        let difference = arena.sub(l, r);
        let (n, d) = fraction_parts(arena, difference);
        let (rn, _) = fraction_parts(arena, r);
        if walk::free_symbols(arena, d).is_empty() || is_nonzero(arena, d) || is_nonzero(arena, rn)
        {
            sides.push(n);
        }
    }
    let all: Vec<ExprId> = sides.iter().copied().chain([base]).collect();
    let Some(vars) = variables(arena, &all, &[None, None], x) else {
        return false;
    };
    let Some(factors) = read_poly(arena, base, &vars)
        .filter(|p| p.num_terms() <= MAX_FACTORED_TERMS)
        .and_then(|p| undecided_factors(arena, &p, &vars))
    else {
        return false;
    };
    let sides: Vec<MPoly> = sides
        .into_iter()
        .filter_map(|n| read_poly(arena, n, &vars))
        .filter(|p| !p.is_zero())
        .collect();
    factors
        .iter()
        .all(|g| sides.iter().any(|p| p.div_exact(g).is_some()))
}

/// Is `e ≠ 0` proved, by its sign or by the declared property?
fn is_nonzero(arena: &mut Arena, e: ExprId) -> bool {
    match sign_of(arena, e) {
        Some(s) => s != Ordering::Equal,
        None => {
            let mut cache = AssumptionCache::new();
            Truth::from(cache.query(arena, e, Props::NONZERO)).is_true()
        }
    }
}

/// The [`variables`] of `dependent` and of the range from `a` to `b`, and the
/// range; `None` for one that is infinite at both ends.
pub(super) fn variables_and_ends(
    arena: &mut Arena,
    dependent: &[ExprId],
    x: ExprId,
    a: ExprId,
    b: ExprId,
) -> Option<(Vec<ExprId>, Ends)> {
    let ends = [
        real_infinity(arena, a).is_none().then_some(a),
        real_infinity(arena, b).is_none().then_some(b),
    ];
    let vars = variables(arena, dependent, &ends, x)?;
    let nv = vars.len();
    let ends = match ends {
        [Some(a), Some(b)] => Ends {
            x: [read_poly(arena, a, &vars)?, read_poly(arena, b, &vars)?],
            z: [MPoly::from_int(nv, 1), MPoly::from_int(nv, 1)],
        },
        [Some(a), None] if real_infinity(arena, b) == Some(Sign::Positive) => Ends {
            x: [read_poly(arena, a, &vars)?, MPoly::from_int(nv, 1)],
            z: [MPoly::from_int(nv, 1), MPoly::zero(nv)],
        },
        [None, Some(b)] if real_infinity(arena, a) == Some(Sign::Negative) => Ends {
            x: [MPoly::from_int(nv, -1), read_poly(arena, b, &vars)?],
            z: [MPoly::zero(nv), MPoly::from_int(nv, 1)],
        },
        _ => return None,
    };
    Some((vars, ends))
}

/// [`linear_factor_integral`] of one product.
fn product_integral(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    a: ExprId,
    b: ExprId,
) -> Option<ExprId> {
    let (mut coeff, dependent) = factorize(arena, f, x, Span { lo: a, hi: b });
    let (vars, ends) = variables_and_ends(arena, &dependent, x, a, b)?;
    let nv = vars.len();
    let xi = nv.checked_sub(1)?;

    // ── The numerator and the linear factors ────────────────────────
    let mut numer = MPoly::from_int(nv, 1);
    let mut lines: Vec<(MPoly, u32)> = Vec::new();
    for d in dependent {
        let power = match *arena.node(d) {
            ExprNode::Pow(base, e) => arena
                .as_num(e)
                .filter(|r| r.is_integer() && r.is_negative())
                .map(|r| (-r.trunc()).to_u32())
                .map(|n| (base, n)),
            _ => None,
        };
        let Some((base, n)) = power else {
            let p = read_poly(arena, d, &vars)?;
            numer = times(&numer, &p)?;
            continue;
        };
        let n = n.filter(|&n| n <= MAX_ORDER)?;
        let base = read_poly(arena, base, &vars)?;
        if base.degree_in(xi) == 1 {
            lines.push((base, n));
            continue;
        }
        // `a²x² + 2abx + b²`, `a·x² + b·x`: a product of linear factors.
        let (content, factors) = factor_multivariate_many(&base)?;
        let mut constant = MPoly::constant(nv, content);
        for (g, m) in factors {
            match g.degree_in(xi) {
                0 => constant = times(&constant, &power_of(&g, m)?)?,
                1 => lines.push((g, m.checked_mul(n)?)),
                _ => return None,
            }
        }
        let constant = multipoly_to_expr(arena, &constant, &vars);
        let e = arena.int(-i64::from(n));
        coeff.push(arena.pow(constant, e));
    }

    let form = Form {
        width: times(&ends.x[1], &ends.z[0])?.try_sub(&times(&ends.x[0], &ends.z[1])?)?,
        numer,
        vars,
        ends,
    };
    let scale = Scale {
        numer: MPoly::from_int(nv, 1),
        denom: Vec::new(),
    };
    let lines: Vec<Line> = lines
        .into_iter()
        .map(|(line, n)| Line {
            line,
            n,
            sloped: false,
        })
        .collect();
    let cases = line_cases(arena, &form, &lines, &scale)?;
    let last = cases.len().checked_sub(1)?;
    let mut branches: Vec<(ExprId, ExprId)> = Vec::with_capacity(cases.len());
    for (k, case) in cases.into_iter().enumerate() {
        let value = with_coeff(arena, &coeff, case.value);
        let condition = if k == last {
            arena.bool_true()
        } else {
            case_condition(arena, &case, &form.vars)
        };
        branches.push((value, condition));
    }
    match branches.as_slice() {
        [(value, _)] => Some(*value),
        _ => Some(arena.piecewise(&branches)),
    }
}

/// The branches of the integral of `form.numer/∏ lines` times `scale`, once
/// every line is shown to have no zero on the range; first match first, the
/// last one for all remaining parameter values.
///
/// At an infinite end a slope that is only known to be `≥ 0` (for a positive
/// value at the finite end) leaves no zero either, but makes the line a
/// constant where it is 0: two groups of branches, `p ≠ 0` and then `p = 0`
/// without that line (whose integral must converge as well).
fn line_cases(arena: &mut Arena, form: &Form, lines: &[Line], scale: &Scale) -> Option<Vec<Case>> {
    let xi = form.vars.len().checked_sub(1)?;
    let mut factors: Vec<Linear> = Vec::with_capacity(lines.len() + 1);
    for (k, l) in lines.iter().enumerate() {
        let line = Linear::new(
            l.line.coeff_in(xi, 1),
            l.line.coeff_in(xi, 0),
            l.n,
            &form.ends,
        )?;
        let infinite = form.ends.z.iter().position(MPoly::is_zero);
        let (near, far) = if infinite == Some(0) { (1, 0) } else { (0, 1) };
        let sign = line.sign_at(arena, near, form);
        if sign != SignSet::POSITIVE && sign != SignSet::NEGATIVE {
            return None;
        }
        let far_sign = line.sign_at(arena, far, form);
        let weakly = far_sign.is_subset(sign.union(SignSet::ZERO));
        if !weakly && !l.sloped {
            return None;
        }
        if l.sloped || far_sign == sign {
            factors.push(line);
            continue;
        }
        infinite?;
        let slope = undecided_factors(arena, line.at(far), &form.vars)?;
        let mut sloped = lines.to_vec();
        sloped[k].sloped = true;
        let mut out = line_cases(arena, form, &sloped, scale)?;
        for case in &mut out {
            case.nonzero.insert(0, slope.clone());
        }
        let mut constant = scale.clone();
        constant.denom.push((line.at(near).clone(), l.n));
        let mut rest = lines.to_vec();
        rest.remove(k);
        for mut case in line_cases(arena, form, &rest, &constant)? {
            case.zero.insert(0, slope.clone());
            out.push(case);
        }
        return Some(out);
    }

    // ── The degree of the homogeneous form ──────────────────────────
    let nv = form.vars.len();
    let degree = form.numer.degree_in(xi);
    let order = factors
        .iter()
        .try_fold(0u32, |s, l| s.checked_add(l.n))
        .filter(|&s| s <= MAX_ORDER && degree <= MAX_ORDER)?;
    let missing = (degree + 2).saturating_sub(order);
    if missing > 0 {
        if form.ends.z.iter().any(MPoly::is_zero) {
            // Not integrable at the infinite end, unless leading
            // coefficients vanish.
            return None;
        }
        let one = MPoly::from_int(nv, 1);
        factors.push(Linear::new(MPoly::zero(nv), one, missing, &form.ends)?);
    }
    if factors.len() > MAX_FACTORS {
        return None;
    }
    let top = order + missing - 2;
    let numer: Vec<MPoly> = (0..=top).map(|k| form.numer.coeff_in(xi, k)).collect();
    let apart = vec![vec![false; factors.len()]; factors.len()];
    cases_of(arena, &Job { form, numer }, &factors, &apart, scale)
}

/// Does the reader of polynomials look inside this node (and not take it, when
/// free of `x`, as one indeterminate)?
fn is_polynomial_node(arena: &Arena, id: ExprId) -> bool {
    match *arena.node(id) {
        ExprNode::Num(_) | ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Neg(_) => true,
        ExprNode::Pow(_, e) => arena
            .as_num(e)
            .is_some_and(|r| r.is_integer() && r.is_positive()),
        _ => false,
    }
}

/// The indeterminates of `dependent` and of the finite `ends`, in the order
/// of their names, then `x`: the symbols, and the other `x`-free
/// subexpressions that are no sum, product or natural power.  (The minors
/// decided to be nonzero or not are decided as expressions, so a relation
/// between two of them only costs a branch.)
fn variables(
    arena: &Arena,
    dependent: &[ExprId],
    ends: &[Option<ExprId>; 2],
    x: ExprId,
) -> Option<Vec<ExprId>> {
    let mut named: BTreeMap<(bool, String), ExprId> = BTreeMap::new();
    let mut stack: Vec<ExprId> = Vec::new();
    for &d in dependent {
        // The bases of the denominator.
        match *arena.node(d) {
            ExprNode::Pow(base, e) if arena.as_num(e).is_some() => stack.push(base),
            _ => stack.push(d),
        }
    }
    stack.extend(ends.iter().flatten());
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if id == x || !seen.insert(id) {
            continue;
        }
        if is_polynomial_node(arena, id) {
            match *arena.node(id) {
                ExprNode::Pow(base, _) => stack.push(base),
                ref node => node.for_each_child(|c| stack.push(c)),
            }
            continue;
        }
        if walk::contains(arena, id, x)
            || has_bad_atom(arena, id)
            || walk::has_unevaluated(arena, id)
        {
            return None;
        }
        let symbol = matches!(arena.node(id), ExprNode::Symbol(_));
        named.insert((!symbol, arena.display(id).to_string()), id);
    }
    if named.len() > MAX_INDETERMINATES {
        return None;
    }
    let mut vars: Vec<ExprId> = named.into_values().collect();
    vars.push(x);
    Some(vars)
}

/// `expr` as a polynomial in `vars` ([`variables`]), within the bounds of
/// this file.
pub(super) fn read_poly(arena: &Arena, expr: ExprId, vars: &[ExprId]) -> Option<MPoly> {
    let nv = vars.len();
    let mut done: FxHashMap<ExprId, MPoly> = FxHashMap::default();
    // (node, children already pushed?)
    let mut stack = vec![(expr, false)];
    while let Some((id, ready)) = stack.pop() {
        if done.contains_key(&id) {
            continue;
        }
        if let Some(k) = vars.iter().position(|&v| v == id) {
            done.insert(id, MPoly::var(nv, k));
            continue;
        }
        if !is_polynomial_node(arena, id) {
            return None;
        }
        let node = arena.node(id);
        if !ready {
            stack.push((id, true));
            match *node {
                ExprNode::Pow(base, _) => stack.push((base, false)),
                _ => node.for_each_child(|c| stack.push((c, false))),
            }
            continue;
        }
        let p = match node {
            ExprNode::Num(_) => MPoly::constant(nv, arena.as_num(id)?.clone()),
            ExprNode::Neg(inner) => done.get(inner)?.neg(),
            ExprNode::Pow(base, e) => {
                let n = arena.as_num(*e)?.trunc().to_u32()?;
                power_of(done.get(base)?, Some(n).filter(|&n| n <= MAX_ORDER)?)?
            }
            ExprNode::Add(children) => {
                let mut acc = MPoly::zero(nv);
                for c in children.iter() {
                    acc = acc.try_add(done.get(c)?)?;
                }
                acc
            }
            ExprNode::Mul(children) => {
                let mut acc = MPoly::from_int(nv, 1);
                for c in children.iter() {
                    acc = times(&acc, done.get(c)?)?;
                }
                acc
            }
            _ => return None,
        };
        done.insert(id, p);
    }
    done.remove(&expr)
}

impl Linear {
    /// `(p·X + q·Z)^(−n)` with its values at the ends.
    fn new(p: MPoly, q: MPoly, n: u32, ends: &Ends) -> Option<Self> {
        let at = |k: usize| times(&p, &ends.x[k])?.try_add(&times(&q, &ends.z[k])?);
        Some(Linear {
            lower: at(0)?,
            upper: at(1)?,
            p,
            q,
            n,
        })
    }

    /// The value at the lower (0) or the upper end (1).
    fn at(&self, end: usize) -> &MPoly {
        if end == 0 { &self.lower } else { &self.upper }
    }

    /// The proved sign at the lower (0) or the upper end (1): of the value
    /// multiplied out, or of `p·X + q·Z` from the signs of its parts (`c·(a −
    /// b)² + a` for `a > 0`, `c ≥ 0`).
    fn sign_at(&self, arena: &mut Arena, end: usize, form: &Form) -> SignSet {
        let direct = sign_of_poly(arena, self.at(end), &form.vars);
        if direct.is_single() {
            return direct;
        }
        let [p, q, x, z] = [&self.p, &self.q, &form.ends.x[end], &form.ends.z[end]]
            .map(|e| sign_of_poly(arena, e, &form.vars));
        direct.intersect(p.mul(x).add(q.mul(z)))
    }

    /// Is it the form `Z` (a numerator of high degree)?
    fn is_z(&self) -> bool {
        self.p.is_zero() && self.q.as_constant().is_some()
    }

    /// `rᵢⱼ = qᵢpⱼ − pᵢqⱼ`, 0 exactly when the two forms are proportional.
    fn minor(&self, other: &Self) -> Option<MPoly> {
        times(&self.q, &other.p)?.try_sub(&times(&self.p, &other.q)?)
    }
}

/// `a·b` within the bounds of this file.
pub(super) fn times(a: &MPoly, b: &MPoly) -> Option<MPoly> {
    if a.num_terms().checked_mul(b.num_terms())? > MAX_PRODUCT {
        return None;
    }
    a.try_mul(b).filter(|p| p.num_terms() <= MAX_TERMS)
}

/// `a^n` within the bounds of this file.
pub(super) fn power_of(a: &MPoly, n: u32) -> Option<MPoly> {
    let mut out = MPoly::from_int(a.num_vars(), 1);
    for _ in 0..n {
        out = times(&out, a)?;
    }
    Some(out)
}

/// The proved sign of a polynomial in the parameters, read off its expanded
/// or its factored form: one of the three signs, `≥ 0`, `≤ 0`, or unknown.
pub(super) fn sign_of_poly(arena: &mut Arena, p: &MPoly, vars: &[ExprId]) -> SignSet {
    let expanded = multipoly_to_expr(arena, p, vars);
    let factored = factored_expr(arena, p, vars);
    let forms = [expanded, factored];
    for e in forms {
        if let Some(s) = sign_of(arena, e) {
            return SignSet::from_ordering(s);
        }
    }
    let mut cache = AssumptionCache::new();
    let mut signs = SignSet::UNKNOWN;
    for e in forms {
        for (property, set) in [
            (Props::NONNEGATIVE, SignSet::NONNEGATIVE),
            (Props::NONPOSITIVE, SignSet::NONPOSITIVE),
        ] {
            if Truth::from(cache.query(arena, e, property)).is_true() {
                signs = signs.intersect(set);
            }
        }
    }
    signs
}

/// The irreducible factors of `p` that are not proved nonzero: empty when
/// `p ≠ 0` for every admissible value.  `None` when one is 0 for all of them,
/// by a relation between the indeterminates (`√2·√2 − 2`).
pub(super) fn undecided_factors(
    arena: &mut Arena,
    p: &MPoly,
    vars: &[ExprId],
) -> Option<Vec<MPoly>> {
    let factors: Vec<MPoly> = match factor_multivariate_many(p) {
        Some((_, factors)) => factors.into_iter().map(|(g, _)| g).collect(),
        None => vec![p.clone()],
    };
    let mut out = Vec::new();
    for g in factors {
        if g.as_constant().is_some_and(|c| !c.is_zero()) {
            continue;
        }
        let e = multipoly_to_expr(arena, &g, vars);
        if is_nonzero(arena, e) {
            continue;
        }
        if sign_of(arena, e) == Some(Ordering::Equal) {
            return None;
        }
        out.push(g);
    }
    Some(out)
}

/// The branches of `∫ N/∏ Lᵢ^{nᵢ}` times `scale` (a numerator, and end
/// values with their powers as denominator), first match first, the last one
/// for all remaining parameter values.  `apart[i][j]`: the factors `i` and
/// `j` are known not to be proportional.
fn cases_of(
    arena: &mut Arena,
    job: &Job<'_>,
    factors: &[Linear],
    apart: &Apart,
    scale: &Scale,
) -> Option<Vec<Case>> {
    let table = Table::new(factors)?;
    // Proportional for all parameter values: one factor.
    for (k, &(i, j)) in table.pairs.iter().enumerate() {
        if table.bases[k].is_zero() {
            let (factors, apart, scale) = merged(factors, apart, scale, i, j)?;
            return cases_of(arena, job, &factors, &apart, &scale);
        }
    }

    let (value, used) = generic_value(arena, job, factors, &table, scale)?;
    let mut open: Vec<((usize, usize), Vec<MPoly>)> = Vec::new();
    for k in used {
        let (i, j) = table.pairs[k];
        if apart[i][j] {
            continue;
        }
        let undecided = undecided_factors(arena, &table.bases[k], &job.form.vars)?;
        if !undecided.is_empty() {
            open.push(((i, j), undecided));
        }
    }
    let mut out = vec![Case {
        value,
        nonzero: open.iter().map(|(_, r)| r.clone()).collect(),
        zero: Vec::new(),
    }];
    // The minors proved nonzero hold in the other branches too.
    let mut apart = apart.clone();
    for (k, &(i, j)) in table.pairs.iter().enumerate() {
        if !apart[i][j] && undecided_factors(arena, &table.bases[k], &job.form.vars)?.is_empty() {
            apart[i][j] = true;
            apart[j][i] = true;
        }
    }
    for ((i, j), minor) in open {
        let (factors, below, scale) = merged(factors, &apart, scale, i, j)?;
        for mut case in cases_of(arena, job, &factors, &below, &scale)? {
            case.zero.insert(0, minor.clone());
            out.push(case);
        }
        // Where this minor is 0 the branches so far apply.
        apart[i][j] = true;
        apart[j][i] = true;
    }
    Some(out)
}

/// The factors with `i` and `j` proportional, as one: `Lⱼ = (cⱼ/cᵢ)·Lᵢ` with
/// their values `cᵢ`, `cⱼ` at one end, a factor `(cᵢ/cⱼ)^{nⱼ}` of `scale`.
/// The form `Z` is kept, otherwise the first of the two.
fn merged(
    factors: &[Linear],
    apart: &Apart,
    scale: &Scale,
    i: usize,
    j: usize,
) -> Option<(Vec<Linear>, Apart, Scale)> {
    let (keep, drop) = if factors[j].is_z() { (j, i) } else { (i, j) };
    let (kept, dropped) = (&factors[keep], &factors[drop]);
    // Either end will do: the one with the shorter values.
    let lower = kept.lower.num_terms() + dropped.lower.num_terms();
    let upper = kept.upper.num_terms() + dropped.upper.num_terms();
    let (above, below) = if upper < lower {
        (&kept.upper, &dropped.upper)
    } else {
        (&kept.lower, &dropped.lower)
    };
    let mut scale = scale.clone();
    scale.numer = times(&scale.numer, &power_of(above, dropped.n)?)?;
    scale.denom.push((below.clone(), dropped.n));

    let mut out: Vec<Linear> = factors.to_vec();
    out[keep].n = out[keep].n.checked_add(dropped.n)?;
    out.remove(drop);
    let mut table = apart.clone();
    for k in 0..factors.len() {
        let either = apart[keep][k] || apart[drop][k];
        table[keep][k] = either;
        table[k][keep] = either;
    }
    table.remove(drop);
    for row in &mut table {
        row.remove(drop);
    }
    Some((out, table, scale))
}

impl Table {
    fn new(factors: &[Linear]) -> Option<Self> {
        let mut pairs = Vec::new();
        let mut bases = Vec::new();
        for i in 0..factors.len() {
            for j in i + 1..factors.len() {
                pairs.push((i, j));
                bases.push(factors[i].minor(&factors[j])?);
            }
        }
        bases.extend(factors.iter().map(|l| l.lower.clone()));
        bases.extend(factors.iter().map(|l| l.upper.clone()));
        Some(Table {
            pairs,
            bases,
            factors: factors.len(),
        })
    }

    /// The index of the minor of `i` and `j`, and whether it is `rᵢⱼ` (or
    /// `rⱼᵢ = −rᵢⱼ`).
    fn minor(&self, i: usize, j: usize) -> Option<(usize, bool)> {
        let key = (i.min(j), i.max(j));
        let k = self.pairs.iter().position(|&p| p == key)?;
        Some((k, i < j))
    }

    fn lower(&self, i: usize) -> usize {
        self.pairs.len() + i
    }

    fn upper(&self, i: usize) -> usize {
        self.pairs.len() + self.factors + i
    }

    fn zero(&self) -> Option<Frac> {
        let nv = self.bases.first()?.num_vars();
        Some(Frac {
            numer: MPoly::zero(nv),
            powers: vec![0; self.bases.len()],
        })
    }

    /// `acc + t`.
    fn add(&self, acc: &Frac, t: &Frac) -> Option<Frac> {
        if t.numer.is_zero() {
            return Some(acc.clone());
        }
        if acc.numer.is_zero() {
            return Some(t.clone());
        }
        let (mut l, mut r) = (acc.numer.clone(), t.numer.clone());
        let mut powers = Vec::with_capacity(self.bases.len());
        for (base, (&e, &f)) in self.bases.iter().zip(acc.powers.iter().zip(&t.powers)) {
            if e < f {
                l = times(&l, &power_of(base, f - e)?)?;
            } else if f < e {
                r = times(&r, &power_of(base, e - f)?)?;
            }
            powers.push(e.max(f));
        }
        let numer = l.try_add(&r).filter(|p| p.num_terms() <= MAX_TERMS)?;
        Some(Frac { numer, powers })
    }

    /// `t·p/base^e`.
    fn scaled(&self, t: &Frac, p: &MPoly, base: usize, e: u32) -> Option<Frac> {
        let mut out = Frac {
            numer: times(&t.numer, p)?,
            powers: t.powers.clone(),
        };
        out.powers[base] = out.powers[base].checked_add(e)?;
        Some(out)
    }
}

/// `Σₖ cₖ·A^k·B^{D−k}` for linear forms `A = a₀ + a₁T`, `B = b₀ + b₁T`: the
/// coefficients of `T^i`.
fn change_basis(c: &[MPoly], a: [&MPoly; 2], b: [&MPoly; 2]) -> Option<Vec<MPoly>> {
    let by_linear = |v: &[MPoly], l: [&MPoly; 2]| -> Option<Vec<MPoly>> {
        let mut out = vec![MPoly::zero(l[0].num_vars()); v.len() + 1];
        for (i, vi) in v.iter().enumerate() {
            for (s, ls) in l.iter().enumerate() {
                out[i + s] = out[i + s].try_add(&times(vi, ls)?)?;
            }
        }
        Some(out)
    };
    let (last, rest) = c.split_last()?;
    let mut acc = vec![last.clone()];
    let mut b_power = vec![MPoly::from_int(last.num_vars(), 1)];
    for ck in rest.iter().rev() {
        acc = by_linear(&acc, a)?;
        b_power = by_linear(&b_power, b)?;
        if ck.is_zero() {
            continue;
        }
        for (s, bs) in acc.iter_mut().zip(&b_power) {
            *s = s.try_add(&times(ck, bs)?)?;
        }
    }
    Some(acc)
}

/// The integral for factors that are pairwise not proportional, times
/// `scale`, and the minors left in its denominators (indices of
/// `table.pairs`).
fn generic_value(
    arena: &mut Arena,
    job: &Job<'_>,
    factors: &[Linear],
    table: &Table,
    scale: &Scale,
) -> Option<(ExprId, Vec<usize>)> {
    let (rational, logs) = match factors {
        [line] => (one_factor(job, line, table)?, Vec::new()),
        _ => several_factors(job, factors, table)?,
    };
    let mut used: Vec<usize> = Vec::new();
    let mut note = |den: &Denominator| {
        for k in den.iter().filter_map(|(source, ..)| *source) {
            if k < table.pairs.len() && !used.contains(&k) {
                used.push(k);
            }
        }
    };
    let mut parts = Vec::new();
    let (numer, den) = reduced(&rational, table, scale)?;
    note(&den);
    parts.push(fraction_expr(arena, numer, &den, job.form)?);

    // `Σ Cᵢ·ln(Lᵢ(upper)/Lᵢ(lower))` with `Σ Cᵢ = 0`: one logarithm for two
    // factors.
    let logs: Vec<(Frac, MPoly, MPoly)> = match (logs.as_slice(), factors) {
        ([c, _], [l, m]) => vec![(
            c.clone(),
            times(&l.upper, &m.lower)?,
            times(&l.lower, &m.upper)?,
        )],
        _ => logs
            .into_iter()
            .zip(factors)
            .map(|(c, l)| (c, l.upper.clone(), l.lower.clone()))
            .collect(),
    };
    for (c, upper, lower) in logs {
        if c.numer.is_zero() || upper == lower {
            continue;
        }
        let (numer, den) = reduced(&c, table, scale)?;
        note(&den);
        let c = fraction_expr(arena, numer, &den, job.form)?;
        let (upper, lower) = lowest_terms(upper, lower)?;
        let upper = factored_expr(arena, &upper, &job.form.vars);
        let lower = factored_expr(arena, &lower, &job.form.vars);
        let ratio = arena.div(upper, lower);
        let ln = arena.ln(ratio);
        parts.push(arena.mul(&[c, ln]));
    }
    used.sort_unstable();
    Some((arena.add(&parts), used))
}

/// One factor, `n = D + 2`: with `L = u·s + v·t` along the range (`s + t =
/// 1`) and `∫₀¹ s^j·t^i/(us + vt)^{i+j+2} dt = i!·j!/((i + j + 1)!·
/// u^{j+1}·v^{i+1})`, no denominator but the end values `u`, `v`.
fn one_factor(job: &Job<'_>, line: &Linear, table: &Table) -> Option<Frac> {
    let ends = &job.form.ends;
    let m = change_basis(
        &job.numer,
        [&ends.x[0], &ends.x[1]],
        [&ends.z[0], &ends.z[1]],
    )?;
    let top = u32::try_from(m.len().checked_sub(1)?).ok()?;
    let mut sum = MPoly::zero(line.p.num_vars());
    for (i, mi) in (0u32..).zip(&m) {
        let c = crate::base::combinatorics::binomial(top, i) * Integer::from(top + 1);
        let term = times(
            &times(mi, &power_of(&line.lower, i)?)?,
            &power_of(&line.upper, top - i)?,
        )?;
        sum = sum.try_add(&term.scale(&Rational::from_parts(Integer::one(), c)))?;
    }
    let mut out = table.zero()?;
    out.numer = times(&sum, &job.form.width)?;
    out.powers[table.lower(0)] = top + 1;
    out.powers[table.upper(0)] = top + 1;
    Some(out)
}

/// Two or more factors, pairwise not proportional: the rational part and the
/// coefficient `Cᵢ` of `ln(Lᵢ(upper)/Lᵢ(lower))` for each.
///
/// `N` is written in `L₀`, `L₁` (`r₀₁·Z = p₁L₀ − p₀L₁`, `r₀₁·X = q₀L₁ −
/// q₁L₀`); the relations `rᵢⱼL_k = r_kjLᵢ + r_ikLⱼ` take each product of
/// powers to products of two; with `ρ = Lᵢ/Lⱼ`, `dρ = −rᵢⱼ·(Z dX − X
/// dZ)/Lⱼ²`, `∫ Lᵢ^e·Lⱼ^{−2−e} = −(1/rᵢⱼ)·∫ ρ^e dρ`.
fn several_factors(job: &Job<'_>, factors: &[Linear], table: &Table) -> Option<(Frac, Vec<Frac>)> {
    let (l0, l1) = (factors.first()?, factors.get(1)?);
    let (r01, _) = table.minor(0, 1)?;
    let c = change_basis(&job.numer, [&l0.q, &l1.q.neg()], [&l0.p.neg(), &l1.p])?;
    let top = i64::try_from(c.len().checked_sub(1)?).ok()?;
    let mut terms: BTreeMap<Vec<i64>, Frac> = BTreeMap::new();
    for (i, ci) in (0i64..).zip(c) {
        if ci.is_zero() {
            continue;
        }
        let mut t = table.zero()?;
        t.numer = ci;
        t.powers[r01] = u32::try_from(top).ok()?;
        let mut e: Vec<i64> = factors.iter().map(|l| -i64::from(l.n)).collect();
        e[0] += i;
        e[1] += top - i;
        terms.insert(e, t);
    }

    let mut rational = table.zero()?;
    let mut logs = vec![table.zero()?; factors.len()];
    // The powers sum to −2, so of three or more some are positive: the first
    // of these is lowered, two others (negative ones before positive ones)
    // are raised.  The positive parts decrease lexicographically: with the
    // largest first, each key comes up once.
    let positive = |e: &Vec<i64>| -> Vec<i64> { e.iter().map(|&p| p.max(0)).collect() };
    while let Some(e) = terms.keys().max_by_key(|e| positive(e)).cloned() {
        let t = terms.remove(&e)?;
        if t.numer.is_zero() {
            continue;
        }
        let mut present: Vec<usize> = (0..e.len()).filter(|&k| e[k] != 0).collect();
        if present.len() <= 2 {
            // `Lᵢ^k·Lⱼ^{−2−k}`, one of them possibly absent.
            let absent = (0..e.len()).find(|k| !present.contains(k));
            let (i, j) = match *present.as_slice() {
                [i, j] => (i, j),
                [i] => (i, absent?),
                _ => return None,
            };
            pair_integral(table, &t, (i, j), e[i], &mut rational, &mut logs)?;
            continue;
        }
        let k = *present.iter().find(|&&k| e[k] > 0)?;
        present.retain(|&m| m != k);
        present.sort_by_key(|&m| (e[m] > 0, m));
        let (i, j) = (*present.first()?, *present.get(1)?);
        // `rᵢⱼ·L_k = r_kj·Lᵢ + r_ik·Lⱼ`, put in for one `L_k`.
        let (rij, direct) = table.minor(i, j)?;
        for (m, (u, v)) in [(i, (k, j)), (j, (i, k))] {
            let (r, straight) = table.minor(u, v)?;
            let p = if straight == direct {
                table.bases[r].clone()
            } else {
                table.bases[r].neg()
            };
            let mut next = e.clone();
            next[k] -= 1;
            next[m] += 1;
            let part = table.scaled(&t, &p, rij, 1)?;
            let sum = match terms.get(&next) {
                Some(old) => table.add(old, &part)?,
                None => part,
            };
            terms.insert(next, sum);
        }
    }
    Some((rational, logs))
}

/// Adds `t·∫ Lᵢ^e·Lⱼ^{−2−e}` to the rational part or the logarithms.
fn pair_integral(
    table: &Table,
    t: &Frac,
    (i, j): (usize, usize),
    e: i64,
    rational: &mut Frac,
    logs: &mut [Frac],
) -> Option<()> {
    let (r, straight) = table.minor(i, j)?;
    let nv = t.numer.num_vars();
    let minus = MPoly::from_int(nv, -1);
    let sign = MPoly::from_int(nv, if straight { -1 } else { 1 });
    let t = table.scaled(t, &sign, r, 1)?;
    if e == -1 {
        logs[i] = table.add(&logs[i], &t)?;
        let back = table.scaled(&t, &minus, r, 0)?;
        logs[j] = table.add(&logs[j], &back)?;
        return Some(());
    }
    // ρ^{e+1}/(e + 1) between the ends, for `e + 1 < 0` with 1/ρ.
    let (top, bottom) = if e >= 0 { (i, j) } else { (j, i) };
    let k = u32::try_from((e + 1).unsigned_abs()).ok()?;
    let at = |a: usize, b: usize| {
        times(
            &power_of(&table.bases[a], k)?,
            &power_of(&table.bases[b], k)?,
        )
    };
    let difference = at(table.upper(top), table.lower(bottom))?
        .try_sub(&at(table.lower(top), table.upper(bottom))?)?
        .scale(&Rational::from_parts(Integer::one(), Integer::from(e + 1)));
    let part = table.scaled(&t, &difference, table.upper(bottom), k)?;
    let part = table.scaled(&part, &MPoly::from_int(nv, 1), table.lower(bottom), k)?;
    *rational = table.add(rational, &part)?;
    Some(())
}

/// `t·scale` in lowest terms: the numerator, and what is left of each base.
fn reduced(t: &Frac, table: &Table, scale: &Scale) -> Option<(MPoly, Denominator)> {
    let mut numer = times(&t.numer, &scale.numer)?;
    if numer.is_zero() {
        return Some((numer, Vec::new()));
    }
    let mut work: Denominator = table
        .bases
        .iter()
        .zip(&t.powers)
        .enumerate()
        .map(|(k, (b, &e))| (Some(k), b.clone(), e))
        .chain(scale.denom.iter().map(|(b, e)| (None, b.clone(), *e)))
        .filter(|&(_, _, e)| e > 0)
        .collect();
    let mut out: Denominator = Vec::new();
    while let Some((source, base, mut e)) = work.pop() {
        // Primitive with a positive leading coefficient, the constant to
        // the numerator.
        let mut primitive = base.primitive_part_q();
        if primitive.leading_coeff()?.is_negative() {
            primitive = primitive.neg();
        }
        let c = base.leading_coeff()? / primitive.leading_coeff()?;
        let c = c.pow_u64(u64::from(e));
        numer = numer.scale(&(Q::one() / c));
        if primitive.as_constant().is_some() {
            continue;
        }
        while e > 0
            && let Some(q) = numer.div_exact(&primitive)
        {
            numer = q;
            e -= 1;
        }
        if e == 0 {
            continue;
        }
        let g = MPoly::try_gcd(&numer, &primitive)?;
        if g.as_constant().is_some() {
            out.push((source, primitive, e));
            continue;
        }
        // A proper common factor `g`: `base^e = g·(base/g)·base^{e−1}`.
        numer = numer.div_exact(&g)?;
        work.push((source, primitive.div_exact(&g)?, 1));
        work.push((source, primitive, e - 1));
        work.retain(|&(_, _, e)| e > 0);
    }
    Some((numer, out))
}

/// `p/q` with the greatest common divisor divided out and a positive leading
/// coefficient below.
pub(super) fn lowest_terms(p: MPoly, q: MPoly) -> Option<(MPoly, MPoly)> {
    let g = MPoly::try_gcd(&p, &q)?;
    let (mut p, mut q) = (p.div_exact(&g)?, q.div_exact(&g)?);
    if q.leading_coeff()?.is_negative() {
        p = p.neg();
        q = q.neg();
    }
    Some((p, q))
}

/// The expression `numer/den`, in factors (a long numerator only without
/// the length of the range, which every rational part has as a factor).
fn fraction_expr(
    arena: &mut Arena,
    mut numer: MPoly,
    den: &Denominator,
    form: &Form,
) -> Option<ExprId> {
    let vars = &form.vars;
    let mut parts = Vec::with_capacity(den.len() + 2);
    if form.width.as_constant().is_none()
        && let Some(q) = numer.div_exact(&form.width)
    {
        numer = q;
        parts.push(multipoly_to_expr(arena, &form.width, vars));
    }
    parts.push(if numer.num_terms() <= MAX_FACTORED_TERMS {
        factored_expr(arena, &numer, vars)
    } else {
        multipoly_to_expr(arena, &numer, vars)
    });
    for (_, base, e) in den {
        let b = factored_expr(arena, base, vars);
        let e = arena.int(-i64::from(*e));
        parts.push(arena.pow(b, e));
    }
    Some(arena.mul(&parts))
}

/// The condition of a branch: every minor of `nonzero` is nonzero, every one
/// of `zero` is 0.
fn case_condition(arena: &mut Arena, case: &Case, vars: &[ExprId]) -> ExprId {
    let mut all = Vec::new();
    for minor in &case.zero {
        let any: Vec<ExprId> = minor
            .iter()
            .map(|g| {
                let (l, r) = relation_sides(arena, g, vars);
                arena.eq_(l, r)
            })
            .collect();
        all.push(match any.as_slice() {
            [one] => *one,
            _ => arena.or(&any),
        });
    }
    for g in case.nonzero.iter().flatten() {
        let (l, r) = relation_sides(arena, g, vars);
        let c = arena.ne_(l, r);
        if !all.contains(&c) {
            all.push(c);
        }
    }
    match all.as_slice() {
        [one] => *one,
        _ => arena.and(&all),
    }
}

/// `(s, v)` with `g = 0 ⇔ s = v`: a parameter that `g` holds linearly with a
/// constant coefficient, and its value; otherwise `(g, 0)`.
pub(super) fn relation_sides(arena: &mut Arena, g: &MPoly, vars: &[ExprId]) -> (ExprId, ExprId) {
    for (k, &s) in vars.iter().enumerate() {
        if g.degree_in(k) != 1 {
            continue;
        }
        let Some(c) = g.coeff_in(k, 1).as_constant().filter(|c| !c.is_zero()) else {
            continue;
        };
        let value = g.coeff_in(k, 0).scale(&(-Q::one() / c));
        return (s, multipoly_to_expr(arena, &value, vars));
    }
    (multipoly_to_expr(arena, g, vars), arena.zero())
}
