//! `∫ N(x)/Q(x) dx` and `∫ (m·x + k)/Q(x)² dx` for a quadratic `Q = p·x² + q·x + r` whose parameters
//! have declared signs (part of [`definite`](super)).
//!
//! **No zero, before asking where it is.**  The zeros of `a·x² + b·(1 − x²)`
//! are at `±√(−b/(a − b))`, and the declared signs of `a` and `b` do not place
//! them.  With the polar form `W = 2p·x₀x₁ + q·(x₀ + x₁) + 2r` of `Q` at the ends
//! `x₀`, `x₁`,
//!
//! ```text
//! Q(λx₀ + μx₁) = λ²·Q(x₀) + λμ·W + μ²·Q(x₁)   for λ + μ = 1,
//! ```
//!
//! so two end values of one strict sign and a `W` that is not of the other one
//! leave no zero between the ends; nor is there one where `D = 4pr − q² > 0`.
//!
//! **A value for every admissible parameter.**  From `W² + D·(x₁ − x₀)² =
//! 4·Q(x₀)·Q(x₁)` and the tangent of a difference,
//!
//! ```text
//! ∫ dx/Q = 2/√D·atan(√D·(x₁ − x₀)/W)      D > 0, W > 0
//!        = 2/√(−D)·atanh(√(−D)·(x₁ − x₀)/W)      D < 0
//!        = 2·(x₁ − x₀)/W      D = 0
//! ```
//!
//! in which nothing is divided by `p`.  A `D` of open sign makes a `Piecewise`
//! of the three.  A numerator that is not constant is divided by `Q`, which
//! divides by `p`: where `p` may be 0 the integral at `p = 0` is one more branch.
//! Over `Q²` nothing is:
//!
//! ```text
//! D·∫ dx/Q²   =  [(2p·x + q)/Q] + 2p·∫ dx/Q
//! D·∫ x dx/Q² = −[(q·x + 2r)/Q] − q·∫ dx/Q
//! ```
//!
//! The ends are taken in the homogeneous coordinates of
//! [`linear_factors`](super::linear_factors), so one of them may be infinite.

use super::*;
use crate::poly::factor_zassenhaus::factor_multivariate_many;
use crate::poly::paramfield::factored_expr;
use crate::poly::polybridge::multipoly_to_expr;

/// Largest degree of the numerator: a value of about that many terms.
const MAX_NUMERATOR: u32 = 8;

/// `Q` (positive at both ends), what the value is made of, and the range.
struct Quadratic {
    vars: Vec<ExprId>,
    p: MPoly,
    q: MPoly,
    r: MPoly,
    /// `Q` at the ends.
    values: [MPoly; 2],
    /// `W`, and its proved sign.
    polar: MPoly,
    polar_sign: SignSet,
    /// `4pr − q²`.
    disc: MPoly,
    width: MPoly,
}

/// The absolute value of `D` in one branch, as `outside²·inside`.
struct Root {
    outside: ExprId,
    inside: ExprId,
}

/// `∫ₐᵇ f dx` for a product `f = N/Q` (see the module doc); `None` when `f` is not
/// of that form, a sign is not proved, or the integral does not converge at an
/// infinite end.
///
/// Up to 0.65 `∫₀¹ dx/(a·x² + b·(1 − x²))` was refused for `a, b > 0` ("cannot
/// decide whether the singular point √(−b/(a − b)) lies inside the interval").
pub(super) fn quadratic_factor_integral(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    a: ExprId,
    b: ExprId,
    depth: usize,
) -> Option<ExprId> {
    for e in [a, b] {
        if !is_infinite(arena, e) && !is_real(arena, e) {
            return None;
        }
    }
    let (mut coeff, dependent) = factorize(arena, f, x, Span { lo: a, hi: b });
    let (vars, ends) = variables_and_ends(arena, &dependent, x, a, b)?;
    let nv = vars.len();
    let xi = nv.checked_sub(1)?;
    let mut numer = MPoly::from_int(nv, 1);
    let mut quadratic = None;
    for d in dependent {
        let ExprNode::Pow(base, e) = *arena.node(d) else {
            numer = times(&numer, &read_poly(arena, d, &vars)?)?;
            continue;
        };
        match arena.as_num(e).filter(|e| e.is_integer()) {
            Some(e) if e.is_negative() && *e >= -2 => {
                let q = read_poly(arena, base, &vars)?;
                if quadratic.replace((q, *e == -Q::one())).is_some() {
                    return None;
                }
            }
            Some(e) if e.is_positive() => numer = times(&numer, &read_poly(arena, d, &vars)?)?,
            _ => return None,
        }
    }
    let (quadratic, simple) = quadratic.filter(|(q, _)| q.degree_in(xi) == 2)?;
    let mut numer: Vec<MPoly> = (0..=numer.degree_in(xi))
        .map(|k| numer.coeff_in(xi, k))
        .collect();
    let infinite = is_infinite(arena, a) || is_infinite(arena, b);
    let longest = match (simple, infinite) {
        (true, false) => MAX_NUMERATOR as usize + 1,
        (true, true) => 1,
        (false, _) => 2,
    };
    if numer.len() > longest {
        return None;
    }
    let quadratic = positive_on_the_range(arena, &quadratic, vars, &ends)?;
    if quadratic.negated && simple {
        coeff.push(arena.int(-1));
    }
    let quadratic = quadratic.form;
    let vars = &quadratic.vars;

    if numer.len() == 1 || !simple {
        let mut branches = if simple {
            coeff.push(multipoly_to_expr(arena, &numer.pop()?, vars));
            reciprocal_integral(arena, &quadratic)?
        } else {
            let slope = (numer.len() == 2).then(|| numer.pop()).flatten();
            let slope = slope.unwrap_or_else(|| MPoly::zero(nv));
            squared_integral(arena, &quadratic, &ends, &numer.pop()?, &slope)?
        };
        for (v, _) in &mut branches {
            *v = with_coeff(arena, &coeff, *v);
        }
        return Some(joined(arena, &branches));
    }

    // ── N = S·Q + (m·x + k), times p^e ──────────────────────────────
    let p = &quadratic.p;
    let q = &quadratic.q;
    let r = &quadratic.r;
    let mut scale = MPoly::from_int(nv, 1);
    let mut quotient: Vec<MPoly> = Vec::new();
    while numer.len() > 2 {
        let lead = numer.pop()?;
        let n = numer.len();
        for s in numer.iter_mut().chain(&mut quotient) {
            *s = times(s, p)?;
        }
        numer[n - 1] = numer[n - 1].try_sub(&times(&lead, q)?)?;
        numer[n - 2] = numer[n - 2].try_sub(&times(&lead, r)?)?;
        scale = times(&scale, p)?;
        quotient.push(lead);
    }
    // The quotient's leading coefficient was pushed first.
    quotient.reverse();
    let (k, m) = (&numer[0], &numer[1]);
    let mut terms = Vec::new();
    for (i, s) in quotient.iter().enumerate() {
        let n = u32::try_from(i + 1).ok()?;
        let powers = power_of(&ends.x[1], n)?.try_sub(&power_of(&ends.x[0], n)?)?;
        let den = scale.scale(&Q::from(n));
        terms.push(quotient_expr(arena, times(s, &powers)?, den, vars)?);
    }
    let double = times(&scale, p)?.scale(&Q::from(2));
    let of_log = quotient_expr(arena, m.clone(), double.clone(), vars)?;
    let [lower, upper] = quadratic
        .values
        .clone()
        .map(|v| factored_expr(arena, &v, vars));
    let ratio = arena.div(upper, lower);
    let log = arena.ln(ratio);
    terms.push(arena.mul(&[of_log, log]));
    let of_reciprocal = times(k, p)?.scale(&Q::from(2)).try_sub(&times(m, q)?)?;
    let mut branches = if of_reciprocal.is_zero() {
        vec![(arena.zero(), arena.bool_true())]
    } else {
        let c = quotient_expr(arena, of_reciprocal, double, vars)?;
        let mut branches = reciprocal_integral(arena, &quadratic)?;
        for (v, _) in &mut branches {
            *v = arena.mul(&[c, *v]);
        }
        branches
    };
    for (v, _) in &mut branches {
        terms.push(*v);
        let sum = arena.add(&terms);
        terms.pop();
        *v = with_coeff(arena, &coeff, sum);
    }

    // ── p = 0 ───────────────────────────────────────────────────────
    let open = undecided_factors(arena, p, vars)?;
    let [g] = open.as_slice() else {
        return open.is_empty().then(|| joined(arena, &branches));
    };
    let (s, v) = relation_sides(arena, g, vars);
    if !matches!(arena.node(s), ExprNode::Symbol(_)) {
        return None;
    }
    let [f, a, b] = [f, a, b].map(|e| {
        let e = subs::subs(arena, e, s, v);
        safe_eval(arena, e)
    });
    let level = integrate_range(arena, f, x, a, b, depth + 2).ok()?;
    if walk::has_unevaluated(arena, level) {
        return None;
    }
    // `D = −q²` at `p = 0`: where both vanish together that branch is the last.
    let together = branches.len() > 1
        && undecided_factors(arena, &quadratic.disc, vars)?.as_slice() == [g.clone()];
    if together {
        let last = branches.last_mut()?;
        last.0 = level;
    } else if branches.len() == 1 {
        let (sloped, always) = (arena.ne_(s, v), arena.bool_true());
        branches = vec![(branches[0].0, sloped), (level, always)];
    } else {
        let level_line = arena.eq_(s, v);
        branches.insert(0, (level, level_line));
    }
    Some(joined(arena, &branches))
}

/// The branches as one expression.
fn joined(arena: &mut Arena, branches: &[(ExprId, ExprId)]) -> ExprId {
    match branches {
        [(value, _)] => *value,
        _ => arena.piecewise(branches),
    }
}

/// [`Quadratic`] of `Q` or of `−Q`.
struct Oriented {
    form: Quadratic,
    negated: bool,
}

/// `Q`, or `−Q`, once it is shown to be positive on the whole range.
fn positive_on_the_range(
    arena: &mut Arena,
    quadratic: &MPoly,
    vars: Vec<ExprId>,
    ends: &Ends,
) -> Option<Oriented> {
    let xi = vars.len().checked_sub(1)?;
    let [r, q, p] = [0, 1, 2].map(|k| quadratic.coeff_in(xi, k));
    let two = Q::from(2);
    let ([x0, x1], [z0, z1]) = (&ends.x, &ends.z);
    let cross = times(x0, z1)?.try_add(&times(x1, z0)?)?;
    let polar = times(&p, &times(x0, x1)?)?
        .scale(&two)
        .try_add(&times(&q, &cross)?)?
        .try_add(&times(&r, &times(z0, z1)?)?.scale(&two))?;
    let at = |x: &MPoly, z: &MPoly| {
        times(&p, &times(x, x)?)?
            .try_add(&times(&q, &times(x, z)?)?)?
            .try_add(&times(&r, &times(z, z)?)?)
    };
    let values = [at(x0, z0)?, at(x1, z1)?];
    let disc = times(&p, &r)?.scale(&Q::from(4)).try_sub(&times(&q, &q)?)?;
    let mut form = Quadratic {
        width: times(x1, z0)?.try_sub(&times(x0, z1)?)?,
        polar_sign: sign_of_poly(arena, &polar, &vars),
        p,
        q,
        r,
        values,
        polar,
        disc,
        vars,
    };
    let signs = [0, 1].map(|k| sign_of_poly(arena, &form.values[k], &form.vars));
    let negated = match signs {
        [SignSet::POSITIVE, SignSet::POSITIVE] => false,
        [SignSet::NEGATIVE, SignSet::NEGATIVE] => true,
        _ => return None,
    };
    if negated {
        for e in [&mut form.p, &mut form.q, &mut form.r, &mut form.polar]
            .into_iter()
            .chain(&mut form.values)
        {
            *e = e.neg();
        }
        form.polar_sign = form.polar_sign.neg();
    }
    let no_zero = form.polar_sign.is_nonnegative().is_true()
        || sign_of_poly(arena, &form.disc, &form.vars) == SignSet::POSITIVE;
    no_zero.then_some(Oriented { form, negated })
}

/// `∫ (m·x + k)/Q² dx`, as [`reciprocal_integral`] (see the module doc).  Where `D = 0`,
/// `Q` is the square of a line with the values `ℓ₀`, `ℓ₁` at the ends, and
///
/// ```text
/// ∫ (m·x + k)/Q² dx = (x₁ − x₀)·(k·2(ℓ₀² + ℓ₀ℓ₁ + ℓ₁²) + m·(x₀·(ℓ₀ℓ₁ + 2ℓ₁²) + x₁·(2ℓ₀² + ℓ₀ℓ₁)))/(6·ℓ₀³ℓ₁³)
/// ```
///
/// with `ℓ₀² = Q(x₀)`, `ℓ₁² = Q(x₁)`, `ℓ₀ℓ₁ = W/2`.
fn squared_integral(
    arena: &mut Arena,
    form: &Quadratic,
    ends: &Ends,
    k: &MPoly,
    m: &MPoly,
) -> Option<Vec<(ExprId, ExprId)>> {
    if form.disc.is_zero() {
        return None;
    }
    let vars = &form.vars;
    let two = Q::from(2);
    let Quadratic { p, q, r, .. } = form;
    let sum = |a: MPoly, b: MPoly| a.try_add(&b);
    // [((2k·p − m·q)·x + k·q − 2m·r)/Q], and the factor of `∫ dx/Q`.
    let slope = times(k, p)?.scale(&two).try_sub(&times(m, q)?)?;
    let level = times(k, q)?.try_sub(&times(m, r)?.scale(&two))?;
    let mut boundary = Vec::with_capacity(2);
    for end in 0..2 {
        let (x, z) = (&ends.x[end], &ends.z[end]);
        let above = times(&sum(times(&slope, x)?, times(&level, z)?)?, z)?;
        let above = if end == 0 { above.neg() } else { above };
        boundary.push(quotient_expr(arena, above, form.values[end].clone(), vars)?);
    }
    let boundary = arena.add(&boundary);
    let slope = factored_expr(arena, &slope, vars);
    let disc = factored_expr(arena, &form.disc, vars);
    let mut branches = reciprocal_integral(arena, form)?;
    let settled = branches.len() == 1;
    let last = branches.len() - 1;
    for (v, _) in branches.iter_mut().take(if settled { 1 } else { last }) {
        let rest = arena.mul(&[slope, *v]);
        let above = arena.add(&[boundary, rest]);
        *v = arena.div(above, disc);
    }
    if !settled {
        let [q0, q1] = &form.values;
        let ([x0, x1], [z0, z1]) = (&ends.x, &ends.z);
        let half = form.polar.scale(&two.inverse());
        // (in homogeneous coordinates)
        let squares = sum(times(q0, &times(z1, z1)?)?, times(q1, &times(z0, z0)?)?)?;
        let squares = sum(squares, times(&half, &times(z0, z1)?)?)?;
        let first = sum(times(&half, z1)?, times(q1, z0)?.scale(&two))?;
        let second = sum(times(q0, z1)?.scale(&two), times(&half, z0)?)?;
        let moment = sum(times(x0, &first)?, times(x1, &second)?)?;
        let above = sum(times(k, &squares)?.scale(&two), times(m, &moment)?)?;
        let above = times(&form.width, &above)?;
        let below = power_of(&half, 3)?.scale(&Q::from(6));
        branches[last].0 = quotient_expr(arena, above, below, vars)?;
    }
    Some(branches)
}

/// `∫ dx/Q`: values with their conditions on the sign of `D`, the last one for
/// all remaining parameter values.
fn reciprocal_integral(arena: &mut Arena, q: &Quadratic) -> Option<Vec<(ExprId, ExprId)>> {
    let vars = &q.vars;
    let two = arena.int(2);
    let width = multipoly_to_expr(arena, &q.width, vars);
    let polar = factored_expr(arena, &q.polar, vars);
    let polar_positive = q.polar_sign == SignSet::POSITIVE;
    let sign = sign_of_poly(arena, &q.disc, vars);
    let mut branches: Vec<(ExprId, ExprId)> = Vec::new();
    let always = arena.bool_true();
    for (branch, function) in [
        (
            SignSet::POSITIVE,
            Arena::atan as fn(&mut Arena, ExprId) -> ExprId,
        ),
        (SignSet::NEGATIVE, Arena::atanh),
    ] {
        if sign.intersect(branch).is_empty() {
            continue;
        }
        let (root, condition) = root_of_discriminant(arena, q, branch)?;
        let half = arena.rational(1, 2);
        let root_inside = arena.pow(root.inside, half);
        let root = arena.mul(&[root.outside, root_inside]);
        let angle = if branch == SignSet::POSITIVE && !polar_positive {
            // `W` may be 0 or negative: the angle of `W + i·√D·(x₁ − x₀)` from
            // its cosine, for ends in order.
            if !sign_of_poly(arena, &q.width, vars)
                .is_nonnegative()
                .is_true()
            {
                return None;
            }
            let product = times(&q.values[0], &q.values[1])?;
            let product = factored_expr(arena, &product, vars);
            let below = arena.pow(product, half);
            let below = arena.mul(&[two, below]);
            let cosine = arena.div(polar, below);
            arena.acos(cosine)
        } else {
            let above = arena.mul(&[root, width]);
            let tangent = arena.div(above, polar);
            function(arena, tangent)
        };
        let above = arena.mul(&[two, angle]);
        let value = arena.div(above, root);
        let value = safe_eval(arena, value);
        if sign == branch {
            return Some(vec![(value, always)]);
        }
        branches.push((value, condition));
    }
    if !polar_positive && !q.polar_sign.is_nonnegative().is_true() {
        return None;
    }
    // `D = 0`: then `W² = 4·Q(x₀)·Q(x₁)` is not 0.
    let above = arena.mul(&[two, width]);
    let value = arena.div(above, polar);
    branches.push((safe_eval(arena, value), always));
    Some(branches)
}

/// `|D|` where `D` has the sign `branch`, and the condition for that sign.  The
/// factors of `D` with a proved sign stand in neither: `4b·(a − b) > 0` is
/// `a > b` for a positive `b`.
fn root_of_discriminant(
    arena: &mut Arena,
    q: &Quadratic,
    branch: SignSet,
) -> Option<(Root, ExprId)> {
    let vars = &q.vars;
    let (content, factors) =
        factor_multivariate_many(&q.disc).unwrap_or_else(|| (Q::one(), vec![(q.disc.clone(), 1)]));
    // The sign that is left for the one factor of open sign.
    let mut left = branch;
    if content.is_negative() {
        left = left.neg();
    }
    let content = arena.num_ratio(content.abs());
    let mut outside = vec![arena.sqrt(content)];
    let mut inside = Vec::new();
    let mut open: Option<(MPoly, u32)> = None;
    for (g, m) in factors {
        let sign = sign_of_poly(arena, &g, vars);
        if !(sign == SignSet::POSITIVE || sign == SignSet::NEGATIVE) {
            if open.replace((g, m)).is_some() {
                return whole_discriminant(arena, q, branch);
            }
            continue;
        }
        let g = if sign == SignSet::NEGATIVE {
            if m % 2 == 1 {
                left = left.neg();
            }
            g.neg()
        } else {
            g
        };
        let e = multipoly_to_expr(arena, &g, vars);
        let twice = arena.int(i64::from(m / 2));
        outside.push(arena.pow(e, twice));
        if m % 2 == 1 {
            inside.push(e);
        }
    }
    let condition = match open {
        None => arena.bool_true(),
        Some((g, 1)) => {
            let positive = left == SignSet::POSITIVE;
            let size = if positive { g.clone() } else { g.neg() };
            inside.push(multipoly_to_expr(arena, &size, vars));
            is_positive_condition(arena, &size, vars)?
        }
        Some(_) => return whole_discriminant(arena, q, branch),
    };
    Some((
        Root {
            outside: arena.mul(&outside),
            inside: arena.mul(&inside),
        },
        condition,
    ))
}

/// [`root_of_discriminant`] with nothing taken out.
fn whole_discriminant(arena: &mut Arena, q: &Quadratic, branch: SignSet) -> Option<(Root, ExprId)> {
    let d = if branch == SignSet::POSITIVE {
        q.disc.clone()
    } else {
        q.disc.neg()
    };
    let inside = factored_expr(arena, &d, &q.vars);
    let condition = is_positive_condition(arena, &d, &q.vars)?;
    Some((
        Root {
            outside: arena.one(),
            inside,
        },
        condition,
    ))
}

/// `g > 0` as `4·a·c > b²`: the terms with a positive coefficient on the left.
fn is_positive_condition(arena: &mut Arena, g: &MPoly, vars: &[ExprId]) -> Option<ExprId> {
    let mut side = |negative: bool| {
        let terms = g.terms().filter(|(_, c)| c.is_negative() == negative);
        let terms = terms.map(|(e, c)| (e.to_vec(), c.abs())).collect();
        Some(multipoly_to_expr(
            arena,
            &MPoly::from_terms(vars.len(), terms)?,
            vars,
        ))
    };
    let (l, r) = (side(false)?, side(true)?);
    Some(arena.gt(l, r))
}

/// `n/d` in lowest terms and in factors.
fn quotient_expr(arena: &mut Arena, n: MPoly, d: MPoly, vars: &[ExprId]) -> Option<ExprId> {
    let (n, d) = lowest_terms(n, d)?;
    let (n, d) = (
        factored_expr(arena, &n, vars),
        factored_expr(arena, &d, vars),
    );
    Some(arena.div(n, d))
}
