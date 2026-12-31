//! Known-value table (part of [`definite`](super)).

use super::*;
use crate::base::func::LibFn;
use crate::num::{Integer, Rational};

// ═══════════════════════════════════════════════════════════════════════════
// Known-value table
// ═══════════════════════════════════════════════════════════════════════════

/// Canonical interval shapes recognised by the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IntervalShape {
    ZeroInf,
    FullLine,
    ZeroOne,
    ZeroHalfPi,
    ZeroPi,
    ZeroTwoPi,
    NegPiPi,
    Other,
}

pub(super) fn classify_interval(arena: &mut Arena, a: ExprId, b: ExprId) -> IntervalShape {
    let zero = arena.zero();
    let one = arena.one();
    let pi = arena.pi();
    let half = arena.rational(1, 2);
    let half_pi = arena.mul(&[half, pi]);
    let two = arena.int(2);
    let two_pi = arena.mul(&[two, pi]);
    let neg_pi = arena.neg(pi);
    let same =
        |arena: &mut Arena, p: ExprId, q: ExprId| cmp_points(arena, p, q) == Some(Ordering::Equal);

    if real_infinity(arena, a) == Some(Sign::Negative)
        && real_infinity(arena, b) == Some(Sign::Positive)
    {
        return IntervalShape::FullLine;
    }
    if same(arena, a, zero) {
        if real_infinity(arena, b) == Some(Sign::Positive) {
            return IntervalShape::ZeroInf;
        }
        if same(arena, b, one) {
            return IntervalShape::ZeroOne;
        }
        if same(arena, b, half_pi) {
            return IntervalShape::ZeroHalfPi;
        }
        if same(arena, b, pi) {
            return IntervalShape::ZeroPi;
        }
        if same(arena, b, two_pi) {
            return IntervalShape::ZeroTwoPi;
        }
    }
    if same(arena, a, neg_pi) && same(arena, b, pi) {
        return IntervalShape::NegPiPi;
    }
    IntervalShape::Other
}

/// Where the integration variable runs: from `lo` to `hi`, `lo ≤ hi`.  The
/// rules of fractional powers need the sign of a base there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    pub(super) lo: ExprId,
    pub(super) hi: ExprId,
}

impl Span {
    /// Is `x ≥ 0` proved on the whole range?
    fn starts_nonnegative(self, arena: &mut Arena) -> bool {
        is_nonnegative(arena, self.lo) && is_nonnegative(arena, self.hi)
    }
}

/// Is the `x`-free `e` provably `≥ 0`?
fn is_nonnegative(arena: &mut Arena, e: ExprId) -> bool {
    match sign_of(arena, e) {
        Some(s) => s != Ordering::Less,
        None => Truth::from(AssumptionCache::new().query(arena, e, Props::NONNEGATIVE)).is_true(),
    }
}

/// `c·x^r` with an `x`-free `c` and a rational `r > 0`: is `t` of that form?
fn is_monomial_in_x(arena: &Arena, t: ExprId, x: ExprId) -> bool {
    let positive_power = |e: ExprId| match *arena.node(e) {
        ExprNode::Pow(b, r) => b == x && arena.as_num(r).is_some_and(Rational::is_positive),
        _ => e == x,
    };
    let factors: &[ExprId] = match arena.node(t) {
        ExprNode::Mul(children) => children,
        ExprNode::Neg(inner) => std::slice::from_ref(inner),
        _ => return positive_power(t),
    };
    let mut dependent = factors.iter().filter(|&&c| walk::contains(arena, c, x));
    dependent.next().is_some_and(|&c| positive_power(c)) && dependent.next().is_none()
}

/// Is the sum `e` proved `≥ 0` on `span` by its values at the ends: `k +
/// c·x^r` (monotone for `x ≥ 0`, a line everywhere; at an infinite end the
/// direction decides), or a polynomial over ℚ without a root between
/// rational ends?
fn sum_nonnegative_between(arena: &mut Arena, e: ExprId, x: ExprId, span: Span) -> bool {
    let finite = [span.lo, span.hi].map(|end| (!is_infinite(arena, end)).then_some(end));
    let dependent: Vec<ExprId> = match arena.node(e) {
        ExprNode::Add(terms) => terms
            .iter()
            .copied()
            .filter(|&t| walk::contains(arena, t, x))
            .collect(),
        _ => return false,
    };
    let monotone = match dependent.as_slice() {
        [t] => is_monomial_in_x(arena, *t, x) && span.starts_nonnegative(arena),
        _ => false,
    } || calculus_util::linear_coeffs_exact(arena, e, x).is_some();
    let at = |arena: &mut Arena, point: ExprId| {
        let v = subs::subs(arena, e, x, point);
        safe_eval(arena, v)
    };
    if monotone {
        let (end, inwards) = match finite {
            [Some(lo), Some(hi)] => {
                let (v, w) = (at(arena, lo), at(arena, hi));
                if is_nonnegative(arena, v) && is_nonnegative(arena, w) {
                    return true;
                }
                (None, 0)
            }
            [Some(lo), None] => (Some(lo), 1),
            [None, Some(hi)] => (Some(hi), -1),
            [None, None] => (None, 0),
        };
        if let Some(end) = end {
            // Not smaller one step further, so nowhere beyond.
            let step = arena.int(inwards);
            let next = arena.add(&[end, step]);
            let (v, w) = (at(arena, end), at(arena, next));
            let rise = arena.sub(w, v);
            let rise = safe_eval(arena, rise);
            if is_nonnegative(arena, v) && is_nonnegative(arena, rise) {
                return true;
            }
        }
    }
    let [Some(lo), Some(hi)] = finite.map(|end| as_ratio(arena, end?)) else {
        return false;
    };
    let Some(p) = crate::poly::polybridge::expr_to_poly(arena, e, x).filter(|p| !p.is_zero())
    else {
        return false;
    };
    let middle = (&lo + &hi) / Rational::from(2);
    let at_end = usize::from(p.eval(&hi).is_zero());
    p.eval(&middle).is_positive()
        && crate::poly::sturm::SturmChain::new(&p).count_roots_in(&lo, &hi) == at_end
}

/// Is the argument `u` of a sine (cosine) a line in `x` that stays in
/// `[0, π]` (`[−π/2, π/2]`) on `span`, so that its value is `≥ 0`?
fn half_wave(arena: &mut Arena, kind: Trig, u: ExprId, x: ExprId, span: Span) -> bool {
    if is_infinite(arena, span.lo)
        || is_infinite(arena, span.hi)
        || calculus_util::linear_coeffs_exact(arena, u, x).is_none()
    {
        return false;
    }
    let pi = arena.pi();
    let (least, greatest) = match kind {
        Trig::Sin => (arena.zero(), pi),
        Trig::Cos => {
            let (half, minus_half) = (arena.rational(1, 2), arena.rational(-1, 2));
            (arena.mul(&[minus_half, pi]), arena.mul(&[half, pi]))
        }
    };
    [span.lo, span.hi].into_iter().all(|end| {
        let v = subs::subs(arena, u, x, end);
        let v = safe_eval(arena, v);
        matches!(
            cmp_points(arena, least, v),
            Some(Ordering::Less | Ordering::Equal)
        ) && matches!(
            cmp_points(arena, v, greatest),
            Some(Ordering::Less | Ordering::Equal)
        )
    })
}

/// Is `e` proved real and `≥ 0` (or undefined) for every `x` of `span`?
/// `false` when not certain.
fn nonnegative_on(arena: &mut Arena, e: ExprId, x: ExprId, span: Span) -> bool {
    let mut open = vec![e];
    while let Some(id) = open.pop() {
        if !walk::contains(arena, id, x) {
            if !is_nonnegative(arena, id) {
                return false;
            }
            continue;
        }
        if id == x {
            if !span.starts_nonnegative(arena) {
                return false;
            }
            continue;
        }
        match arena.node(id).clone() {
            ExprNode::Mul(children) => open.extend(children),
            ExprNode::Add(terms) => {
                if !sum_nonnegative_between(arena, id, x, span) {
                    open.extend(terms);
                }
            }
            ExprNode::Pow(b, r) => {
                let even = as_ratio(arena, r).is_some_and(|r| is_even_integer(&r));
                if even && real_on(arena, b, x, span) {
                    continue;
                }
                if walk::contains(arena, r, x) || !is_real(arena, r) {
                    return false;
                }
                open.push(b);
            }
            ExprNode::Exp(u) | ExprNode::Cosh(u) | ExprNode::Abs(u) => {
                if !matches!(arena.node(id), ExprNode::Abs(_)) && !real_on(arena, u, x, span) {
                    return false;
                }
            }
            ExprNode::Sinh(u) | ExprNode::Tanh(u) | ExprNode::Atan(u) => open.push(u),
            ExprNode::Sin(u) => {
                if !half_wave(arena, Trig::Sin, u, x, span) {
                    return false;
                }
            }
            ExprNode::Cos(u) => {
                if !half_wave(arena, Trig::Cos, u, x, span) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Is `e` proved real and `≥ 0` for every `x > 0`?
pub(crate) fn nonnegative_for_positive(arena: &mut Arena, e: ExprId, x: ExprId) -> bool {
    let span = Span {
        lo: arena.zero(),
        hi: arena.infinity(),
    };
    nonnegative_on(arena, e, x, span)
}

/// Is `e` proved real for every `x` of `span` where it is defined?
fn real_on(arena: &mut Arena, e: ExprId, x: ExprId, span: Span) -> bool {
    let nonnegative = span.starts_nonnegative(arena);
    real_for_x_in(arena, e, x, &mut AssumptionCache::new(), nonnegative)
}

pub(super) fn is_even_integer(q: &Q) -> bool {
    q.is_integer() && (q.numer() % Integer::from(2)).is_zero()
}

/// Split `f` into an `x`-free coefficient and `x`-dependent factors, whose
/// product is `f` for every `x` of `span` (its isolated zeros and poles
/// apart).  Two rules hold for principal powers only under a condition,
/// and are applied only when it is proved on the whole range:
///
/// * `(u·v)^n = u^n·v^n` for an integer `n`, or when at most one of the
///   factors is not `≥ 0`: `(x(1−x))^{−1/2}` is `x^{−1/2}(1−x)^{−1/2}` on
///   `[0, 1]`, and `√(c·d·x)` is `√(c·d)·√x`, not `√c·√d·√x` (`c = d = −1`);
/// * `(b^m)^n = b^{mn}` for an integer `n` (canon has done it), for
///   `−1 < m ≤ 1`, for `b ≥ 0`, and for a real `b` when `m` and `m·n` are
///   even integers; `√(x²)` is `x` on `[0, ∞)` and not on the line.
///
/// What is not proved stays one factor.  Up to 0.62 both rules were applied
/// always: `∫_{−∞}^{∞} √(x²)·e^{−x²} dx` was `0` (it is 1).
pub(super) fn factorize(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    span: Span,
) -> (Vec<ExprId>, Vec<ExprId>) {
    let mut coeff = Vec::new();
    let mut dep = Vec::new();
    let mut stack: Vec<ExprId> = vec![f];
    while let Some(id) = stack.pop() {
        if !walk::contains(arena, id, x) {
            coeff.push(id);
            continue;
        }
        match arena.node(id).clone() {
            ExprNode::Mul(children) => stack.extend(children.iter().copied()),
            ExprNode::Neg(inner) => {
                coeff.push(arena.neg_one());
                stack.push(inner);
            }
            ExprNode::Pow(base, exp) => {
                let Some(n) = as_ratio(arena, exp) else {
                    dep.push(id);
                    continue;
                };
                match arena.node(base).clone() {
                    ExprNode::Mul(children) => {
                        let (mut apart, together): (Vec<ExprId>, Vec<ExprId>) = children
                            .iter()
                            .partition(|&&c| n.is_integer() || nonnegative_on(arena, c, x, span));
                        if together.len() <= 1 {
                            apart.extend(together);
                        } else if apart.is_empty() {
                            dep.push(id);
                            continue;
                        } else {
                            let rest = arena.mul(&together);
                            let rest = arena.pow(rest, exp);
                            if walk::contains(arena, rest, x) {
                                dep.push(rest);
                            } else {
                                coeff.push(rest);
                            }
                        }
                        for c in apart {
                            let p = arena.pow(c, exp);
                            stack.push(p);
                        }
                    }
                    ExprNode::Pow(inner_base, inner_exp) => {
                        let Some(m) = as_ratio(arena, inner_exp) else {
                            dep.push(id);
                            continue;
                        };
                        let mn = &m * &n;
                        let same = n.is_integer()
                            || (m > -Rational::one() && m <= Rational::one())
                            || (is_even_integer(&m)
                                && is_even_integer(&mn)
                                && real_on(arena, inner_base, x, span))
                            || nonnegative_on(arena, inner_base, x, span);
                        if same {
                            let mn = ratio_expr(arena, &mn);
                            let flat = arena.pow(inner_base, mn);
                            stack.push(flat);
                        } else {
                            dep.push(id);
                        }
                    }
                    _ => dep.push(id),
                }
            }
            _ => dep.push(id),
        }
    }
    (coeff, dep)
}

/// Multiply a table value by the constant coefficient.
pub(super) fn with_coeff(arena: &mut Arena, coeff: &[ExprId], v: ExprId) -> ExprId {
    let mut all: Vec<ExprId> = coeff.to_vec();
    all.push(v);
    let r = arena.mul(&all);
    safe_eval(arena, r)
}

/// `x^p` → `p` (as an expression); `x` → `1`.
fn as_x_power(arena: &Arena, e: ExprId, x: ExprId) -> Option<ExprId> {
    if e == x {
        return Some(arena.one());
    }
    if let ExprNode::Pow(base, exp) = arena.node(e)
        && *base == x
        && !walk::contains(arena, *exp, x)
    {
        return Some(*exp);
    }
    None
}

/// Rational value of a numeric expression.
fn as_ratio(arena: &Arena, e: ExprId) -> Option<Q> {
    arena.as_num(e).cloned()
}

/// `cosh(arg)^{−m}` → `(true, arg, m)`, `sinh(arg)^{−m}` → `(false, arg, m)`
/// for a number `m > 0`.
fn as_hyperbolic_reciprocal(arena: &Arena, e: ExprId) -> Option<(bool, ExprId, Q)> {
    let ExprNode::Pow(base, exp) = *arena.node(e) else {
        return None;
    };
    let m = -arena.as_num(exp).filter(|r| r.is_negative())?.clone();
    match *arena.node(base) {
        ExprNode::Cosh(arg) => Some((true, arg, m)),
        ExprNode::Sinh(arg) => Some((false, arg, m)),
        _ => None,
    }
}

/// Trig kind for table matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Trig {
    Sin,
    Cos,
}

/// `sin(arg)^n` / `cos(arg)^n` → `(kind, arg, n)`; bare `sin(arg)` has `n = 1`.
fn as_trig_power(arena: &Arena, e: ExprId) -> Option<(Trig, ExprId, Q)> {
    let (inner, n) = if let ExprNode::Pow(base, exp) = arena.node(e) {
        (*base, arena.as_num(*exp)?.clone())
    } else {
        (e, Rational::one())
    };
    match arena.node(inner) {
        ExprNode::Sin(arg) => Some((Trig::Sin, *arg, n)),
        ExprNode::Cos(arg) => Some((Trig::Cos, *arg, n)),
        _ => None,
    }
}

/// `(sin(arg)^m)^n` → `(kind, arg, m·n)` for an even integer `m` (`m·n` is
/// the exponent of `|sin(arg)|` when `arg` is real); the same for `cos`.
fn as_trig_modulus_power(arena: &Arena, e: ExprId) -> Option<(Trig, ExprId, Q)> {
    let ExprNode::Pow(base, exp) = *arena.node(e) else {
        return None;
    };
    let ExprNode::Pow(..) = arena.node(base) else {
        return None;
    };
    let n = as_ratio(arena, exp)?;
    let (kind, arg, m) = as_trig_power(arena, base)?;
    is_even_integer(&m).then(|| (kind, arg, m * n))
}

/// `ln(arg)^n` → `(arg, n)`.
fn as_ln_power(arena: &Arena, e: ExprId) -> Option<(ExprId, Q)> {
    let (inner, n) = if let ExprNode::Pow(base, exp) = arena.node(e) {
        (*base, arena.as_num(*exp)?.clone())
    } else {
        (e, Rational::one())
    };
    match arena.node(inner) {
        ExprNode::Ln(arg) => Some((*arg, n)),
        _ => None,
    }
}

/// Exact `Γ(r)` for integer and half-integer `r`; a `Gamma` node otherwise.
pub(super) fn gamma_exact(arena: &mut Arena, r: &Q) -> Option<ExprId> {
    if r.is_integer() {
        if !r.is_positive() {
            return None;
        }
        let n = r.trunc().to_u64()?;
        if n > 170 {
            return None;
        }
        let mut acc = Integer::one();
        for k in 2..n {
            acc *= Integer::from(k);
        }
        return Some(arena.big_int(acc));
    }
    let two = Integer::from(2);
    if *r.denom() == two {
        // Γ(k + ½) = (2k)!/(4^k k!) √π  for k ≥ 0; use recurrence downwards.
        let twice = r.numer().clone(); // odd
        let k2 = (&twice - Integer::one()) / &two; // r = k2 + 1/2
        let k = k2.to_i64()?;
        if k.abs() > 200 {
            return None;
        }
        // Compute rational factor c with Γ(k + ½) = c √π.
        let mut c = Rational::one();
        if k >= 0 {
            for j in 0..k {
                // Γ(j + 3/2) = (j + 1/2) Γ(j + 1/2)
                c *= Rational::from_parts(Integer::from(2 * j + 1), two.clone());
            }
        } else {
            for j in 0..(-k) {
                // Γ(−j − 1/2) = Γ(−j + 1/2) / (−j − 1/2)
                c /= Rational::from_parts(Integer::from(-2 * j - 1), two.clone());
            }
        }
        let c_id = {
            let nid = arena.intern_num(c);
            arena.intern(ExprNode::Num(nid))
        };
        let pi = arena.pi();
        let sqrt_pi = arena.sqrt(pi);
        return Some(arena.mul(&[c_id, sqrt_pi]));
    }
    let r_id = {
        let nid = arena.intern_num(r.clone());
        arena.intern(ExprNode::Num(nid))
    };
    Some(arena.gamma(r_id))
}

/// `Γ(e)` for a general expression: exact when numeric, symbolic otherwise.
fn gamma_of(arena: &mut Arena, e: ExprId) -> Option<ExprId> {
    if let Some(r) = as_ratio(arena, e) {
        return gamma_exact(arena, &r);
    }
    Some(arena.gamma(e))
}

/// `B(p, q)`: `π / sin(πp)` when `p + q = 1`, exact gammas otherwise.
fn beta_of(arena: &mut Arena, p: ExprId, q: ExprId) -> Option<ExprId> {
    if let (Some(rp), Some(rq)) = (as_ratio(arena, p), as_ratio(arena, q)) {
        if !rp.is_positive() || !rq.is_positive() {
            return None;
        }
        if &rp + &rq == Rational::one() {
            let pi = arena.pi();
            let pp = arena.mul(&[p, pi]);
            let s = arena.sin(pp);
            let r = arena.div(pi, s);
            return Some(safe_eval(arena, r));
        }
    }
    let gp = gamma_of(arena, p)?;
    let gq = gamma_of(arena, q)?;
    let pq = arena.add(&[p, q]);
    let pq = safe_eval(arena, pq);
    let gpq = gamma_of(arena, pq)?;
    let num = arena.mul(&[gp, gq]);
    let r = arena.div(num, gpq);
    Some(safe_eval(arena, r))
}

/// `ζ(2k)` exactly via Bernoulli numbers.
pub(super) fn zeta_even(arena: &mut Arena, two_k: u32) -> Option<ExprId> {
    if two_k == 0 || !two_k.is_multiple_of(2) || two_k > 60 {
        return None;
    }
    let k = two_k / 2;
    let b = crate::base::bernoulli::bernoulli(two_k as usize);
    // ζ(2k) = (−1)^{k+1} B_{2k} (2π)^{2k} / (2 (2k)!)
    let mut fact = Integer::one();
    for j in 2..=two_k {
        fact *= Integer::from(j);
    }
    let sign = if k % 2 == 1 { 1 } else { -1 };
    let two_pow = Integer::from(2).pow(two_k);
    let coeff = b * Rational::from(two_pow) * Rational::from(sign)
        / Rational::from(fact * Integer::from(2));
    let c_id = {
        let nid = arena.intern_num(coeff);
        arena.intern(ExprNode::Num(nid))
    };
    let pi = arena.pi();
    let n = arena.int(two_k as i64);
    let pi_pow = arena.pow(pi, n);
    Some(arena.mul(&[c_id, pi_pow]))
}

/// Coefficients `[c₀, c₁, c₂]` of a quadratic in `x` (zero-padded).
fn quadratic_coeffs(arena: &mut Arena, e: ExprId, x: ExprId) -> Option<[ExprId; 3]> {
    let c = calculus_util::poly_coeffs_symbolic(arena, e, x)?;
    if c.len() > 3 {
        return None;
    }
    let z = arena.zero();
    Some([
        c.first().copied().unwrap_or(z),
        c.get(1).copied().unwrap_or(z),
        c.get(2).copied().unwrap_or(z),
    ])
}

/// Decompose `k + c·x^n` (exactly two terms, `k`, `c` free of `x`), for `x`
/// in `span`.
fn as_binomial_in_x(
    arena: &mut Arena,
    e: ExprId,
    x: ExprId,
    span: Span,
) -> Option<(ExprId, ExprId, Q)> {
    let terms: Vec<ExprId> = match arena.node(e).clone() {
        ExprNode::Add(ch) => ch.to_vec(),
        _ => return None,
    };
    if terms.len() != 2 {
        return None;
    }
    let mut k: Option<ExprId> = None;
    let mut cx: Option<(ExprId, Q)> = None;
    for t in terms {
        if !walk::contains(arena, t, x) {
            k = Some(t);
            continue;
        }
        // c · x^n
        let (coeff, dep) = factorize(arena, t, x, span);
        if dep.len() != 1 {
            return None;
        }
        let n = as_x_power(arena, dep[0], x)?;
        let n = as_ratio(arena, n)?;
        let c = if coeff.is_empty() {
            arena.one()
        } else {
            let m = arena.mul(&coeff);
            safe_eval(arena, m)
        };
        cx = Some((c, n));
    }
    let k = k?;
    let (c, n) = cx?;
    Some((k, c, n))
}

/// Match `f` against the known-value table for `∫ₐᵇ`.
pub(super) fn table_lookup(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    a: ExprId,
    b: ExprId,
) -> Option<ExprId> {
    let iv = classify_interval(arena, a, b);
    if iv == IntervalShape::Other {
        return None;
    }
    let span = Span { lo: a, hi: b };
    let (coeff, dep) = factorize(arena, f, x, span);
    if dep.is_empty() || dep.len() > 4 {
        return None;
    }
    let shape = Shape::new(arena, &dep, x);
    let entries: &[Entry] = match iv {
        IntervalShape::ZeroInf => &HALF_LINE_ENTRIES,
        IntervalShape::FullLine => &[entry_gaussian_full_line],
        IntervalShape::ZeroOne => &[entry_log_power, entry_beta, entry_dilogarithm],
        IntervalShape::ZeroHalfPi
        | IntervalShape::ZeroPi
        | IntervalShape::ZeroTwoPi
        | IntervalShape::NegPiPi => &[
            entry_trig_powers,
            entry_orthogonality,
            entry_recip_trig_binomial,
        ],
        IntervalShape::Other => return None,
    };
    let at = Site { x, iv, span };
    for entry in entries {
        // The value of an entry is the integral of the factors it took out:
        // with one left over it is the integral of something else.
        let mut rest = shape.clone();
        if let Some(v) = entry(arena, &mut rest, at)
            && rest.used_up().is_some()
        {
            return Some(with_coeff(arena, &coeff, v));
        }
    }
    None
}

/// The variable of integration and where it runs.
#[derive(Clone, Copy)]
struct Site {
    x: ExprId,
    iv: IntervalShape,
    span: Span,
}

/// One table entry: takes the factors that its formula accounts for out of
/// the [`Shape`] and returns the integral of their product.  An entry that
/// leaves a factor behind does not match ([`table_lookup`] looks), so an
/// entry need not know every kind of factor there is.
type Entry = fn(&mut Arena, &mut Shape, Site) -> Option<ExprId>;

/// The `x`-dependent factors of an integrand by kind; their product is the
/// integrand.  Nothing is dropped here: powers of `x` add up (`x^p·x^q =
/// x^{p+q}` for every `x ≠ 0`), so do the arguments of exponentials, and
/// every other kind is a list.  Up to 0.62 a second power of `x`
/// and a second hyperbolic reciprocal took the place of the first, and a flag
/// that one entry did not read was to say so: `∫₀¹ x·√(x²)/√(1−x²) dx` was
/// `1` for `π/4`, `∫₀^∞ x/(sinh x·cosh x) dx` was `π²/4` for `π²/8`.
#[derive(Clone, Default)]
struct Shape {
    /// exponent `p ≠ 0` of `x^p`
    x_pow: Option<ExprId>,
    /// argument of `exp(…)`
    exp_arg: Option<ExprId>,
    /// `(kind, arg, n)` of `sin(arg)^n`, `cos(arg)^n`
    trig: Vec<(Trig, ExprId, Q)>,
    /// `(kind, arg, m·n)` of `(sin(arg)^m)^n`, `(cos(arg)^m)^n` with an even
    /// `m`: `|sin(arg)|^{m·n}`, `|cos(arg)|^{m·n}` for a real `arg`
    trig_abs: Vec<(Trig, ExprId, Q)>,
    /// `(arg, n)` of `ln(arg)^n`
    ln: Vec<(ExprId, Q)>,
    /// `(kind, arg, m)` of `cosh(arg)^{−m}` / `sinh(arg)^{−m}` (true = cosh)
    hyp_recip: Vec<(bool, ExprId, Q)>,
    /// `(base, e)` of the other factors `base^e` with an `x`-free `e`
    /// (`e = 1` for a factor that is no power)
    powers: Vec<(ExprId, ExprId)>,
    /// factors with `x` in an exponent
    other: Vec<ExprId>,
}

impl Shape {
    /// Sort the dependent factors.
    fn new(arena: &mut Arena, dep: &[ExprId], x: ExprId) -> Shape {
        let mut s = Shape::default();
        let mut x_pows: Vec<ExprId> = Vec::new();
        let mut exp_args: Vec<ExprId> = Vec::new();
        for &d in dep {
            if let Some(p) = as_x_power(arena, d, x) {
                x_pows.push(p);
            } else if let ExprNode::Exp(arg) = *arena.node(d) {
                exp_args.push(arg);
            } else if let Some(t) = as_trig_power(arena, d) {
                s.trig.push(t);
            } else if let Some(t) = as_trig_modulus_power(arena, d) {
                s.trig_abs.push(t);
            } else if let Some(l) = as_ln_power(arena, d) {
                s.ln.push(l);
            } else if let Some((kind, arg, m)) = as_hyperbolic_reciprocal(arena, d) {
                s.hyp_recip.push((kind, arg, m));
            } else {
                let (base, e) = arena.as_base_exp(d);
                if walk::contains(arena, e, x) {
                    s.other.push(d);
                } else {
                    s.powers.push((base, e));
                }
            }
        }
        let mut total = |parts: Vec<ExprId>| match parts.as_slice() {
            [] => None,
            [one] => Some(*one),
            many => {
                let sum = arena.add(many);
                Some(safe_eval(arena, sum))
            }
        };
        s.x_pow = total(x_pows);
        s.exp_arg = total(exp_args);
        s.x_pow = s.x_pow.filter(|&p| !arena.is_zero_structural(p));
        s
    }

    /// The exponent of `x`; 0 without a power of `x`.
    fn take_x_pow(&mut self, arena: &Arena) -> ExprId {
        self.x_pow.take().unwrap_or(arena.zero())
    }

    /// `(base, m)` of one factor `base^{−m}` with a number `m > 0`.
    fn take_reciprocal(&mut self, arena: &Arena) -> Option<(ExprId, Q)> {
        let is_reciprocal =
            |&(_, e): &(ExprId, ExprId)| arena.as_num(e).is_some_and(Rational::is_negative);
        let k = self.powers.iter().position(is_reciprocal)?;
        let (base, e) = self.powers.remove(k);
        Some((base, -as_ratio(arena, e)?))
    }

    /// `Some` when every factor has been taken.  An entry asks before its
    /// own work; that the answer counts is not left to it.
    fn used_up(&self) -> Option<()> {
        let Shape {
            x_pow,
            exp_arg,
            trig,
            trig_abs,
            ln,
            hyp_recip,
            powers,
            other,
        } = self;
        (x_pow.is_none()
            && exp_arg.is_none()
            && trig.is_empty()
            && trig_abs.is_empty()
            && ln.is_empty()
            && hyp_recip.is_empty()
            && powers.is_empty()
            && other.is_empty())
        .then_some(())
    }
}

/// Extract `α` from a purely linear argument `α·x` (no constant term).
pub(super) fn pure_linear_coeff(arena: &mut Arena, arg: ExprId, x: ExprId) -> Option<ExprId> {
    let lin = calculus_util::linear_coeffs_exact(arena, arg, x)?;
    if !arena.is_zero_structural(lin.intercept) {
        return None;
    }
    Some(lin.slope)
}

/// Build `Num` from a rational.
fn ratio_expr(arena: &mut Arena, r: &Q) -> ExprId {
    let nid = arena.intern_num(r.clone());
    arena.intern(ExprNode::Num(nid))
}

/// `p + 1`, evaluated.
fn plus_one(arena: &mut Arena, p: ExprId) -> ExprId {
    let one = arena.one();
    let p1 = arena.add(&[p, one]);
    safe_eval(arena, p1)
}

/// The table for `∫₀^∞`: each entry is independent, so a failed structural
/// match inside one entry never prevents the next from being tried.
const HALF_LINE_ENTRIES: [Entry; 10] = [
    entry_exp_linear,
    entry_exp_gaussian,
    entry_fresnel,
    entry_trig_over_power,
    entry_bessel_power,
    entry_algebraic_beta,
    entry_trig_over_quadratic,
    entry_ln_over_quadratic,
    entry_bose_fermi,
    entry_hyperbolic_recip,
];

/// `x^p e^{−a x + c}` → `e^c Γ(p+1)/a^{p+1}`;
/// `e^{−a x} sin(bx)` → `b/(a²+b²)`;  `e^{−a x} cos(bx)` → `a/(a²+b²)`;
/// `e^{−a x} sin(bx)/x` → `atan(b/a)`   (all with `a > 0`).
fn entry_exp_linear(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let arg = s.exp_arg.take()?;
    let p = s.take_x_pow(arena);
    let trig = s.trig.pop();
    s.used_up()?;
    let [c0, c1, c2] = quadratic_coeffs(arena, arg, x)?;
    if !arena.is_zero_structural(c2) {
        return None;
    }
    let e_c0 = arena.exp(c0);
    let a = arena.neg(c1);
    let a = safe_eval(arena, a);
    if !is_positive(arena, a) {
        return None;
    }
    let Some((kind, targ, n)) = trig else {
        let p1 = plus_one(arena, p);
        if !is_positive(arena, p1) {
            return None;
        }
        let g = gamma_of(arena, p1)?;
        let neg_p1 = arena.neg(p1);
        let a_pow = arena.pow(a, neg_p1);
        return Some(arena.mul(&[e_c0, g, a_pow]));
    };
    if n != Rational::one() {
        return None;
    }
    let bcoef = pure_linear_coeff(arena, targ, x)?;
    // e^{−ax} sin(bx) converges only for a > |Im b|: ask for a real b.
    if !is_real(arena, bcoef) {
        return None;
    }
    if arena.is_zero_structural(p) {
        let a2 = arena.mul(&[a, a]);
        let b2 = arena.mul(&[bcoef, bcoef]);
        let denom = arena.add(&[a2, b2]);
        let num = match kind {
            Trig::Sin => bcoef,
            Trig::Cos => a,
        };
        let r = arena.div(num, denom);
        return Some(arena.mul(&[e_c0, r]));
    }
    if kind == Trig::Sin && p == arena.neg_one() {
        let r = arena.div(bcoef, a);
        let at = arena.atan(r);
        return Some(arena.mul(&[e_c0, at]));
    }
    None
}

/// `x^p e^{−a x² + c}` → `e^c Γ((p+1)/2) / (2 a^{(p+1)/2})`;
/// `e^{−a x²} cos(bx)` → `½ √(π/a) e^{−b²/(4a)}`   (`a > 0`).
fn entry_exp_gaussian(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let arg = s.exp_arg.take()?;
    let p = s.take_x_pow(arena);
    let trig = s.trig.pop();
    s.used_up()?;
    let [c0, c1, c2] = quadratic_coeffs(arena, arg, x)?;
    if arena.is_zero_structural(c2) || !arena.is_zero_structural(c1) {
        return None;
    }
    let e_c0 = arena.exp(c0);
    let a = arena.neg(c2);
    let a = safe_eval(arena, a);
    if !is_positive(arena, a) {
        return None;
    }
    let half = arena.rational(1, 2);
    let Some((kind, targ, n)) = trig else {
        let p1 = plus_one(arena, p);
        if !is_positive(arena, p1) {
            return None;
        }
        let s_arg = arena.mul(&[half, p1]);
        let s_arg = safe_eval(arena, s_arg);
        let g = gamma_of(arena, s_arg)?;
        let neg_s = arena.neg(s_arg);
        let a_pow = arena.pow(a, neg_s);
        return Some(arena.mul(&[e_c0, half, g, a_pow]));
    };
    if !arena.is_zero_structural(p) || kind != Trig::Cos || n != Rational::one() {
        return None;
    }
    let bcoef = pure_linear_coeff(arena, targ, x)?;
    let pi = arena.pi();
    let pi_over_a = arena.div(pi, a);
    let root = arena.sqrt(pi_over_a);
    let b2 = arena.mul(&[bcoef, bcoef]);
    let four = arena.int(4);
    let four_a = arena.mul(&[four, a]);
    let ratio = arena.div(b2, four_a);
    let neg = arena.neg(ratio);
    let e = arena.exp(neg);
    Some(arena.mul(&[e_c0, half, root, e]))
}

/// Fresnel: `sin(c x²)`, `cos(c x²)` → `½ √(π/(2|c|))` (sign of `c` for sin).
fn entry_fresnel(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (kind, targ, n) = s.trig.pop()?;
    s.used_up()?;
    if n != Rational::one() {
        return None;
    }
    let [c0, c1, c2] = quadratic_coeffs(arena, targ, x)?;
    if !arena.is_zero_structural(c0) || !arena.is_zero_structural(c1) {
        return None;
    }
    let c_sign = sign_of(arena, c2)?;
    if c_sign == Ordering::Equal {
        return None;
    }
    let abs_c = arena.abs(c2);
    let two = arena.int(2);
    let two_c = arena.mul(&[two, abs_c]);
    let pi = arena.pi();
    let ratio = arena.div(pi, two_c);
    let root = arena.sqrt(ratio);
    let half = arena.rational(1, 2);
    let v = arena.mul(&[half, root]);
    if kind == Trig::Sin && c_sign == Ordering::Less {
        return Some(arena.neg(v));
    }
    Some(v)
}

/// `sin(bx)/x` → `(π/2) sign(b)`;  `sin²(bx)/x²` → `π|b|/2`;
/// `x^p sin(bx)` → `Γ(p+1) sin(π(p+1)/2)/b^{p+1}` (−2 < p < 0, non-integer);
/// `x^p cos(bx)` → `Γ(p+1) cos(π(p+1)/2)/b^{p+1}` (−1 < p < 0, non-integer).
fn entry_trig_over_power(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (kind, targ, n) = s.trig.pop()?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    let bcoef = pure_linear_coeff(arena, targ, x)?;
    // sin(bx) grows like e^{|Im b| x}: every entry needs a real b.
    if !is_real(arena, bcoef) {
        return None;
    }
    let two = Rational::from(2);
    let pi = arena.pi();
    let half = arena.rational(1, 2);
    if kind == Trig::Sin && n == Rational::one() && p == arena.neg_one() {
        let sg = arena.sign(bcoef);
        return Some(arena.mul(&[half, pi, sg]));
    }
    if kind == Trig::Sin && n == two && p == arena.int(-2) {
        let ab = arena.abs(bcoef);
        return Some(arena.mul(&[half, pi, ab]));
    }
    if n != Rational::one() || !is_positive(arena, bcoef) {
        return None;
    }
    let pr = as_ratio(arena, p)?;
    if pr.is_integer() {
        return None;
    }
    let lower = if kind == Trig::Sin { -2 } else { -1 };
    if pr <= lower || pr >= Rational::zero() {
        return None;
    }
    let p1 = plus_one(arena, p);
    let g = gamma_of(arena, p1)?;
    let ang = arena.mul(&[half, pi, p1]);
    let tr = match kind {
        Trig::Sin => arena.sin(ang),
        Trig::Cos => arena.cos(ang),
    };
    let neg_p1 = arena.neg(p1);
    let b_pow = arena.pow(bcoef, neg_p1);
    Some(arena.mul(&[g, tr, b_pow]))
}

/// `x^p J_ν(bx)` → `2^p Γ((1+ν+p)/2)/(Γ((1+ν−p)/2) b^{p+1})` for `b > 0` and
/// numbers `ν ≥ 0`, `−ν−1 < p < 1/2` (Weber; DLMF 10.22.43): `J_ν(bx)` →
/// `1/b`.  Up to 0.63 `∫₀^∞ J₀(x) dx` had no value.
fn entry_bessel_power(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let (base, e) = s.powers.pop()?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    if e != arena.one() {
        return None;
    }
    let ExprNode::Lib(LibFn::BesselJ, args) = arena.node(base) else {
        return None;
    };
    let &[order, arg] = args.as_slice() else {
        return None;
    };
    let nu = as_ratio(arena, order).filter(|nu| !nu.is_negative())?;
    let pr = as_ratio(arena, p)?;
    let b = pure_linear_coeff(arena, arg, at.x)?;
    let one = Q::one();
    let half = Q::from_parts(Integer::one(), Integer::from(2));
    if !is_positive(arena, b) || pr <= -(&nu + &one) || pr >= half {
        return None;
    }
    let above = ratio_expr(arena, &((&one + &nu + &pr) * &half));
    let below = ratio_expr(arena, &((&one + &nu - &pr) * &half));
    let (above, below) = (gamma_of(arena, above)?, gamma_of(arena, below)?);
    let ratio = arena.div(above, below);
    let two = arena.int(2);
    let two_pow = arena.pow(two, p);
    let p1 = plus_one(arena, p);
    let neg_p1 = arena.neg(p1);
    let b_pow = arena.pow(b, neg_p1);
    Some(arena.mul(&[two_pow, ratio, b_pow]))
}

/// `x^p (k + c x^n)^{−m}` → `(1/n) k^{s−m} c^{−s} B(s, m−s)` with
/// `s = (p+1)/n`, `0 < s < m`, `k, c > 0`.
fn entry_algebraic_beta(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (base, m) = s.take_reciprocal(arena)?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    let (k, c, n) = as_binomial_in_x(arena, base, x, at.span)?;
    if !n.is_positive() || !is_positive(arena, k) || !is_positive(arena, c) {
        return None;
    }
    let pr = as_ratio(arena, p)?;
    let s_val = (pr + Rational::one()) / n.clone();
    if !s_val.is_positive() || s_val >= m {
        return None;
    }
    let s_id = ratio_expr(arena, &s_val);
    let m_minus_s = ratio_expr(arena, &(m.clone() - s_val.clone()));
    let beta = beta_of(arena, s_id, m_minus_s)?;
    let inv_n = ratio_expr(arena, &(Rational::one() / n));
    let k_exp = ratio_expr(arena, &(s_val.clone() - m));
    let k_pow = arena.pow(k, k_exp);
    let c_exp = ratio_expr(arena, &(-s_val));
    let c_pow = arena.pow(c, c_exp);
    Some(arena.mul(&[inv_n, k_pow, c_pow, beta]))
}

/// `cos(bx)/(c x² + k)` → `π e^{−ab}/(2ac)`;  `x sin(bx)/(c x² + k)` →
/// `π e^{−ab}/(2c)` with `a = √(k/c)`, `b > 0`.
fn entry_trig_over_quadratic(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (base, m) = s.take_reciprocal(arena)?;
    let (kind, targ, tn) = s.trig.pop()?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    if m != Rational::one() {
        return None;
    }
    let (k, c, n) = as_binomial_in_x(arena, base, x, at.span)?;
    let two = Rational::from(2);
    if n != two || !is_positive(arena, k) || !is_positive(arena, c) {
        return None;
    }
    if tn != Rational::one() {
        return None;
    }
    let bcoef = pure_linear_coeff(arena, targ, x)?;
    if !is_positive(arena, bcoef) {
        return None;
    }
    let k_over_c = arena.div(k, c);
    let a_val = arena.sqrt(k_over_c);
    let ab = arena.mul(&[a_val, bcoef]);
    let neg_ab = arena.neg(ab);
    let e = arena.exp(neg_ab);
    let half = arena.rational(1, 2);
    let pi = arena.pi();
    let neg_one = arena.neg_one();
    let inv_c = arena.pow(c, neg_one);
    let one = arena.one();
    match kind {
        Trig::Cos if arena.is_zero_structural(p) => {
            let inv_a = arena.pow(a_val, neg_one);
            Some(arena.mul(&[half, pi, e, inv_a, inv_c]))
        }
        Trig::Sin if p == one => Some(arena.mul(&[half, pi, e, inv_c])),
        _ => None,
    }
}

/// `ln(x)/(c x² + k)` → `π ln(k/c) / (4 √(kc))`.
fn entry_ln_over_quadratic(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (larg, ln_n) = s.ln.pop()?;
    let (base, m) = s.take_reciprocal(arena)?;
    s.used_up()?;
    if larg != x || ln_n != Rational::one() || m != Rational::one() {
        return None;
    }
    let (k, c, n) = as_binomial_in_x(arena, base, x, at.span)?;
    let two = Rational::from(2);
    if n != two || !is_positive(arena, k) || !is_positive(arena, c) {
        return None;
    }
    let kc = arena.mul(&[k, c]);
    let root = arena.sqrt(kc);
    let four = arena.int(4);
    let denom = arena.mul(&[four, root]);
    let k_over_c = arena.div(k, c);
    let l = arena.ln(k_over_c);
    let pi = arena.pi();
    let num = arena.mul(&[pi, l]);
    Some(arena.div(num, denom))
}

/// Bose–Einstein / Fermi–Dirac: `x^s/(e^{ax} − 1)` → `Γ(s+1) ζ(s+1)/a^{s+1}`,
/// `x^s/(e^{ax} + 1)` → `(1 − 2^{−s}) Γ(s+1) ζ(s+1)/a^{s+1}` for odd `s`.
fn entry_bose_fermi(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (base, m) = s.take_reciprocal(arena)?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    if m != Rational::one() {
        return None;
    }
    let terms: Vec<ExprId> = match arena.node(base).clone() {
        ExprNode::Add(ch) if ch.len() == 2 => ch.to_vec(),
        _ => return None,
    };
    let mut exp_arg = None;
    let mut const_term = None;
    for t in terms {
        if let ExprNode::Exp(arg) = arena.node(t).clone()
            && walk::contains(arena, arg, x)
        {
            exp_arg = Some(arg);
        } else if !walk::contains(arena, t, x) {
            const_term = Some(t);
        }
    }
    let (arg, kterm) = (exp_arg?, const_term?);
    let kr = as_ratio(arena, kterm)?;
    let fermi = if kr == Rational::one() {
        true
    } else if kr == -Rational::one() {
        false
    } else {
        return None;
    };
    let alpha = pure_linear_coeff(arena, arg, x)?;
    if !is_positive(arena, alpha) {
        return None;
    }
    let sr = as_ratio(arena, p)?;
    if !sr.is_integer() || !sr.is_positive() {
        return None;
    }
    let s_int = sr.trunc().to_u32()?;
    let zeta = zeta_even(arena, s_int + 1)?;
    let g = gamma_exact(arena, &(sr + Rational::one()))?;
    let p1 = plus_one(arena, p);
    let neg_s1 = arena.neg(p1);
    let a_pow = arena.pow(alpha, neg_s1);
    let mut parts = vec![g, zeta, a_pow];
    if fermi {
        let two_pow = Rational::from_parts(Integer::one(), Integer::from(2).pow(s_int));
        let factor = ratio_expr(arena, &(Rational::one() - two_pow));
        parts.push(factor);
    }
    Some(arena.mul(&parts))
}

/// `1/cosh(ax)` → `π/(2a)`;  `x/sinh(ax)` → `π²/(4a²)`;
/// `x/(sinh(ax)·cosh(ax))` → `π²/(8a²)`   (`a > 0`).
fn entry_hyperbolic_recip(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (mut is_cosh, harg, m) = s.hyp_recip.pop()?;
    let second = s.hyp_recip.pop();
    let p = s.take_x_pow(arena);
    s.used_up()?;
    if m != Rational::one() {
        return None;
    }
    let mut alpha = pure_linear_coeff(arena, harg, x)?;
    let mut scale = arena.one();
    if let Some((second_is_cosh, arg, m)) = second {
        // sinh u·cosh u = sinh(2u)/2
        if arg != harg || second_is_cosh == is_cosh || m != Rational::one() {
            return None;
        }
        is_cosh = false;
        scale = arena.int(2);
        alpha = arena.mul(&[scale, alpha]);
        alpha = safe_eval(arena, alpha);
    }
    if !is_positive(arena, alpha) {
        return None;
    }
    let pi = arena.pi();
    let one = arena.one();
    if is_cosh && arena.is_zero_structural(p) {
        let two = arena.int(2);
        let two_a = arena.mul(&[two, alpha]);
        return Some(arena.div(pi, two_a));
    }
    if !is_cosh && p == one {
        let pi2 = arena.mul(&[pi, pi]);
        let four = arena.int(4);
        let a2 = arena.mul(&[alpha, alpha]);
        let denom = arena.mul(&[four, a2]);
        let v = arena.div(pi2, denom);
        return Some(arena.mul(&[scale, v]));
    }
    None
}

/// Table for `∫₋∞^∞`: `e^{−a x² + b x + c}` and `x` times it (`a > 0`).
/// Otherwise even integrands reduce to twice the half-line table (odd ones
/// are handled by the parity shortcut).
fn entry_gaussian_full_line(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let arg = s.exp_arg.take()?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    let [c0, c1, c2] = quadratic_coeffs(arena, arg, at.x)?;
    let a = arena.neg(c2);
    let a = safe_eval(arena, a);
    if !is_positive(arena, a) {
        return None;
    }
    // ∫ e^{−a x² + c1 x + c0} = √(π/a) e^{c0 + c1²/(4a)}
    let pi = arena.pi();
    let pi_over_a = arena.div(pi, a);
    let root = arena.sqrt(pi_over_a);
    let c1_sq = arena.mul(&[c1, c1]);
    let four_a = {
        let four = arena.int(4);
        arena.mul(&[four, a])
    };
    let shift = arena.div(c1_sq, four_a);
    let e_arg = arena.add(&[c0, shift]);
    let e = arena.exp(e_arg);
    if arena.is_zero_structural(p) {
        return Some(arena.mul(&[root, e]));
    }
    // x e^{−a x² + c1 x + c0} = (c1/(2a)) √(π/a) e^{…}
    if p == arena.one() {
        let two_a = {
            let two = arena.int(2);
            arena.mul(&[two, a])
        };
        let mean = arena.div(c1, two_a);
        return Some(arena.mul(&[mean, root, e]));
    }
    None
}

/// `∫₀¹ x^p ln(x)^n` → `(−1)^n n! / (p+1)^{n+1}` for a natural `n`, `p > −1`.
fn entry_log_power(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let (larg, n) = s.ln.pop()?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    let p_plus_1 = plus_one(arena, p);
    if larg != at.x || !n.is_integer() || !n.is_positive() || !is_positive(arena, p_plus_1) {
        return None;
    }
    let ni = n.trunc().to_u32()?;
    if ni > 40 {
        return None;
    }
    let mut fact = Integer::one();
    for j in 2..=ni {
        fact *= Integer::from(j);
    }
    let sign = if ni % 2 == 0 { 1 } else { -1 };
    let c = ratio_expr(arena, &Rational::from(fact * Integer::from(sign)));
    let neg_n1 = arena.int(-(ni as i64) - 1);
    let denom = arena.pow(p_plus_1, neg_n1);
    Some(arena.mul(&[c, denom]))
}

/// `∫₀¹ x^p (β − β x^n)^q` → `β^q B((p+1)/n, q+1)/n` for `β > 0`, `p, q > −1`
/// (`q = 1` for a bare sum).
fn entry_beta(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let (base, q) = s.powers.pop()?;
    let p = s.take_x_pow(arena);
    s.used_up()?;
    let coeffs = calculus_util::poly_coeffs_symbolic(arena, base, at.x)?;
    let n = coeffs.len().checked_sub(1).filter(|&n| n >= 1)?;
    if !coeffs[1..n].iter().all(|&c| arena.is_zero_structural(c)) {
        return None;
    }
    let beta_c = coeffs[0];
    let neg_lead = arena.neg(coeffs[n]);
    let neg_lead = safe_eval(arena, neg_lead);
    if cmp_points(arena, beta_c, neg_lead) != Some(Ordering::Equal) || !is_positive(arena, beta_c) {
        return None;
    }
    let p_plus_1 = plus_one(arena, p);
    let q_plus_1 = plus_one(arena, q);
    if !is_positive(arena, q_plus_1) || !is_positive(arena, p_plus_1) {
        return None;
    }
    let inv_n = ratio_expr(
        arena,
        &Rational::from_parts(Integer::one(), Integer::from(n)),
    );
    let s_arg = arena.mul(&[inv_n, p_plus_1]);
    let s_arg = safe_eval(arena, s_arg);
    let b = beta_of(arena, s_arg, q_plus_1)?;
    let beta_pow = arena.pow(beta_c, q);
    Some(arena.mul(&[inv_n, beta_pow, b]))
}

/// Dilogarithm-type: `∫₀¹ ln(L₁)/L₂` with linear/quadratic `L`.
fn entry_dilogarithm(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let x = at.x;
    let (larg, n) = s.ln.pop()?;
    // The denominator is either a reciprocal factor or a bare x⁻¹.
    let base = match s.take_reciprocal(arena) {
        Some((base, m)) if m == Rational::one() => base,
        Some(_) => return None,
        None if s.take_x_pow(arena) == arena.neg_one() => x,
        None => return None,
    };
    s.used_up()?;
    if n != Rational::one() {
        return None;
    }
    // Classify the log argument: x, 1−x, 1+x.
    #[derive(PartialEq, Clone, Copy)]
    enum L {
        X,
        OneMinusX,
        OnePlusX,
    }
    let classify = |arena: &mut Arena, e: ExprId| -> Option<(L, ExprId)> {
        if e == x {
            return Some((L::X, arena.one()));
        }
        let c = calculus_util::poly_coeffs_symbolic(arena, e, x)?;
        match c.len() {
            2 => {
                let c0 = as_ratio(arena, c[0])?;
                let c1 = as_ratio(arena, c[1])?;
                if c0.is_zero() {
                    // c1 x
                    return Some((L::X, c[1]));
                }
                if c0 == -c1.clone() {
                    return Some((L::OneMinusX, c[0]));
                }
                if c0 == c1 {
                    return Some((L::OnePlusX, c[0]));
                }
                None
            }
            _ => None,
        }
    };
    let (lk, lscale) = classify(arena, larg)?;
    if !arena.is_one_structural(lscale) && lk != L::X {
        return None; // ln(k(1−x)) splits into ln k + ln(1−x); skip
    }
    // Denominator: k·x, k(1−x), k(1+x), k(1−x²)
    let dc = calculus_util::poly_coeffs_symbolic(arena, base, x)?;
    let pi = arena.pi();
    let pi2 = arena.mul(&[pi, pi]);
    let value_over = |arena: &mut Arena, num: i64, den: i64, k: ExprId| -> Option<ExprId> {
        let r = arena.rational(num, den);
        let v = arena.mul(&[r, pi2]);
        let out = arena.div(v, k);
        Some(safe_eval(arena, out))
    };
    match dc.len() {
        2 => {
            let d0 = as_ratio(arena, dc[0])?;
            let d1 = as_ratio(arena, dc[1])?;
            if d0.is_zero() {
                // ln(L)/(k x)
                let k = dc[1];
                return match lk {
                    L::OneMinusX => value_over(arena, -1, 6, k),
                    L::OnePlusX => value_over(arena, 1, 12, k),
                    L::X => None, // divergent (ln²)
                };
            }
            if d0 == -d1.clone() {
                // k(1 − x)
                let k = dc[0];
                return match lk {
                    L::X => {
                        if arena.is_one_structural(lscale) {
                            value_over(arena, -1, 6, k)
                        } else {
                            None
                        }
                    }
                    L::OnePlusX => {
                        // ∫₀¹ ln(1+x)/(1−x) diverges
                        None
                    }
                    L::OneMinusX => None, // divergent
                };
            }
            if d0 == d1 {
                // k(1 + x)
                let k = dc[0];
                return match lk {
                    L::X if arena.is_one_structural(lscale) => value_over(arena, -1, 12, k),
                    _ => None,
                };
            }
            None
        }
        3 => {
            let d0 = as_ratio(arena, dc[0])?;
            let d1 = as_ratio(arena, dc[1])?;
            let d2 = as_ratio(arena, dc[2])?;
            if d1.is_zero() && d0 == -d2.clone() && lk == L::X && arena.is_one_structural(lscale) {
                // ln(x)/(k(1 − x²)) → −π²/(8k)
                let k = dc[0];
                return value_over(arena, -1, 8, k);
            }
            None
        }
        _ => None,
    }
}

/// Double factorial `n!!` (with `(−1)!! = 0!! = 1`).
fn double_factorial(n: i64) -> Integer {
    let mut acc = Integer::one();
    let mut k = n;
    while k > 1 {
        acc *= Integer::from(k);
        k -= 2;
    }
    acc
}

/// Wallis: `∫₀^{π/2} sin^m cos^n = ((m−1)!!(n−1)!!/(m+n)!!) · (π/2 if m, n even)`
/// for non-negative integers; `½ B((m+1)/2, (n+1)/2)` otherwise (m, n > −1).
fn wallis(arena: &mut Arena, m: &Q, n: &Q) -> Option<ExprId> {
    if m.is_integer() && n.is_integer() && !m.is_negative() && !n.is_negative() {
        let mi = m.trunc().to_i64()?;
        let ni = n.trunc().to_i64()?;
        if mi + ni > 400 {
            return None;
        }
        let num = double_factorial(mi - 1) * double_factorial(ni - 1);
        let den = double_factorial(mi + ni);
        let r = Rational::from_parts(num, den);
        let r_id = ratio_expr(arena, &r);
        if mi % 2 == 0 && ni % 2 == 0 {
            let half = arena.rational(1, 2);
            let pi = arena.pi();
            return Some(arena.mul(&[r_id, half, pi]));
        }
        return Some(r_id);
    }
    let one = Rational::one();
    let two = Rational::from(2);
    let mp = (m + &one) / &two;
    let np = (n + &one) / &two;
    if !mp.is_positive() || !np.is_positive() {
        return None;
    }
    let mp_id = ratio_expr(arena, &mp);
    let np_id = ratio_expr(arena, &np);
    let b = beta_of(arena, mp_id, np_id)?;
    let half = arena.rational(1, 2);
    Some(arena.mul(&[half, b]))
}

/// On `[0, π/2]`, `[0, π]`, `[0, 2π]`, `[−π, π]`: powers of `sin(kx)`,
/// `cos(kx)`, `|sin(kx)|`, `|cos(kx)|` with one integer `k ≠ 0` (`k = 1` on
/// `[0, π/2]`).
fn entry_trig_powers(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let Site { x, iv, .. } = at;
    let trig = std::mem::take(&mut s.trig);
    let moduli = std::mem::take(&mut s.trig_abs);
    s.used_up()?;
    let arg = trig.first().or(moduli.first())?.1;
    if trig.iter().chain(&moduli).any(|&(_, a, _)| a != arg) {
        return None;
    }
    let k = if arg == x {
        1
    } else {
        let k = pure_linear_coeff(arena, arg, x)?;
        let k = as_ratio(arena, k)?;
        k.is_integer()
            .then(|| k.trunc().to_i64())
            .flatten()
            .filter(|&k| k != 0)?
    };
    // sin^m·cos^n without the moduli: they decide the sign.
    let exponents = |factors: &[(Trig, ExprId, Q)]| {
        let (mut m, mut n) = (Rational::zero(), Rational::zero());
        for (kind, _, r) in factors {
            match kind {
                Trig::Sin => m += r,
                Trig::Cos => n += r,
            }
        }
        (m, n)
    };
    let (m, n) = exponents(&trig);
    let (m_abs, n_abs) = exponents(&moduli);
    let (m_all, n_all) = (&m + m_abs, &n + n_abs);
    let neg_one = -Rational::one();
    if m_all <= neg_one || n_all <= neg_one {
        return None;
    }
    // Each on its own: `cos x·sin(x)^(−9/10)` is odd about π/2 (up to 0.62
    // its integral over [0, π] was 20, not 0).
    let m_odd = m.is_integer() && !is_even_integer(&m);
    let n_odd = n.is_integer() && !is_even_integer(&n);
    let times = |arena: &mut Arena, c: Q| {
        let w = wallis(arena, &m_all, &n_all)?;
        let c = ratio_expr(arena, &c);
        Some(arena.mul(&[c, w]))
    };
    let q = |n: i64, d: i64| Rational::from_parts(Integer::from(n), Integer::from(d));
    match iv {
        IntervalShape::ZeroHalfPi if k == 1 => wallis(arena, &m_all, &n_all),
        IntervalShape::ZeroPi => {
            // cos changes sign on (π/2, π), sin(kx) on (0, π) for k ≠ 1:
            // need integer powers there.
            if !n.is_integer() || (k != 1 && !m.is_integer()) {
                return None;
            }
            if n_odd {
                return Some(arena.zero());
            }
            if m_odd {
                // ∫₀^π sinᵐ(kx) = (1/k) Σⱼ (−1)ʲ ∫₀^π sinᵐ: zero for even
                // k, W_π/k for odd k.
                if k % 2 == 0 {
                    return Some(arena.zero());
                }
                return times(arena, q(2, k));
            }
            // Of period π in u = kx: the value for k = 1.
            times(arena, q(2, 1))
        }
        IntervalShape::ZeroTwoPi | IntervalShape::NegPiPi => {
            if !m.is_integer() || !n.is_integer() {
                return None;
            }
            if m_odd || n_odd {
                return Some(arena.zero());
            }
            times(arena, q(4, 1))
        }
        _ => None,
    }
}

/// Orthogonality over a (half) period: `sin(mx)sin(nx)`, `cos(mx)cos(nx)`,
/// `sin(mx)cos(nx)`.
fn entry_orthogonality(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let Site { x, iv, .. } = at;
    let (k2, a2, n2) = s.trig.pop()?;
    let (k1, a1, n1) = s.trig.pop()?;
    s.used_up()?;
    if n1 != Rational::one() || n2 != Rational::one() {
        return None;
    }
    let m1 = pure_linear_coeff(arena, a1, x)?;
    let m2 = pure_linear_coeff(arena, a2, x)?;
    let m1 = as_ratio(arena, m1)?;
    let m2 = as_ratio(arena, m2)?;
    if !m1.is_integer() || !m2.is_integer() {
        return None;
    }
    let (mi, ni) = (m1.trunc().to_i64()?, m2.trunc().to_i64()?);
    if mi == 0 || ni == 0 {
        return None;
    }
    let pi = arena.pi();
    let same_kind = k1 == k2;
    match iv {
        IntervalShape::ZeroTwoPi | IntervalShape::NegPiPi => {
            if !same_kind {
                return Some(arena.zero());
            }
            if mi.abs() == ni.abs() {
                // sin·sin: π·sign(mn); cos·cos: π
                if k1 == Trig::Sin && (mi > 0) != (ni > 0) {
                    return Some(arena.neg(pi));
                }
                return Some(pi);
            }
            Some(arena.zero())
        }
        IntervalShape::ZeroPi => {
            if same_kind {
                if mi.abs() == ni.abs() {
                    let half = arena.rational(1, 2);
                    let v = arena.mul(&[half, pi]);
                    if k1 == Trig::Sin && (mi > 0) != (ni > 0) {
                        return Some(arena.neg(v));
                    }
                    return Some(v);
                }
                return Some(arena.zero());
            }
            // sin(m x) cos(n x) on [0, π]: (1 − (−1)^{m+n}) m/(m² − n²)
            let (sm, cn) = if k1 == Trig::Sin { (mi, ni) } else { (ni, mi) };
            if sm.abs() == cn.abs() {
                return Some(arena.zero());
            }
            if (sm + cn) % 2 == 0 {
                return Some(arena.zero());
            }
            let r = Rational::from_parts(Integer::from(2 * sm), Integer::from(sm * sm - cn * cn));
            Some(ratio_expr(arena, &r))
        }
        _ => None,
    }
}

/// `1/(a + b cos x)^m`, `1/(a + b sin x)^m` for `m = 1, 2` on a full period
/// (with `cos` also on `[0, π]`), `a > |b|`.
fn entry_recip_trig_binomial(arena: &mut Arena, s: &mut Shape, at: Site) -> Option<ExprId> {
    let Site { x, iv, span } = at;
    let (base, m) = s.take_reciprocal(arena)?;
    s.used_up()?;
    let terms: Vec<ExprId> = match arena.node(base).clone() {
        ExprNode::Add(ch) if ch.len() >= 2 => ch.to_vec(),
        _ => return None,
    };
    // The constant part may be a sum (`b + 1 + cos x`).
    let free: Vec<ExprId> = terms
        .iter()
        .copied()
        .filter(|&t| !walk::contains(arena, t, x))
        .collect();
    if free.is_empty() || terms.len() - free.len() != 1 {
        return None;
    }
    let a_c: Option<ExprId> = Some(arena.add(&free));
    let mut b_c: Option<(ExprId, Trig)> = None;
    for t in terms {
        if !walk::contains(arena, t, x) {
            continue;
        }
        let (coeff, d) = factorize(arena, t, x, span);
        if d.len() != 1 {
            return None;
        }
        let (kind, arg, n) = as_trig_power(arena, d[0])?;
        if arg != x || n != Rational::one() {
            return None;
        }
        let bc = if coeff.is_empty() {
            arena.one()
        } else {
            let mm = arena.mul(&coeff);
            safe_eval(arena, mm)
        };
        b_c = Some((bc, kind));
    }
    let (a_c, (b_c, kind)) = (a_c?, b_c?);
    // Need a > |b|.
    let abs_b = arena.abs(b_c);
    let diff_ab = arena.sub(a_c, abs_b);
    let diff_ab = safe_eval(arena, diff_ab);
    if !is_positive(arena, diff_ab) {
        return None;
    }
    let a2 = arena.mul(&[a_c, a_c]);
    let b2 = arena.mul(&[b_c, b_c]);
    let disc = arena.sub(a2, b2);
    let pi = arena.pi();
    let full = match iv {
        IntervalShape::ZeroTwoPi | IntervalShape::NegPiPi => true,
        IntervalShape::ZeroPi if kind == Trig::Cos => false,
        _ => return None,
    };
    if m == Rational::one() {
        // 2π/√(a²−b²)   (π/√(a²−b²) on [0, π] for cos)
        let root = arena.sqrt(disc);
        let c = if full { arena.int(2) } else { arena.one() };
        let num = arena.mul(&[c, pi]);
        return Some(arena.div(num, root));
    }
    if m == 2 {
        // 2π a/(a²−b²)^{3/2}
        let e = arena.rational(-3, 2);
        let pw = arena.pow(disc, e);
        let c = if full { arena.int(2) } else { arena.one() };
        return Some(arena.mul(&[c, pi, a_c, pw]));
    }
    None
}
