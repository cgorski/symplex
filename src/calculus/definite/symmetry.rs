//! Integrals that are zero by symmetry (part of [`definite`](super)).

use super::*;
use crate::base::budget;

/// How many times [`zero_by_symmetry`] halves the range of an even integrand:
/// `cos(3x)·√(cos²x)` over `[−2π, 2π]` is even about 0 and about `π`, and odd
/// about `3π/2` on what is left.
const MAX_HALVINGS: usize = 4;

/// The most terms of an integrand multiplied out for which
/// [`zero_by_symmetry`] asks the simplifier ([`parity`]).  The mean of a
/// Student t with 857 degrees of freedom between −58 and −1/4 has millions
/// about its middle (degree 858).
const MAX_EXPANDED_TERMS: u64 = 500;

/// Is `∫ₐᵇ f dx = 0` because `f` is odd about the middle `m` of the range,
/// `f(m + t) = −f(m − t)`, or even about it and odd about the middle of the
/// half?  Asked when no antiderivative gave the value: none is needed.
///
/// Samples must leave the symmetry open ([`symmetry_at_samples`]).  Then three
/// things are proved, and without one of them the answer is `false`:
///
/// - the symmetry, as an identity of principal values, so where `f` is not
///   real too: `x·√(x⁴ − 1)` is odd on `[−1, 1]`, `√(x³)` is not
///   (`√(−x³) = i·√(x³)` for `x > 0`).  It is read from the nodes
///   ([`parity_of_nodes`]) or, for an integrand that is short when multiplied
///   out ([`expands_briefly`]), left to the simplifier ([`parity`]);
/// - all singular points in the range ([`split_at_breakpoints`]);
/// - that `|f|` is integrable at each of them and at an infinite end
///   ([`integrable_near`]).  `∫₋₁¹ dx/x` diverges.
///
/// An integrand with a parameter is not taken: its singular points and the
/// samples are those of numbers.  Nothing is begun when the caller's budget
/// has run out.
pub(super) fn zero_by_symmetry(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    a: ExprId,
    b: ExprId,
) -> bool {
    if walk::free_symbols(arena, f).iter().any(|&s| s != x)
        || walk::has_unevaluated(arena, f)
        || contains_node(arena, f, |n| matches!(n, ExprNode::DiracDelta(_)))
    {
        return false;
    }
    let (mut lo, mut hi) = (a, b);
    for _ in 0..=MAX_HALVINGS {
        if budget::stop().is_some() {
            return false;
        }
        let whole_line = match (real_infinity(arena, lo), real_infinity(arena, hi)) {
            (None, None) => false,
            (Some(l), Some(h)) if l != h => true,
            _ => return false,
        };
        let middle = if whole_line {
            arena.zero()
        } else {
            if point_value(arena, lo).is_none() || point_value(arena, hi).is_none() {
                return false;
            }
            let sum = arena.add(&[lo, hi]);
            let two = arena.int(2);
            let m = arena.div(sum, two);
            safe_eval(arena, m)
        };
        let half = if whole_line {
            2.0
        } else {
            let h = arena.sub(hi, middle);
            match point_value(arena, h) {
                Some(h) => h.abs(),
                None => return false,
            }
        };
        let Some(open) = symmetry_at_samples(arena, f, x, middle, half) else {
            return false;
        };
        let shifted = if arena.is_zero_structural(middle) {
            f
        } else {
            let at = arena.add(&[middle, x]);
            let g = subs::subs(arena, f, x, at);
            safe_eval(arena, g)
        };
        let symmetry = match parity_of_nodes(arena, shifted, x) {
            Some(p) => Some(p),
            None if expands_briefly(arena, shifted) => parity(arena, shifted, x),
            None => None,
        };
        if symmetry != Some(open) {
            return false;
        }
        match open {
            Parity::Odd => return integrable_on(arena, f, x, lo, hi),
            Parity::Even => lo = middle,
        }
        if whole_line {
            // (no middle of a half-line)
            return false;
        }
        hi = safe_eval(arena, hi);
    }
    false
}

/// The parity of `f` read from its nodes: `x` is odd, what is free of `x`
/// even; a sum of terms of one parity has it, a product the product of the
/// signs; an odd function (`sin`, `tan`, `atan`, …) keeps the parity of its
/// argument; anything of even arguments only is even.  `cos(2x)` needs it:
/// the evaluator does not write `cos(−2x)` as `cos(2x)`, so [`parity`] says
/// nothing.
///
/// Every rule is an identity of principal values: `asin(−z) = −asin z` and
/// `atanh(−z) = −atanh z` hold on the cuts, and no rule is made for a root or
/// a logarithm of an odd argument.
fn parity_of_nodes(arena: &Arena, f: ExprId, x: ExprId) -> Option<Parity> {
    let mut known: FxHashMap<ExprId, Option<Parity>> = FxHashMap::default();
    for id in walk::post_order_ids(arena, f) {
        let of = |c: ExprId| known.get(&c).copied().flatten();
        let node = arena.node(id);
        let mut all_even = true;
        node.for_each_child(|c| all_even &= of(c) == Some(Parity::Even));
        let p = if id == x {
            Some(Parity::Odd)
        } else if all_even {
            Some(Parity::Even)
        } else {
            match node {
                ExprNode::Add(terms) => {
                    let first = terms.first().and_then(|&t| of(t));
                    first.filter(|_| terms.iter().all(|&t| of(t) == first))
                }
                ExprNode::Mul(factors) => factors
                    .iter()
                    .map(|&g| of(g))
                    .collect::<Option<Vec<_>>>()
                    .map(
                        |ps| match ps.iter().filter(|p| **p == Parity::Odd).count() % 2 {
                            0 => Parity::Even,
                            _ => Parity::Odd,
                        },
                    ),
                ExprNode::Pow(base, n) if of(*base) == Some(Parity::Odd) => {
                    arena.as_num(*n).filter(|n| n.is_integer()).map(|n| {
                        if is_even_integer(n) {
                            Parity::Even
                        } else {
                            Parity::Odd
                        }
                    })
                }
                ExprNode::Cos(u) | ExprNode::Cosh(u) | ExprNode::Abs(u) => {
                    of(*u).map(|_| Parity::Even)
                }
                ExprNode::Neg(u)
                | ExprNode::Sin(u)
                | ExprNode::Tan(u)
                | ExprNode::Sinh(u)
                | ExprNode::Tanh(u)
                | ExprNode::Asin(u)
                | ExprNode::Atan(u)
                | ExprNode::Asinh(u)
                | ExprNode::Atanh(u)
                | ExprNode::Erf(u)
                | ExprNode::Sign(u) => of(*u),
                _ => None,
            }
        };
        known.insert(id, p);
    }
    known.get(&f).copied().flatten()
}

/// The symmetry of `f` about `middle` that samples at up to three distances
/// below `half` leave open; `None` when they refute both, or fewer than two
/// distances can be evaluated.
///
/// This comes before any proof, because it costs six evaluations and nearly
/// every integrand ends here.  Each comparison is the certified evaluation of
/// `f(m + t) ± f(m − t)`: a value that is not 0 has certified digits, so it
/// refutes; a 0 only leaves the question open.
fn symmetry_at_samples(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    middle: ExprId,
    half: f64,
) -> Option<Parity> {
    let differs = |arena: &Arena, e: ExprId| {
        evalf::evalf_complex(arena, e, 16)
            .ok()
            .map(|z| !(z.0.is_zero() && z.1.is_zero()))
    };
    let (mut odd, mut even, mut compared) = (true, true, 0);
    for part in [0.310_546_875, 0.677_734_375, 0.892_578_125] {
        // (seven bits after the leading one: exact powers stay short)
        let t = f64::from_bits((part * half).to_bits() & !((1 << 45) - 1));
        let t = crate::base::numeric::f64_to_ratio_exact(t)?;
        let t = arena.num_ratio(t);
        let (right, left) = (arena.add(&[middle, t]), arena.sub(middle, t));
        let (p, q) = (
            subs::subs(arena, f, x, right),
            subs::subs(arena, f, x, left),
        );
        let (sum, difference) = (arena.add(&[p, q]), arena.sub(p, q));
        let (Some(s), Some(d)) = (differs(arena, sum), differs(arena, difference)) else {
            continue;
        };
        odd &= !s;
        even &= !d;
        compared += 1;
        if !odd && !even {
            return None;
        }
    }
    match (compared >= 2, odd) {
        (false, _) => None,
        (true, true) => Some(Parity::Odd),
        (true, false) => Some(Parity::Even),
    }
}

/// Has every node of `f` at most [`MAX_EXPANDED_TERMS`] terms when it is
/// multiplied out?  Counted from the structure, before like terms are
/// collected: a sum has the terms of its parts, a product their product, and
/// the `n`-th power of `k` terms `C(n + k − 1, k − 1)`.
fn expands_briefly(arena: &Arena, f: ExprId) -> bool {
    let mut terms: FxHashMap<ExprId, u64> = FxHashMap::default();
    for id in walk::post_order_ids(arena, f) {
        let of = |c: ExprId| terms.get(&c).copied().unwrap_or(1);
        let count = match arena.node(id) {
            ExprNode::Add(parts) => parts.iter().fold(0u64, |s, &c| s.saturating_add(of(c))),
            ExprNode::Mul(parts) => parts.iter().fold(1u64, |s, &c| s.saturating_mul(of(c))),
            ExprNode::Neg(e) => of(*e),
            ExprNode::Pow(base, n) => {
                let n = arena.as_num(*n).filter(|n| n.is_integer());
                match (of(*base), n.map(|n| n.to_integer().abs().to_u64())) {
                    (1, _) | (_, None) => 1,
                    (_, Some(None)) => return false,
                    // C(n + k − 1, k − 1) = Π (n + i)/i, each partial product whole
                    (k, Some(Some(n))) => (1..k)
                        .try_fold(1u64, |c, i| {
                            let next = c.checked_mul(n.checked_add(i)?)? / i;
                            (next <= MAX_EXPANDED_TERMS).then_some(next)
                        })
                        .unwrap_or(u64::MAX),
                }
            }
            _ => 1,
        };
        if count > MAX_EXPANDED_TERMS {
            return false;
        }
        terms.insert(id, count);
    }
    true
}

/// Is `|f|` proved integrable on `[a, b]`: continuous but for located points,
/// and small enough at each of these and at an infinite end?
fn integrable_on(arena: &mut Arena, f: ExprId, x: ExprId, a: ExprId, b: ExprId) -> bool {
    let Ok(pieces) = split_at_breakpoints(arena, f, x, a, b) else {
        return false;
    };
    pieces.iter().all(|p| {
        (!p.lo_sing || integrable_near(arena, f, x, p, p.lo, Side::FromRight))
            && (!p.hi_sing || integrable_near(arena, f, x, p, p.hi, Side::FromLeft))
    })
}

/// Comparison test, the converse of [`diverges_near`]: `|f|` is integrable at
/// the end `c` of the piece when `|x − c|^{63/64}·|f|` has a finite limit
/// there, at `±∞` when `|x|^{65/64}·|f|` has one.  (A power that is closer to
/// `1/|x − c|`, or `1/(x·ln²x)`, is not decided.)  A sum is integrable when
/// each of its terms is.
fn integrable_near(
    arena: &mut Arena,
    f: ExprId,
    x: ExprId,
    p: &Piece,
    c: ExprId,
    side: Side,
) -> bool {
    let bounded = |arena: &mut Arena, g: ExprId| {
        let g = of_same_modulus(arena, g, x, p);
        let u = fresh_symbol(arena, "defs", 0);
        let (at, power) = match real_infinity(arena, c) {
            Some(Sign::Positive) => (u, arena.rational(65, 64)),
            Some(Sign::Negative) => (arena.neg(u), arena.rational(65, 64)),
            None => {
                let one = arena.one();
                let inv = arena.div(one, u);
                let at = match side {
                    Side::FromRight => arena.add(&[c, inv]),
                    Side::FromLeft => arena.sub(c, inv),
                };
                (at, arena.rational(-63, 64))
            }
        };
        let g = subs::subs(arena, g, x, at);
        let weight = arena.pow(u, power);
        let h = arena.mul(&[weight, g]);
        let h = safe_eval(arena, h);
        matches!(limit_pos_inf(arena, h, u), Some(Extended::Finite(_)))
    };
    if bounded(arena, f) {
        return true;
    }
    match arena.node(f).clone() {
        ExprNode::Add(terms) => terms.iter().all(|&t| bounded(arena, t)),
        _ => false,
    }
}

/// `f` with the base `B` of each factor `B^q` (`q` no integer) replaced by
/// `−B` where `B` is real and negative on the piece: of the same modulus
/// there, and real, which the limits need.  `B` has one sign on the piece,
/// whose ends are at its zeros; it is read at one rational point.
fn of_same_modulus(arena: &mut Arena, f: ExprId, x: ExprId, p: &Piece) -> ExprId {
    let factors: Vec<ExprId> = match arena.node(f).clone() {
        ExprNode::Mul(factors) => factors.to_vec(),
        ExprNode::Neg(g) => match arena.node(g).clone() {
            ExprNode::Mul(factors) => factors.to_vec(),
            _ => vec![g],
        },
        _ => vec![f],
    };
    let inside = match (point_value(arena, p.lo), point_value(arena, p.hi)) {
        (Some(l), Some(h)) if l.is_finite() && h.is_finite() => 0.5 * l + 0.5 * h,
        (Some(l), Some(_)) if l.is_finite() => l + 1.0 + l.abs(),
        (Some(_), Some(h)) if h.is_finite() => h - 1.0 - h.abs(),
        _ => 0.0,
    };
    let Some(inside) = crate::base::numeric::f64_to_ratio_exact(inside) else {
        return f;
    };
    let inside = arena.num_ratio(inside);
    let mut reals = AssumptionCache::new();
    let mut out = Vec::with_capacity(factors.len());
    for g in factors {
        let root = match arena.node(g) {
            &ExprNode::Pow(base, q) => {
                let fractional = arena.as_num(q).is_some_and(|q| !q.is_integer());
                fractional.then_some((base, q))
            }
            _ => None,
        };
        let Some((base, q)) = root else {
            out.push(g);
            continue;
        };
        if !real_for_real_x(arena, base, x, &mut reals) {
            out.push(g);
            continue;
        }
        let v = subs::subs(arena, base, x, inside);
        let v = safe_eval(arena, v);
        out.push(if sign_of(arena, v) == Some(Ordering::Less) {
            let minus = arena.neg(base);
            let minus = expand::expand(arena, minus);
            arena.pow(minus, q)
        } else {
            g
        });
    }
    arena.mul(&out)
}
