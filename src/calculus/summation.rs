//! Symbolic summation and products: Faulhaber, telescoping, hypergeometric,
//! infinite sums, and closed-form products.
//!
//! This module is the backend behind [`Ex::summation`](crate::api::expr::Ex::summation)
//! and [`Ex::product_over`](crate::api::expr::Ex::product_over).  It works on
//! `&mut Arena` + `ExprId` and is also used by `eval()` when it encounters a
//! `Sum` node (via the thin shim in `calculus::sum_eval`).
//!
//! # Summation strategies
//!
//! For `Σ_{k=lo}^{hi} f(k)` the dispatcher tries, in order:
//!
//! 1. **Empty / enumerable ranges** — concrete integer bounds with at most
//!    [`MAX_ENUMERATION_TERMS`] terms are summed directly (exactly).
//! 2. **Constant body** — `f` independent of `k` gives `f·(hi − lo + 1)`.
//! 3. **Rational functions of `k`** — partial fractions, then each pole
//!    family `c/(k+β)^m` is summed with harmonic numbers / digamma, and
//!    integer-shifted poles telescope exactly (`Σ 1/(k(k+1)) = 1 − 1/(n+1)`).
//! 4. **Telescoping** `g(k) − g(k+d)` for two-term bodies.
//! 5. **Linearity** — sums of terms are summed term-by-term; terms that
//!    cannot be summed are kept as an unevaluated `Sum`.
//! 6. **Polynomials in `k`** (any degree, symbolic coefficients allowed) via
//!    Faulhaber's formula with exact Bernoulli numbers.
//! 7. **Binomial identities** (`Σ C(n,k) = 2ⁿ`, `Σ k·C(n,k) = n·2ⁿ⁻¹`,
//!    `Σ C(n,k)² = C(2n,n)`, `Σ C(n,k) xᵏ = (1+x)ⁿ`, …).  Geometric
//!    exponents may carry a symbolic `k`-free offset, so the binomial
//!    theorem `Σ C(n,k) pᵏ (1−p)ⁿ⁻ᵏ = 1` closes for symbolic `n` and `p`.
//! 8. **Geometric / arithmetico-geometric** `Σ P(k)·rᵏ` with symbolic `r`
//!    (a `Piecewise` covers `r = 1`).
//! 9. **Gosper's algorithm** for hypergeometric terms (including
//!    `C(k+c, k)`-type binomials with `k` in both arguments).
//!
//! For infinite upper bounds the engine additionally recognises p-series
//! (`ζ(2m)` in closed form), alternating p-series (`η`, Dirichlet `β`),
//! convergent geometric series, the negative-binomial series
//! `Σ P(k)·C(k+c,k)·xᵏ` (`(1−x)^{−(c+1)}` for `P = 1`, any `c`), and a
//! table of classical power series
//! (`Σ xᵏ/k! = eˣ`, `Σ (−1)ᵏ x²ᵏ⁺¹/(2k+1)! = sin x`, `Σ xᵏ/k = −ln(1−x)`, …),
//! a rational function times a geometric term by partial fractions into
//! polylogarithms (`Σ xᵏ/k² = Li₂(x)`, `Σ xᵏ/(k+1)² = Li₂(x)/x − 1`, odd
//! parts for half-integer poles), and proves divergence where it can.
//!
//! **Symbolic ratios.**  Convergence of an infinite geometric-type series
//! is decided for a numeric ratio (real or not: `Σ (i/2)ᵏ`) and for a
//! symbolic one whose modulus the declared assumptions bound (`1/(a + 1)`
//! for a positive `a` is in `(0, 1)`, `a + 1` above 1): the closed form,
//! or the divergence.  Otherwise the outcome is
//! `SumOutcome::Conditional`: the closed form with its convergence
//! region, `|r| < 1` for `Σ P(k)·rᵏ`, `|r| ≤ 1` for `Σ rᵏ/k²`, `|r| ≤ 1 ∧
//! r ≠ 1` for `Σ rᵏ/k` (exact), `|r| < 1` for `Σ C(k+c,k) rᵏ`
//! (sufficient), which `Ex::summation` returns as `Piecewise((closed
//! form, region), (Sum, True))` (SymPy keeps that `Piecewise` even when the
//! assumptions decide the condition; up to 0.53 these sums stayed
//! unevaluated).  Sums whose ratio is numeric but whose other parameters
//! are symbolic (`Σ C(k+c,k) (1/3)ᵏ = (2/3)^{−c−1}`) close.  `C(k + c, c)`
//! is `C(k + c, k)` unless `c` is a negative integer, where every term is 0
//! (Graham–Knuth–Patashnik): an integer `c` of undecided sign gives
//! `Piecewise((…, c ≥ 0), (0, True))`.
//!
//! **Parameter assumptions.**  A case split is made only where the
//! declared assumptions allow the special case: a finite geometric sum
//! with ratio `−a` or `a + 1` (positive `a`) or `2p` (positive integer `p`)
//! has no `ratio = 1` branch, `Σ C(n,k)(−1)ᵏ` for a positive `n` no
//! `n = 0` branch.  A divergence claim needs the term not to vanish
//! identically: `Σ_{k≥1} x/k` with an unassumed `x` stays unevaluated.
//!
//! **Reversed ranges: Karr's convention.**  `Σ_{k=lo}^{lo−1} f(k)` is the
//! empty sum `0` and `Σ_{k=lo}^{hi} f(k) = −Σ_{k=hi+1}^{lo−1} f(k)` for
//! `hi < lo − 1` (Karr 1981, SymPy's convention: `Σ_{k=5}^{2} k = −7`), so
//! that `Σ_{a}^{b} + Σ_{b+1}^{c} = Σ_{a}^{c}` for all integers.  A closed
//! form for a symbolic upper limit holds for every integer value of it the
//! assumptions allow where the sum is defined (no term at a pole), or it is
//! returned under the exact condition: `SumOutcome::Conditional` with
//! the region `hi ≥ h₀`, which `Ex::summation` writes as
//! `Piecewise((closed form, hi ≥ h₀), (Sum, True))`.  The antidifference
//! rules (Faulhaber, rational functions, telescoping, geometric terms) hold
//! everywhere; the binomial identities with `C(n, k)`, `n` the upper limit,
//! hold for `n ≥ 0` (`Σ_{k=0}^{n} C(n, k) = 2ⁿ` is `1/2` at `n = −1`, where
//! the sum is empty); Gosper's antidifference is checked below the lower
//! limit term by term until the terms are undefined or provably 0 together
//! with the closed form's dependence on the limit (`gosper_closed`).  Up
//! to 0.54 a reversed range was the empty sum and every closed form was
//! claimed for every `n`.
//!
//! Products follow Karr's convention too (D13): `Π_{k=lo}^{lo−1} f(k)` is
//! the empty product `1` and `Π_{k=lo}^{hi} f(k) = 1/Π_{k=hi+1}^{lo−1} f(k)`
//! for `hi < lo − 1` (`Π_{k=5}^{2} k = 1/12`; SymPy's convention), so that
//! `Π_{a}^{b}·Π_{b+1}^{c} = Π_{a}^{c}` for all integers.  Their closed forms
//! hold for every integer upper limit the assumptions allow or come with
//! the condition `hi ≥ h₀` (`product_closed`): the Gamma ratios and rising
//! factorials hold everywhere, a non-integer power `Π f(k)^e` as far below
//! the lower limit as `f` keeps its sign (`sign_run_below`), and the
//! factorial form of `Γ(m + 1/2)` is used only where `m ≥ 0` is known.  Up
//! to 0.55 a reversed product was the empty product `1` (while the closed
//! forms of `Π a^{f(k)}` followed Karr through the exponent sum).
//!
//! Values without an elementary closed form use the dedicated nodes:
//! `Σ 1/k³ = ζ(3)` (`Zeta`), `Σ (−1)^k/(2k+1)² = G` (`Catalan`).

use num_bigint::BigInt;
use num_rational::Ratio;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::base::arena::Arena;
use crate::base::bernoulli::bernoulli;
use crate::base::combinatorics::{binomial, factorial};
use crate::base::extended::Extended;
use crate::base::libfn::LibFn;
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::base::truth::SignSet;
use crate::base::truth::Truth;
use crate::base::walk;
use crate::calculus::gosper;
use crate::poly::Poly;
use crate::poly::polybridge;
use crate::transforms::{apart, eval, subs};

/// Maximum number of terms that will be summed / multiplied by direct
/// enumeration when both bounds are concrete integers.
pub const MAX_ENUMERATION_TERMS: i64 = 1000;

/// Maximum integer shift between two poles that is telescoped explicitly.
const MAX_TELESCOPE_SHIFT: i64 = 200;

/// Maximum integer shift between Gamma-function arguments that is expanded
/// into a product of linear factors when normalising product results.
const MAX_GAMMA_SHIFT: i64 = 60;

// ═══════════════════════════════════════════════════════════════════════════
// Result type
// ═══════════════════════════════════════════════════════════════════════════

/// Outcome of a symbolic summation or product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SumOutcome {
    /// A closed form was found.  It may still contain an unevaluated `Sum`
    /// for terms that could not be summed (partial linearity).
    Closed(ExprId),
    /// The sum / product was proven divergent.  `Some(±∞)` when the
    /// direction is known, `None` for oscillating divergence.
    Divergent(Option<ExprId>),
    /// An infinite sum with a symbolic ratio whose convergence the
    /// assumptions do not decide: `value` is the sum wherever the condition
    /// `region` holds (the exact convergence region of `Σ P(k)·yᵏ`, `Σ
    /// yᵏ/kᵐ`, `Σ yᵏ/k` and the table series; a sufficient one for `Σ C(k +
    /// c, k)·yᵏ`) — or a finite sum whose closed form holds only for limits
    /// the assumptions do not decide (`region` is `hi ≥ h₀`, D12, and for a
    /// symbolic lower limit `lo ≥ h₁` or `lo ≠ h₁`: `Σ_{k=m}^{n} k·k! = (n +
    /// 1)! − m!` for `m ≥ 0`).  `Ex::summation` returns `Piecewise((value, region),
    /// (Sum, True))`; `eval` of a formal `Sum` keeps the node (evaluating
    /// that `Piecewise` would reach its own `Sum` again).
    Conditional {
        /// The closed form where `region` holds.
        value: ExprId,
        /// The condition on the parameters (a boolean expression).
        region: ExprId,
    },
    /// No strategy applied — the caller should keep the formal node.
    Unevaluated,
}

// ═══════════════════════════════════════════════════════════════════════════
// Small helpers
// ═══════════════════════════════════════════════════════════════════════════

fn rat_i(n: i64) -> Q {
    Ratio::from_integer(BigInt::from(n))
}

fn rat_expr(arena: &mut Arena, r: Q) -> ExprId {
    let nid = arena.intern_num(r);
    arena.intern(ExprNode::Num(nid))
}

/// Does `e` depend on the summation variable `var`?  Only free occurrences
/// count (the binder table of `walk::binder`): a nested `Sum` over `var`,
/// or a `RootOf` in `var`, is a constant.
fn depends_on(arena: &Arena, e: ExprId, var: ExprId) -> bool {
    walk::has_free_var(arena, e, var)
}

fn as_rat(arena: &Arena, e: ExprId) -> Option<Q> {
    arena.as_num(e).cloned()
}

fn as_i64(arena: &Arena, e: ExprId) -> Option<i64> {
    arena.as_num(e).and_then(|r| {
        if r.is_integer() {
            r.numer().to_i64()
        } else {
            None
        }
    })
}

fn eval_rat(arena: &mut Arena, e: ExprId) -> Option<Q> {
    let v = eval::eval(arena, e);
    as_rat(arena, v)
}

fn mul_all(arena: &mut Arena, factors: &[ExprId]) -> ExprId {
    match factors.len() {
        0 => arena.one,
        1 => factors[0],
        _ => arena.mul(factors),
    }
}

fn add_all(arena: &mut Arena, terms: &[ExprId]) -> ExprId {
    match terms.len() {
        0 => arena.zero,
        1 => terms[0],
        _ => arena.add(terms),
    }
}

fn add_terms(arena: &Arena, e: ExprId) -> Vec<ExprId> {
    match arena.node(e) {
        ExprNode::Add(ch) => ch.to_vec(),
        _ => vec![e],
    }
}

fn mul_factors(arena: &Arena, e: ExprId) -> Vec<ExprId> {
    match arena.node(e) {
        ExprNode::Mul(ch) => ch.to_vec(),
        _ => vec![e],
    }
}

/// `pow(base, r)` for a rational exponent.
fn pow_rat(arena: &mut Arena, base: ExprId, r: &Q) -> ExprId {
    if r.is_zero() {
        return arena.one;
    }
    if r.is_one() {
        return base;
    }
    let e = rat_expr(arena, r.clone());
    arena.pow(base, e)
}

/// `r^n` for rational `r` and integer `n` (exact).
fn rat_pow_i(r: &Q, n: i64) -> Q {
    let mut acc = Q::one();
    let base = if n < 0 { Q::one() / r } else { r.clone() };
    for _ in 0..n.unsigned_abs() {
        acc *= &base;
    }
    acc
}

/// Put a sum of fractions over a common denominator (no-op for non-sums).
fn combine_fractions(arena: &mut Arena, e: ExprId) -> ExprId {
    if matches!(arena.node(e), ExprNode::Add(_)) {
        let t = polybridge::together(arena, e);
        eval::eval(arena, t)
    } else {
        e
    }
}

/// Fractional part `β − ⌊β⌋` of a rational.
fn frac_part(r: &Q) -> Q {
    r - r.floor()
}

/// Is `x + c` (as an expression) — builds `x + c` with rational `c`.
fn add_rat(arena: &mut Arena, x: ExprId, c: &Q) -> ExprId {
    if c.is_zero() {
        return x;
    }
    let ce = rat_expr(arena, c.clone());
    arena.add(&[x, ce])
}

/// Evaluate `e` and, if the result is a rational number, return it.
fn const_value(arena: &mut Arena, e: ExprId) -> Option<Q> {
    eval_rat(arena, e)
}

/// `hi − lo + 1`.
fn range_count(arena: &mut Arena, lo: ExprId, hi: ExprId) -> ExprId {
    let d = arena.sub(hi, lo);
    let one = arena.one;
    arena.add(&[d, one])
}

/// Extract `(a, b)` such that `e = a·var + b` with rational `a ≠ 0`, `b`.
fn linear_in(arena: &Arena, e: ExprId, var: ExprId) -> Option<(Q, Q)> {
    let p = polybridge::expr_to_poly(arena, e, var)?;
    match p.degree() {
        Some(1) => Some((p.coeff(1), p.coeff(0))),
        _ => None,
    }
}

/// Extract `(a, b)` such that `e = a·var + b` with rational `a ≠ 0` and a
/// `var`-free intercept `b` that may be symbolic (`n − k` → `(−1, n)`).
fn linear_in_sym(arena: &mut Arena, e: ExprId, var: ExprId) -> Option<(Q, ExprId)> {
    if let Some((a, b)) = linear_in(arena, e, var) {
        return Some((a, rat_expr(arena, b)));
    }
    let monomials = sym_poly_in(arena, e, var)?;
    let mut slope: Option<Q> = None;
    let mut intercept = arena.zero;
    for (deg, coeff) in monomials {
        match deg {
            0 => intercept = coeff,
            1 => slope = Some(as_rat(arena, coeff)?),
            _ => return None,
        }
    }
    let a = slope?;
    if a.is_zero() {
        return None;
    }
    Some((a, intercept))
}

/// Extract `(a, b)` with `e = a·var + b`, both `var`-free and possibly
/// symbolic (`k·x + 1` → `(x, 1)`); `a` must not be zero.
fn linear_in_any(arena: &mut Arena, e: ExprId, var: ExprId) -> Option<(ExprId, ExprId)> {
    if let Some((a, b)) = linear_in_sym(arena, e, var) {
        return Some((rat_expr(arena, a), b));
    }
    let monomials = sym_poly_in(arena, e, var)?;
    let mut slope: Option<ExprId> = None;
    let mut intercept = arena.zero;
    for (deg, coeff) in monomials {
        match deg {
            0 => intercept = coeff,
            1 => slope = Some(coeff),
            _ => return None,
        }
    }
    let a = slope?;
    if arena.is_zero_structural(a) {
        return None;
    }
    Some((a, intercept))
}

/// `base^b` for a `var`-free exponent (`1` when `b` is zero).
fn pow_const(arena: &mut Arena, base: ExprId, b: ExprId) -> ExprId {
    if let Some(r) = as_rat(arena, b) {
        return pow_rat(arena, base, &r);
    }
    arena.pow(base, b)
}

/// `r·e` for a rational `r` and a `var`-free expression `e`.
fn scale_const(arena: &mut Arena, e: ExprId, r: &Q) -> ExprId {
    if r.is_one() {
        return e;
    }
    if let Some(v) = as_rat(arena, e) {
        return rat_expr(arena, v * r);
    }
    let re = rat_expr(arena, r.clone());
    arena.mul(&[re, e])
}

/// A "structural" zero test: expand + eval, and if that does not reach a
/// literal zero, fall back to the unified simplifier.
fn is_zero_expr(arena: &mut Arena, e: ExprId) -> bool {
    let ex = arena.expand_expr(e);
    let ev = eval::eval(arena, ex);
    if arena.is_zero_structural(ev) {
        return true;
    }
    if let Some(r) = as_rat(arena, ev) {
        return r.is_zero();
    }
    let simp = crate::simplify::simplify_engine::unified_simplify(
        arena,
        ev,
        &crate::simplify::simplify_engine::SimplifyOpts::single_pass(),
    );
    arena.is_zero_structural(simp.expr)
}

/// The signs a k-free expression may have: exact for a rational, the
/// declared sign of an expression in parameters (`a + 1` for a positive
/// `a`), and for a symbol-free constant the sign the assumption queries
/// decide ([`constant_facts`](crate::transforms::eval::constant_facts): a
/// certified value of a constant proved real, or a proved zero);
/// `UNKNOWN` when nothing is decided.  Up to 0.49 an `Option<bool>` whose
/// `None` meant "zero or unknown", and a constant's sign was that of an
/// uncertified `f64` value.
fn const_sign(arena: &mut Arena, e: ExprId) -> SignSet {
    use crate::base::assumptions::{AssumptionCache, Props};
    if let Some(r) = const_value(arena, e) {
        return if r.is_positive() {
            SignSet::POSITIVE
        } else if r.is_negative() {
            SignSet::NEGATIVE
        } else {
            SignSet::ZERO
        };
    }
    let facts = if walk::free_symbols(arena, e).is_empty() {
        crate::transforms::eval::constant_facts(arena, e)
    } else {
        let mut cache = AssumptionCache::new();
        let mut facts = crate::base::assumptions::Assumptions::default();
        for p in [Props::POSITIVE, Props::NEGATIVE] {
            if Truth::from(cache.query(arena, e, p)).is_true() {
                facts.known_true |= p;
            }
        }
        facts
    };
    if Truth::from(facts.query(Props::POSITIVE)).is_true() {
        SignSet::POSITIVE
    } else if Truth::from(facts.query(Props::NEGATIVE)).is_true() {
        SignSet::NEGATIVE
    } else if Truth::from(facts.query(Props::ZERO)).is_true() {
        SignSet::ZERO
    } else {
        SignSet::UNKNOWN
    }
}

/// Is the k-free `e` certainly nonzero: a nonzero rational, nonzero by the
/// declared assumptions, or a symbol-free constant whose certified
/// evaluation is nonzero?
pub(crate) fn const_nonzero(arena: &mut Arena, e: ExprId) -> bool {
    use crate::base::assumptions::{AssumptionCache, Props};
    use crate::transforms::evalf::{Settled, ZeroSearch, evalf_settled};
    if let Some(r) = as_rat(arena, e) {
        return !r.is_zero();
    }
    if Truth::from(AssumptionCache::new().query(arena, e, Props::NONZERO)).is_true() {
        return true;
    }
    walk::free_symbols(arena, e).is_empty()
        && !walk::has_unevaluated(arena, e)
        && matches!(
            evalf_settled(arena, e, 20, ZeroSearch::Cap),
            Ok((z, Settled::Certified)) if !z.0.is_zero() || !z.1.is_zero()
        )
}

/// Numeric magnitude test `|e| < 1` for a k-free expression.
///
/// Exact for rationals; for other constants uses a 16-digit evaluation
/// with a safety margin and returns `Unknown` when the value is within
/// `1e-9` of the unit circle.
fn abs_less_than_one(arena: &mut Arena, e: ExprId) -> Truth {
    if let Some(r) = const_value(arena, e) {
        return Truth::from_bool(r.abs() < Q::one());
    }
    if !walk::free_symbols(arena, e).is_empty() {
        return real_abs_less_than_one(arena, e);
    }
    // The value of an unevaluated integral, sum or limit is an estimate: it
    // decides no convergence.
    if walk::has_unevaluated(arena, e) {
        return Truth::Unknown;
    }
    // A non-real constant (`i/2`): its modulus (`Σ (i/2)^k` was refused).
    let f = match crate::transforms::evalf::eval_const_f64(arena, e) {
        Some(f) => f,
        None => match crate::transforms::evalf::evalf_complex64(arena, e) {
            Ok(z) if z.re.is_finite() && z.im.is_finite() => z.norm(),
            _ => return Truth::Unknown,
        },
    };
    if !f.is_finite() {
        return Truth::False;
    }
    let a = f.abs();
    // A margin far above the error of the certified 16-digit value; inside
    // it, undecided.
    if a < 1.0 - 1e-9 {
        Truth::True
    } else if a > 1.0 + 1e-9 {
        Truth::False
    } else {
        Truth::Unknown
    }
}

/// `|e| < 1` for a parametric `e` that the declared assumptions make real:
/// `True` when `1 − e` and `1 + e` are positive, `False` when `e − 1` or
/// `−1 − e` is, `Unknown` otherwise (and for a possibly non-real
/// `e`).  `Σ_{k≥1} (1/(a + 1))^k` for a positive `a` was refused (SymPy
/// 1.14: `1/((1 − 1/(a + 1))·(a + 1))`).
fn real_abs_less_than_one(arena: &mut Arena, e: ExprId) -> Truth {
    use crate::base::assumptions::{AssumptionCache, Props};
    let mut cache = AssumptionCache::new();
    if !Truth::from(cache.query(arena, e, Props::REAL)).is_true() {
        return Truth::Unknown;
    }
    let one = arena.one;
    let m1 = arena.neg_one;
    let mut positive = |arena: &mut Arena, x: ExprId| -> bool {
        let x = eval::eval(arena, x);
        let x = combine_fractions(arena, x);
        Truth::from(cache.query(arena, x, Props::POSITIVE)).is_true()
    };
    let below = arena.sub(one, e);
    let above = arena.add(&[one, e]);
    if positive(arena, below) && positive(arena, above) {
        return Truth::True;
    }
    let over = arena.sub(e, one);
    let under = arena.sub(m1, e);
    if positive(arena, over) || positive(arena, under) {
        return Truth::False;
    }
    Truth::Unknown
}

/// The sign of `|y| − 1` for a ratio `y` with parameters, as the
/// summation rules decide `|y| < 1` ([`real_abs_less_than_one`]): `NEGATIVE`
/// inside the unit circle, `POSITIVE` outside, `ZERO` for `y = ±1`,
/// `UNKNOWN` otherwise.  `convergence::growth_exponents` decides the
/// exponential rate of a term with a symbolic base by it, so that
/// `is_convergent` agrees with the conditions `summation` returns (up to
/// 0.54 `Σ (1/(a + 1))ᵏ` for a positive `a` was undecided there while
/// `summation` gave `(a + 1)/a`).
pub(crate) fn modulus_vs_one(arena: &mut Arena, y: ExprId) -> SignSet {
    use crate::base::assumptions::{AssumptionCache, Props};
    if let Some(r) = const_value(arena, y) {
        return SignSet::from_ordering(r.abs().cmp(&Q::one()));
    }
    match real_abs_less_than_one(arena, y) {
        Truth::True => return SignSet::NEGATIVE,
        Truth::False => return SignSet::POSITIVE,
        Truth::Unknown => {}
    }
    let mut cache = AssumptionCache::new();
    if !Truth::from(cache.query(arena, y, Props::REAL)).is_true() {
        return SignSet::UNKNOWN;
    }
    for side in [arena.one, arena.neg_one] {
        let d = arena.sub(y, side);
        let d = eval::eval(arena, d);
        let d = combine_fractions(arena, d);
        if Truth::from(cache.query(arena, d, Props::ZERO)).is_true() {
            return SignSet::ZERO;
        }
    }
    SignSet::UNKNOWN
}

/// Does the ratio `y` hold a symbol?  Only such a ratio gets a
/// [`SumOutcome::Conditional`] when its modulus is undecided; a constant
/// one near the unit circle stays undecided.
fn symbolic_ratio(arena: &Arena, y: ExprId) -> bool {
    !walk::free_symbols(arena, y).is_empty()
}

/// The condition `|y| < 1`.
fn open_unit_disc(arena: &mut Arena, y: ExprId) -> ExprId {
    let a = arena.abs(y);
    let one = arena.one;
    arena.gt(one, a)
}

/// The condition `|y| ≤ 1`.
fn closed_unit_disc(arena: &mut Arena, y: ExprId) -> ExprId {
    let a = arena.abs(y);
    let one = arena.one;
    arena.ge(one, a)
}

/// The condition `|y| ≤ 1 ∧ y ≠ 1`.
fn closed_unit_disc_except_one(arena: &mut Arena, y: ExprId) -> ExprId {
    let disc = closed_unit_disc(arena, y);
    let one = arena.one;
    let not_one = arena.ne_(y, one);
    arena.and(&[disc, not_one])
}

/// `c·outcome` for a constant `c` that is a closed form or a conditional
/// one (any other outcome unchanged).
fn scale_outcome(arena: &mut Arena, c: ExprId, outcome: SumOutcome) -> SumOutcome {
    match outcome {
        SumOutcome::Closed(v) => {
            let s = arena.mul(&[c, v]);
            SumOutcome::Closed(eval::eval(arena, s))
        }
        SumOutcome::Conditional { value, region } => {
            let s = arena.mul(&[c, value]);
            SumOutcome::Conditional {
                value: eval::eval(arena, s),
                region,
            }
        }
        other => other,
    }
}

/// `value`, conditional on `region` when there is one.
fn closed_or_conditional(value: ExprId, region: Option<ExprId>) -> SumOutcome {
    match region {
        Some(region) => SumOutcome::Conditional { value, region },
        None => SumOutcome::Closed(value),
    }
}

fn infinity_of_sign(arena: &Arena, signs: SignSet) -> Option<ExprId> {
    match signs {
        SignSet::POSITIVE => Some(arena.infinity),
        SignSet::NEGATIVE => Some(arena.neg_infinity),
        _ => None,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Declared assumptions of the parameters
// ═══════════════════════════════════════════════════════════════════════════

/// Is `lhs = rhs` impossible for every value the declared assumptions of
/// its symbols allow?  `true` only when certainly so; the `Piecewise`
/// branch for such a case is unreachable and is left out.
///
/// Decided by the assumption system on `lhs − rhs` (over a common
/// denominator: `−a − 1` and `a/(a + 1) − 1 = −1/(a + 1)` are nonzero for
/// a positive `a`), for `b^e = 1` and `exp(e) = 1` with a real nonzero `e`
/// and a positive constant `b ≠ 1`, and — as `solve` and the integrator's
/// degenerate-case wrap do since 0.43 — by solving a numerator polynomial
/// in a declared symbol and checking every root against the symbol's
/// assumptions (`2p = 1` has the root `p = 1/2`, not an integer).
///
/// Before 0.44 `Σ_{k=0}^{n} k·(−a)^k` for a positive `a` carried the
/// branch `−a = 1`, `Σ (a + 1)^k` the branch `a + 1 = 1`, and
/// `Σ_{k=0}^{n} C(n, k)·(−1)^k` for a positive `n` the branch `n = 0`.
pub(crate) fn equality_unreachable(arena: &mut Arena, lhs: ExprId, rhs: ExprId) -> bool {
    use crate::base::assumptions::{AssumptionCache, Props};
    use crate::transforms::solve;
    let d = arena.sub(lhs, rhs);
    let d = eval::eval(arena, d);
    let d = combine_fractions(arena, d);
    if let Some(r) = as_rat(arena, d) {
        return !r.is_zero();
    }
    let syms = walk::free_symbols(arena, d);
    if syms.is_empty() || walk::has_unevaluated(arena, d) {
        return false;
    }
    let (num, _) = polybridge::as_numer_denom(arena, d);
    let mut cache = AssumptionCache::new();
    if Truth::from(cache.query(arena, d, Props::NONZERO)).is_true()
        || Truth::from(cache.query(arena, num, Props::NONZERO)).is_true()
    {
        return true;
    }
    if as_rat(arena, rhs).is_some_and(|r| r.is_one()) && power_of_real_is_not_one(arena, lhs) {
        return true;
    }
    for s in syms {
        if solve::declared_domain(arena, s).is_none() {
            continue;
        }
        // Complete root sets only: a polynomial in `s` (coefficients free
        // of `s`, possibly symbolic).
        if !sym_poly_in(arena, num, s).is_some_and(|m| m.iter().any(|(deg, _)| *deg > 0)) {
            continue;
        }
        // (no root, or every root violating the assumptions of `s`)
        if let Some(roots) = solve::solve_classified(arena, num, s).points_if_complete()
            && roots
                .iter()
                .all(|&r| Truth::from(solve::assumptions_hold(arena, s, r)).is_false())
        {
            return true;
        }
    }
    false
}

/// `e^u ≠ 1` and `b^u ≠ 1` for a positive constant `b ≠ 1` and a real
/// nonzero `u` (by the declared assumptions): `b^u = e^{u ln b}` is `1`
/// only for `u ln b ∈ 2πiℤ`.
fn power_of_real_is_not_one(arena: &mut Arena, e: ExprId) -> bool {
    use crate::base::assumptions::{AssumptionCache, Props};
    let u = match *arena.node(e) {
        ExprNode::Exp(u) => u,
        ExprNode::Pow(b, u) => {
            let base_ok = match as_rat(arena, b) {
                Some(r) => r.is_positive() && !r.is_one(),
                None => {
                    // `b ≠ 1` certified (a 16-digit value beyond the margin).
                    walk::free_symbols(arena, b).is_empty()
                        && crate::transforms::evalf::eval_const_f64(arena, b)
                            .is_some_and(|f| f > 0.0 && (f - 1.0).abs() > 1e-9)
                        && Truth::from(AssumptionCache::new().query(arena, b, Props::POSITIVE))
                            .is_true()
                }
            };
            if !base_ok {
                return false;
            }
            u
        }
        _ => return false,
    };
    let mut cache = AssumptionCache::new();
    Truth::from(cache.query(arena, u, Props::REAL)).is_true()
        && Truth::from(cache.query(arena, u, Props::NONZERO)).is_true()
}

// ═══════════════════════════════════════════════════════════════════════════
// Bounds
// ═══════════════════════════════════════════════════════════════════════════

/// A summation limit: `±∞`, or any other expression (an integer, a
/// symbol, …) as `Finite`.
fn classify_bound(arena: &Arena, b: ExprId) -> Extended<ExprId> {
    match arena.node(b) {
        ExprNode::Infinity => Extended::PosInf,
        ExprNode::NegInfinity => Extended::NegInf,
        _ => Extended::Finite(b),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Public (crate) entry points
// ═══════════════════════════════════════════════════════════════════════════

/// Evaluate `Σ_{var=lower}^{upper} body` symbolically.
///
/// `lower` / `upper` may be concrete integers, symbolic expressions, or
/// `Infinity` / `NegInfinity`.  See the module docs for the strategies.
pub(crate) fn summation(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
) -> SumOutcome {
    if !matches!(arena.node(var), ExprNode::Symbol(_)) {
        return SumOutcome::Unevaluated;
    }
    tracing::debug!("summation: dispatching");
    let body = with_integer_index(arena, body, var);
    if let Some(outcome) = pole_in_range(arena, body, var, lower, upper) {
        return outcome;
    }
    match (classify_bound(arena, lower), classify_bound(arena, upper)) {
        (Extended::Finite(lo), Extended::Finite(hi)) => finite_sum(arena, body, var, lo, hi),
        (Extended::Finite(lo), Extended::PosInf) => infinite_sum(arena, body, var, lo),
        (Extended::NegInf, Extended::Finite(hi)) => {
            // k = −j:  Σ_{k=−∞}^{hi} f(k) = Σ_{j=−hi}^{∞} f(−j)
            let neg_var = arena.neg(var);
            let reflected = subs::subs(arena, body, var, neg_var);
            let lo2 = arena.neg(hi);
            let lo2 = eval::eval(arena, lo2);
            infinite_sum(arena, reflected, var, lo2)
        }
        (Extended::NegInf, Extended::PosInf) => {
            let zero = arena.zero;
            let one = arena.one;
            let right = infinite_sum(arena, body, var, zero);
            let neg_var = arena.neg(var);
            let reflected = subs::subs(arena, body, var, neg_var);
            let left = infinite_sum(arena, reflected, var, one);
            combine_outcomes(arena, right, left)
        }
        _ => SumOutcome::Unevaluated,
    }
}

/// The summand `body` simplified with the index `var` an integer, which it
/// is at every term of the sum whatever its declared assumptions: `sin(kπ)`
/// is `0`, `cos(2kπ)` is `1`, `floor(k)` is `k` (evaluated with an integer
/// stand-in for `var`, then written in `var` again, so the sum and its
/// closed form keep the user's index).  Up to 0.49 the index was a plain
/// symbol here, and `Σ_{k=1}^{N} sin(kπ)`, `cos(2kπ)`, `floor(k)` stayed
/// unevaluated unless `k` was declared integer (SymPy: `0`, `N`,
/// `N²/2 + N/2`).  `body` unchanged when `var` is declared integer or its
/// assumptions exclude it.
fn with_integer_index(arena: &mut Arena, body: ExprId, var: ExprId) -> ExprId {
    use crate::base::assumptions::Props;
    let ExprNode::Symbol(sid) = *arena.node(var) else {
        return body;
    };
    let mut declared = arena.symbol_assumptions(sid);
    declared.forward_chain();
    if Truth::from(declared.query(Props::INTEGER)).is_true()
        || !crate::base::walk::contains(arena, body, var)
    {
        return body;
    }
    let mut integer = declared;
    integer.assert_true(Props::INTEGER);
    if integer.is_contradictory() {
        return body;
    }
    // A stand-in of the library's own name space (a user's symbol
    // `__sum_index` was declared integer here up to 0.60.1).
    let k = arena.fresh_internal_symbol("__sum_index", integer, &[body, var]);
    let in_k = subs::subs(arena, body, var, k);
    let in_k = eval::eval(arena, in_k);
    subs::subs(arena, in_k, k, var)
}

/// A term with a pole at an integer `k₀` of the summation range makes the
/// sum undefined wherever the range reaches `k₀`:
///
/// * a concrete range `[lo, hi] ∋ k₀` sums to `zoo`, as the terms do
///   one by one (and as SymPy 1.14's `summation(1/(3 - k), (k, 1, 5))`);
/// * a symbolic upper bound `n` gives a sum defined only for `n < k₀`, and
///   an infinite range none at all: the sum stays unevaluated (SymPy leaves
///   `Sum(1/(3 - k), (k, 1, n))` and `(k, 1, oo)` unevaluated too).
///
/// Before 0.30 `Σ_{k=1}^{n} 1/(3 − k)` came out `−H(n − 3) + H(−3)`, which
/// evaluates nowhere, `Σ_{k=1}^{n} 1/((k − 3)(k − 4))` as
/// `−1/(n − 3) − 1/3`, `Σ_{k=0}^{n} 1/k` as `H(n) − H(−1)`, and
/// `Σ_{k=1}^{∞} 1/(3 − k)` "diverged to −∞".
///
/// Only rational terms are examined (the integer roots of the reduced
/// denominator), and only with an integer lower bound; `None` leaves the
/// sum to the other strategies.
fn pole_in_range(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
) -> Option<SumOutcome> {
    let lo = as_i64(arena, lower)?;
    let hi = match arena.node(upper) {
        ExprNode::Infinity => None,
        _ => match as_i64(arena, upper) {
            Some(h) => Some(h),
            None if !crate::base::walk::free_symbols(arena, upper).is_empty() => None,
            None => return None,
        },
    };
    if hi.is_some_and(|h| h < lo) {
        return None;
    }
    // Over a common denominator first: the numerator/denominator split of a
    // sum of fractions is `(body, 1)`, which hid the poles of
    // `Σ_{k=−1}^{n} (1/k − 1/(k+1))` (it came out `−1/(n+1) − 1`).
    let combined = combine_fractions(arena, body);
    let reduced = crate::poly::polybridge::cancel(arena, combined, var);
    let (_, den) = crate::poly::polybridge::as_numer_denom(arena, reduced);
    if !crate::base::walk::contains(arena, den, var) {
        return None;
    }
    let poly = crate::poly::polybridge::expr_to_poly(arena, den, var)?;
    let den_poly = poly_expr(arena, &poly, var);
    let roots = crate::transforms::solve::known_real_roots(arena, den_poly, var);
    let pole = roots
        .iter()
        .filter_map(|&s| as_i64(arena, s))
        .any(|k0| k0 >= lo && hi.is_none_or(|h| k0 <= h));
    if !pole {
        return None;
    }
    Some(if hi.is_some() {
        SumOutcome::Closed(arena.complex_infinity())
    } else {
        SumOutcome::Unevaluated
    })
}

/// `poly` as an expression in `var`.
fn poly_expr(arena: &mut Arena, poly: &crate::poly::Poly, var: ExprId) -> ExprId {
    crate::poly::polybridge::poly_to_expr(arena, poly, var)
}

/// Combine two independent partial results by addition.
fn combine_outcomes(arena: &mut Arena, a: SumOutcome, b: SumOutcome) -> SumOutcome {
    use SumOutcome::*;
    match (a, b) {
        (Closed(x), Closed(y)) => {
            let s = arena.add(&[x, y]);
            Closed(eval::eval(arena, s))
        }
        (Conditional { value: x, region }, Closed(y))
        | (Closed(x), Conditional { value: y, region }) => {
            let s = arena.add(&[x, y]);
            Conditional {
                value: eval::eval(arena, s),
                region,
            }
        }
        (
            Conditional {
                value: x,
                region: rx,
            },
            Conditional {
                value: y,
                region: ry,
            },
        ) => {
            let s = arena.add(&[x, y]);
            Conditional {
                value: eval::eval(arena, s),
                region: arena.and(&[rx, ry]),
            }
        }
        (Divergent(d), Closed(_)) | (Closed(_), Divergent(d)) => Divergent(d),
        (Divergent(Some(x)), Divergent(Some(y))) if x == y => Divergent(Some(x)),
        (Divergent(_), Divergent(_)) => Divergent(None),
        _ => Unevaluated,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Finite sums
// ═══════════════════════════════════════════════════════════════════════════

/// The upper limits `hi` for which a closed form of `Σ_{k=lo}^{hi} f(k)`
/// (or of `Π_{k=lo}^{hi} f(k)`) holds, a reversed range read with Karr's
/// convention (D12, D13).
#[derive(Clone, Debug)]
enum Holds {
    /// Every integer `hi` where the sum is defined: an antidifference
    /// `F(hi + 1) − F(lo)` with `F(k + 1) − F(k) = f(k)` at every integer
    /// where `f` is defined (Faulhaber, rational functions, telescoping,
    /// geometric terms), or a closed form checked below `lo`
    /// ([`gosper_closed`]).
    Everywhere,
    /// `hi ≥ h` for every threshold `h` of the list: a rule whose identity
    /// is proved only there (comparable thresholds are merged).
    From(Vec<ExprId>),
}

impl Holds {
    /// `hi ≥ h`.
    fn at_least(h: ExprId) -> Holds {
        Holds::From(vec![h])
    }

    /// Where two closed forms hold together.
    fn and(self, other: Holds, arena: &mut Arena) -> Holds {
        match (self, other) {
            (Holds::Everywhere, h) | (h, Holds::Everywhere) => h,
            (Holds::From(mut list), Holds::From(more)) => {
                for h in more {
                    merge_threshold(arena, &mut list, h);
                }
                Holds::From(list)
            }
        }
    }
}

/// Add the threshold `h` to `list`, keeping the larger of two whose
/// difference is a rational.
fn merge_threshold(arena: &mut Arena, list: &mut Vec<ExprId>, h: ExprId) {
    for slot in list.iter_mut() {
        let d = arena.sub(h, *slot);
        if let Some(r) = eval_rat(arena, d) {
            if r.is_positive() {
                *slot = h;
            }
            return;
        }
    }
    list.push(h);
}

/// The lower limits for which `T(hi) − T(lo − 1)` is the sum, `T` the
/// antidifference of a rule: the condition a *symbolic* lower limit adds to
/// [`Holds`].
///
/// `T(hi) − T(lo − 1)` telescopes to the sum wherever both values of `T` are
/// finite; where both are at a pole the form is `nan` or `zoo` although the
/// sum may be a number: the empty sum `lo = hi + 1` (`(n + 1)! − m!` at `m =
/// −3`, `n = −4`), or a range below every pole of the terms (`H(n) − H(m −
/// 1)` at `m = −5`, `n = −2`).  Where only one of the two is at a pole, a
/// term of the range is at a pole too, and the sum is undefined as the form
/// is.  Up to 0.60.1 only the upper limit was examined.
#[derive(Clone, Debug, Default)]
struct Lower {
    /// Finite, and right, from an integer on.
    from: Option<LowerFrom>,
    /// `T(lo − 1)` is at a pole for some `lo` in `a ..= b` and finite at
    /// every other integer (telescoped rational terms: `1/m − 1/(n + 1)`,
    /// `a = b = 0`).
    outside: Option<(i64, i64)>,
    /// Right for `lo ≤ at_most` (terms that vanish below, [`zero_range`]).
    at_most: Option<i64>,
    /// Right but where the first value of the linear term is an integer `≤
    /// 0`, and nothing is lost where the last one is `≥ 0`
    /// ([`symbolic_pole_sum`]).
    shifted: Vec<ShiftedEnds>,
}

/// The first and the last value of the linear term `k + s` over the range.
#[derive(Clone, Copy, Debug)]
struct ShiftedEnds {
    first: ExprId,
    last: ExprId,
    /// Integers for every value of the limits (`s` is made of their own
    /// symbols); otherwise a free parameter may make them any number.
    integers: bool,
}

/// `T(k)` is right at every integer `k ≥ from − 1`.
#[derive(Clone, Copy, Debug)]
struct LowerFrom {
    from: i64,
    /// The term is undefined at `from − 1`: a range that reaches below
    /// `from` from above has no sum, so `hi ≥ from − 1` is no condition of
    /// its own.
    pole: bool,
    /// The term is undefined at every integer below `from`: a range that
    /// starts there has no sum unless it is empty.
    dead_below: bool,
    /// `lo ≥ from` is a condition whatever `hi` is: a product of several `Γ`
    /// ratios, whose normal form is `0·zoo` at `lo < from` where the product
    /// is 0 (`Π_{k=m}^{n} k(k + 1) = n!²·(n + 1)/(Γ(m)²·m)` at `m = 0`).
    keep: bool,
}

impl Lower {
    fn from(from: i64, pole: bool) -> Lower {
        Lower {
            from: Some(LowerFrom {
                from,
                pole,
                dead_below: false,
                keep: false,
            }),
            ..Lower::default()
        }
    }

    /// Where two closed forms hold together (their terms add up, so a pole
    /// of one term is a pole of the sum).
    fn and(mut self, other: Lower) -> Lower {
        self.from = match (self.from, other.from) {
            (Some(a), Some(b)) => Some(LowerFrom {
                from: a.from.max(b.from),
                pole: (a.pole && a.from >= b.from) || (b.pole && b.from >= a.from),
                dead_below: (a.dead_below && a.from >= b.from)
                    || (b.dead_below && b.from >= a.from),
                keep: a.keep || b.keep,
            }),
            (a, b) => a.or(b),
        };
        self.outside = match (self.outside, other.outside) {
            (Some((a, b)), Some((c, d))) => Some((a.min(c), b.max(d))),
            (a, b) => a.or(b),
        };
        // Beside an antidifference finite only from an integer on, "above
        // the last pole" is the one condition (a term is at a pole at `b`).
        if let (Some(f), Some((_, b))) = (self.from, self.outside) {
            if b >= f.from {
                self.from = Some(LowerFrom {
                    from: b + 1,
                    pole: true,
                    dead_below: false,
                    keep: f.keep,
                });
            }
            self.outside = None;
        }
        self.at_most = match (self.at_most, other.at_most) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.shifted.extend(other.shifted);
        self
    }

    /// The conditions on `lo` and `hi` (`None`: `∞`) that the assumptions
    /// leave open; `None` when one is refuted.
    fn open_conditions(
        &self,
        arena: &mut Arena,
        lo: ExprId,
        hi: Option<ExprId>,
    ) -> Option<Vec<ExprId>> {
        let mut open = Vec::new();
        let at_least = |arena: &mut Arena, e: Option<ExprId>, h: i64| match e {
            Some(e) => {
                let h = arena.int(h);
                upper_at_least(arena, e, h)
            }
            None => Truth::True,
        };
        let nonempty = hi.is_some_and(|hi| upper_at_least(arena, hi, lo).is_true());
        if let Some(LowerFrom {
            from,
            pole,
            dead_below,
            keep,
        }) = self.from
        {
            let top = at_least(arena, hi, from - 1);
            if keep || !(pole && top.is_true() || dead_below && nonempty) {
                match at_least(arena, Some(lo), from) {
                    Truth::True => {}
                    Truth::False => return None,
                    Truth::Unknown => {
                        let h = arena.int(from);
                        open.push(arena.ge(lo, h));
                    }
                }
                match (top, hi) {
                    (Truth::False, _) if !pole => return None,
                    // (`hi ≥ lo − 1` for every value gives `hi ≥ from − 1`.)
                    (Truth::Unknown, Some(hi)) if !pole => {
                        let one = arena.one;
                        let lo_m1 = arena.sub(lo, one);
                        if !upper_at_least(arena, hi, lo_m1).is_true() {
                            let h = arena.int(from - 1);
                            open.push(arena.ge(hi, h));
                        }
                    }
                    _ => {}
                }
            }
        }
        // (One pole of `T` is both `hi` and `lo − 1` for the empty sum only.)
        if let Some((a, b)) = self.outside
            && !(a == b && nonempty)
            && !hi.is_none_or(|hi| integer_outside(arena, hi, a - 1, b - 1))
            && !integer_outside(arena, lo, a, b)
        {
            let (below, above) = (arena.int(a - 1), arena.int(b + 1));
            open.push(if a == b {
                let at = arena.int(a);
                arena.ne_(lo, at)
            } else {
                let (l, r) = (arena.ge(below, lo), arena.ge(lo, above));
                arena.or(&[l, r])
            });
        }
        if let Some(top) = self.at_most {
            let top = arena.int(top);
            match upper_at_least(arena, top, lo) {
                Truth::True => {}
                Truth::False => return None,
                Truth::Unknown => open.push(arena.ge(top, lo)),
            }
        }
        for ends in &self.shifted {
            if hi.is_none() || at_least(arena, Some(ends.last), 0).is_true() {
                continue;
            }
            let x = ends.first;
            match at_least(arena, Some(x), 1) {
                Truth::True => {}
                Truth::False if ends.integers => return None,
                Truth::Unknown if ends.integers => {
                    let one = arena.one;
                    open.push(arena.ge(x, one));
                }
                _ => open.extend(no_integer_below_one(arena, x)),
            }
        }
        Some(open)
    }
}

/// Is the integer `e` outside `a ..= b` for every value the assumptions
/// allow?
fn integer_outside(arena: &mut Arena, e: ExprId, a: i64, b: i64) -> bool {
    let above = arena.int(b + 1);
    if upper_at_least(arena, e, above).is_true() {
        return true;
    }
    let below = arena.int(a - 1);
    if upper_at_least(arena, below, e).is_true() {
        return true;
    }
    let at = arena.int(a);
    a == b && equality_unreachable(arena, e, at)
}

/// The condition that `x` is no integer `≤ 0`; `None` when the assumptions
/// show it.  `x > 0` is what a reader expects of a parameter without a
/// declared sign: it leaves out numbers such as `x = −1/2`, where the formal
/// sum of the last branch gives the same value.  For an `x` declared negative
/// it would leave out everything, and `⌊x⌋ ≠ x` is the condition.
fn no_integer_below_one(arena: &mut Arena, x: ExprId) -> Option<ExprId> {
    use crate::base::assumptions::{AssumptionCache, Props};
    let mut cache = AssumptionCache::new();
    let mut truth = |p: Props| Truth::from(cache.query(arena, x, p));
    if truth(Props::POSITIVE).is_true()
        || truth(Props::INTEGER).is_false()
        || truth(Props::REAL).is_false()
    {
        return None;
    }
    let constant = walk::free_symbols(arena, x).is_empty();
    if !constant && !truth(Props::NONPOSITIVE).is_true() {
        // `a > 0` for `a/2 > 0`.
        let zero = arena.zero;
        let (c, rest) = arena.as_coeff_term(x);
        return Some(if rest == arena.one {
            arena.gt(x, zero)
        } else if c.is_negative() {
            arena.gt(zero, rest)
        } else {
            arena.gt(rest, zero)
        });
    }
    // `−a − 3` is an integer where `a` is.
    let terms: Vec<ExprId> = add_terms(arena, x)
        .into_iter()
        .filter(|&t| !as_rat(arena, t).is_some_and(|q| q.is_integer()))
        .collect();
    let mut u = add_all(arena, &terms);
    let (c, rest) = arena.as_coeff_term(u);
    if c == -Q::one() {
        u = rest;
    }
    let floor = arena.floor(u);
    let open = arena.ne_(floor, u);
    // (Decided for a constant: `−√2` is no integer.)
    let open = eval::eval(arena, open);
    (open != arena.bool_true).then_some(open)
}

/// A closed form of a finite sum (or product) and the limits where it
/// holds.
#[derive(Clone, Debug)]
struct FiniteClosed {
    value: ExprId,
    holds: Holds,
    lower: Lower,
}

impl FiniteClosed {
    fn everywhere(value: ExprId) -> FiniteClosed {
        FiniteClosed::upper(value, Holds::Everywhere)
    }

    /// Without a condition on the lower limit.
    fn upper(value: ExprId, holds: Holds) -> FiniteClosed {
        FiniteClosed {
            value,
            holds,
            lower: Lower::default(),
        }
    }
}

/// `Σ_{k=lo}^{hi} body` for finite limits.  Concrete limits are summed term
/// by term (Karr's convention for `hi < lo − 1`: minus the sum over
/// `[hi + 1, lo − 1]`); otherwise [`finite_closed`], whose closed form is
/// returned where it holds for every `hi` the assumptions allow, and
/// under the condition `hi ≥ h₀` where they do not decide it.
fn finite_sum(arena: &mut Arena, body: ExprId, var: ExprId, lo: ExprId, hi: ExprId) -> SumOutcome {
    if let (Some(a), Some(b)) = (as_i64(arena, lo), as_i64(arena, hi)) {
        if b < a {
            // `b + 1` and `a − 1` stay in range: `b < a`.
            if b + 1 == a {
                return SumOutcome::Closed(arena.zero);
            }
            let lo2 = arena.int(b + 1);
            let hi2 = arena.int(a - 1);
            let reflected = match pole_in_range(arena, body, var, lo2, hi2) {
                Some(outcome) => outcome,
                None => finite_sum(arena, body, var, lo2, hi2),
            };
            return match reflected {
                SumOutcome::Closed(v) => {
                    let m = arena.neg(v);
                    SumOutcome::Closed(eval::eval(arena, m))
                }
                _ => SumOutcome::Unevaluated,
            };
        }
        if let Some(v) = enumerate_sum(arena, body, var, a, b) {
            tracing::debug!("summation: enumerated {} terms", b - a + 1);
            return SumOutcome::Closed(v);
        }
    }
    let Some(found) = finite_closed(arena, body, var, lo, hi) else {
        return SumOutcome::Unevaluated;
    };
    closed_where_holds(arena, found, lo, hi)
}

/// The outcome of the closed form `found` (its value is evaluated here) of
/// a finite sum or product: the value where every threshold `hi ≥ h` of
/// [`Holds`] and every condition of [`Lower`] holds for all the limits the
/// assumptions allow, `Unevaluated` where one is refuted, and otherwise
/// `Conditional` on the open ones.  A closed form undefined as a whole (a pole of a
/// term the rational test of `pole_in_range` does not see:
/// `k!/((k + 2)!·(k − 3))` gave `zoo` for every `n`, the sum is defined for
/// `n < 3`) is no closed form for symbolic limits.
fn closed_where_holds(
    arena: &mut Arena,
    found: FiniteClosed,
    lo: ExprId,
    hi: ExprId,
) -> SumOutcome {
    let value = eval::eval(arena, found.value);
    if !is_finite_value(arena, value)
        && (as_i64(arena, lo).is_none() || as_i64(arena, hi).is_none())
    {
        return SumOutcome::Unevaluated;
    }
    let Some(mut open) = found.lower.open_conditions(arena, lo, Some(hi)) else {
        return SumOutcome::Unevaluated;
    };
    let thresholds = match found.holds {
        Holds::Everywhere => Vec::new(),
        Holds::From(list) => list,
    };
    for h in thresholds {
        match upper_at_least(arena, hi, h) {
            Truth::True => {}
            Truth::False => return SumOutcome::Unevaluated,
            Truth::Unknown => open.push(arena.ge(hi, h)),
        }
    }
    if open.is_empty() {
        return SumOutcome::Closed(value);
    }
    let region = arena.and(&open);
    SumOutcome::Conditional { value, region }
}

/// Is `hi ≥ h` for every value the assumptions allow?  `True` for a
/// difference that is a non-negative rational, non-negative by the
/// assumptions, or an integer above `−1`; `False` for one that is
/// negative.
fn upper_at_least(arena: &mut Arena, hi: ExprId, h: ExprId) -> Truth {
    use crate::base::assumptions::{AssumptionCache, Props};
    let d = arena.sub(hi, h);
    let d = eval::eval(arena, d);
    if let Some(r) = as_rat(arena, d) {
        return Truth::from_bool(!r.is_negative());
    }
    let mut cache = AssumptionCache::new();
    if Truth::from(cache.query(arena, d, Props::NONNEGATIVE)).is_true() {
        return Truth::True;
    }
    if Truth::from(cache.query(arena, d, Props::NEGATIVE)).is_true() {
        return Truth::False;
    }
    if Truth::from(cache.query(arena, d, Props::INTEGER)).is_true() {
        let one = arena.one;
        let d1 = arena.add(&[d, one]);
        let d1 = eval::eval(arena, d1);
        if Truth::from(cache.query(arena, d1, Props::POSITIVE)).is_true() {
            return Truth::True;
        }
    }
    Truth::Unknown
}

/// The number of terms of `a..=b` (`a ≤ b`) when it is at most
/// [`MAX_ENUMERATION_TERMS`]; `None` beyond (and when `b − a` overflows).
fn enumeration_len(a: i64, b: i64) -> Option<usize> {
    let n = b.checked_sub(a)?.checked_add(1)?;
    crate::base::cast::bounded_len(n, MAX_ENUMERATION_TERMS)
}

/// `Σ_{k=a}^{b} body` term by term (`a ≤ b`), or `None` beyond
/// [`MAX_ENUMERATION_TERMS`] terms.
fn enumerate_sum(arena: &mut Arena, body: ExprId, var: ExprId, a: i64, b: i64) -> Option<ExprId> {
    let mut terms = Vec::with_capacity(enumeration_len(a, b)?);
    for k in a..=b {
        let kk = arena.int(k);
        let t = subs::subs(arena, body, var, kk);
        terms.push(eval::eval(arena, t));
    }
    let s = add_all(arena, &terms);
    Some(eval::eval(arena, s))
}

/// `∏_{k=a}^{b} body` factor by factor (`a ≤ b`), or `None` beyond
/// [`MAX_ENUMERATION_TERMS`] factors.  Up to 0.57 the caller tested
/// `b − a < MAX_ENUMERATION_TERMS` unchecked: `∏_{k=−10}^{2⁶³−1} k`
/// wrapped to a negative difference and asked for `2⁶³` slots (a
/// capacity-overflow panic).
fn enumerate_product(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    a: i64,
    b: i64,
) -> Option<ExprId> {
    let mut factors = Vec::with_capacity(enumeration_len(a, b)?);
    for k in a..=b {
        let kk = arena.int(k);
        let t = subs::subs(arena, body, var, kk);
        factors.push(eval::eval(arena, t));
    }
    let p = mul_all(arena, &factors);
    Some(eval::eval(arena, p))
}

/// Closed form of a finite sum with (possibly symbolic) bounds, and the
/// upper limits where it holds.
fn finite_closed(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    // 0. Body independent of the summation variable.
    if !depends_on(arena, body, var) {
        let n = range_count(arena, lo, hi);
        return Some(FiniteClosed::everywhere(arena.mul(&[body, n])));
    }

    // 0b. A term that is 0 but at finitely many integers.
    if let Some(found) = few_terms_sum(arena, body, var, lo, Some(hi)) {
        return found;
    }

    let node = arena.node(body).clone();

    // 1. Sums: whole-rational, telescoping, linearity.
    if let ExprNode::Add(ref terms) = node {
        let terms: Vec<ExprId> = terms.to_vec();
        if let Some(r) = rational_sum_finite(arena, body, var, lo, hi) {
            return Some(r);
        }
        if let Some(r) = telescoping_finite(arena, &terms, var, lo, hi) {
            return Some(r);
        }
        if let Some(p) = sym_poly_in(arena, body, var) {
            return Some(FiniteClosed::everywhere(faulhaber_sym(arena, &p, lo, hi)));
        }
        let mut done = Vec::new();
        let mut failed = Vec::new();
        let mut holds = Holds::Everywhere;
        let mut lower = Lower::default();
        for &t in &terms {
            match finite_closed(arena, t, var, lo, hi) {
                Some(found) => {
                    done.push(found.value);
                    holds = holds.and(found.holds, arena);
                    lower = lower.and(found.lower);
                }
                None => failed.push(t),
            }
        }
        if done.is_empty() {
            return None;
        }
        if !failed.is_empty() {
            let rest = add_all(arena, &failed);
            done.push(arena.intern(ExprNode::Sum(rest, var, lo, hi)));
        }
        return Some(FiniteClosed {
            value: add_all(arena, &done),
            holds,
            lower,
        });
    }

    // 2. Constant-factor extraction.
    if let ExprNode::Mul(ref factors) = node {
        let factors: Vec<ExprId> = factors.to_vec();
        let (consts, varf): (Vec<ExprId>, Vec<ExprId>) = factors
            .iter()
            .copied()
            .partition(|&f| !depends_on(arena, f, var));
        if !consts.is_empty() && !varf.is_empty() {
            let inner = mul_all(arena, &varf);
            let found = finite_closed(arena, inner, var, lo, hi)?;
            let mut all = consts;
            all.push(found.value);
            return Some(FiniteClosed {
                value: arena.mul(&all),
                holds: found.holds,
                lower: found.lower,
            });
        }
    }

    // 2b. `1/C(P(k), m)` with a literal `m` is a rational function: Gosper's
    // form kept the binomial, `0·zoo` at `n = −3` for `Σ_{k=−6}^{n}
    // 1/C(k + 2, 2)`, which is 8/5 there.
    let body = reciprocal_binomials_as_rational(arena, body, var);

    // 3. Polynomial in k (symbolic coefficients allowed).
    if let Some(p) = sym_poly_in(arena, body, var) {
        return Some(FiniteClosed::everywhere(faulhaber_sym(arena, &p, lo, hi)));
    }

    // 4. Rational function of k.
    if let Some(r) = rational_sum_finite(arena, body, var, lo, hi) {
        return Some(r);
    }
    if let Some(r) = symbolic_pole_sum(arena, body, var, lo, hi) {
        return Some(r);
    }

    // 5. Binomial identities.
    if let Some(r) = binomial_sum(arena, body, var, lo, hi) {
        return Some(r);
    }

    // 6. Geometric / arithmetico-geometric.
    if let Some(r) = geometric_poly_finite(arena, body, var, lo, hi) {
        return Some(r);
    }

    // 7. Gosper; terms that vanish over the whole range where its form is
    // refuted by the limits.
    if let Some(r) = gosper_closed(arena, body, var, lo, hi)
        && r.lower.open_conditions(arena, lo, Some(hi)).is_some()
    {
        tracing::debug!("summation: Gosper succeeded");
        return Some(r);
    }
    zero_range(arena, body, var, lo, hi)
}

/// `0` for a symbolic lower limit and an upper limit `hi ≤ z` where the term
/// vanishes at every integer `k ≤ z` ([`zero_below`]): the sum is 0 for `lo
/// ≤ z + 1`, reversed limits included.  (Gosper's form of `Σ_{k=m}^{−6}
/// C(k + 2, k)/2ᵏ` is right only from `m = 0`, `n = −1` on.)
fn zero_range(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    if as_i64(arena, lo).is_some() {
        return None;
    }
    let z = zero_below(arena, body, var).filter(|&z| is_limit_point(z))?;
    let ze = arena.int(z);
    if !upper_at_least(arena, ze, hi).is_true() {
        return None;
    }
    Some(FiniteClosed {
        value: arena.zero,
        holds: Holds::Everywhere,
        lower: Lower {
            at_most: Some(z + 1),
            ..Lower::default()
        },
    })
}

/// The product `body` with every negative integer power of `C(P(k), m)`, `P`
/// a polynomial over ℚ and `m ≥ 0` a small literal, written with the
/// polynomial `P(P − 1)⋯(P − m + 1)/m!` that `C(P(k), m)` is at every
/// integer `k`.
fn reciprocal_binomials_as_rational(arena: &mut Arena, body: ExprId, var: ExprId) -> ExprId {
    let mut changed = false;
    let mut factors = Vec::new();
    for f in mul_factors(arena, body) {
        let (base, exp) = arena.as_base_exp(f);
        if let ExprNode::Binomial(_, low) = *arena.node(base)
            && depends_on(arena, base, var)
            && !depends_on(arena, low, var)
            && as_i64(arena, exp).is_some_and(|e| e < 0)
        {
            let (poly, rest) = gosper::split_polynomial_factor(arena, base, var);
            if rest == arena.one && !poly.is_zero() {
                let p = poly_expr(arena, &poly, var);
                factors.push(arena.pow(p, exp));
                changed = true;
                continue;
            }
        }
        factors.push(f);
    }
    if !changed {
        return body;
    }
    let out = mul_all(arena, &factors);
    eval::eval(arena, out)
}

// ── Gosper's closed form below the lower limit ────────────────────────────────────────

/// Most lower-limit terms [`gosper_closed`] sums apart when the
/// antidifference is undefined at the lower limit.
const MAX_GOSPER_PEEL: i64 = 4;

/// Most upper limits below `lo − 1` at which [`gosper_holds`] compares the
/// closed form with the sum.
const MAX_KARR_SCAN: i64 = 48;

/// `Σ_{k=lo}^{hi} body` by Gosper's antidifference `g`, `g(hi + 1) − g(lo)`,
/// with the upper limits where it holds ([`gosper_holds`]).  The
/// certificate `g(k + 1) − g(k) = f(k)` is an identity of rational
/// functions times the term; at the integers where a factor of the term is
/// at a pole or vanishes by convention (`C(k + 1, k)` at `k = −1`, `1/k!`
/// at negative `k`) it may fail.  The closed form is computed for a fresh
/// upper limit `N`, compared with the sum at `N = lo − 1` (empty) and
/// `N = lo`, and below; a closed form wrong at the lower limit gets the
/// lower-limit term summed apart (`Σ_{k=−1}^{n} C(k + 2, k)/2ᵏ` was `nan`
/// for every `n`).
fn gosper_closed(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    let bound = subs::fresh_symbol(arena, "__sum_upper", &[body, var, lo, hi]);
    let found = gosper_to_bound(arena, body, var, lo, bound, true)?;
    // (The thresholds are integers or `lo − 1`: free of `bound`.)
    let value = subs::subs(arena, found.value, bound, hi);
    Some(FiniteClosed {
        value: eval::eval(arena, value),
        holds: found.holds,
        lower: found.lower,
    })
}

/// `Σ_{k=lo}^{hi} body` by Gosper's algorithm alone, checked as the
/// dispatcher checks it: a finite range by [`gosper_closed`] (where the
/// antidifference holds, Karr's convention below the lower limit, the
/// lower-limit terms it gets wrong summed apart) and [`closed_where_holds`];
/// `hi = ∞` by the limit of the form checked at the lower limit
/// ([`gosper_infinite`]).  `Ex::gosper_sum` called Gosper unchecked up to
/// 0.55: `Σ_{k=−1}^{n} C(k + 2, k)/2ᵏ` was `nan`.
pub(crate) fn gosper_sum_checked(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
) -> SumOutcome {
    if !matches!(arena.node(var), ExprNode::Symbol(_)) {
        return SumOutcome::Unevaluated;
    }
    match (classify_bound(arena, lower), classify_bound(arena, upper)) {
        (Extended::Finite(lo), Extended::Finite(hi)) => {
            let Some(found) = gosper_closed(arena, body, var, lo, hi) else {
                return SumOutcome::Unevaluated;
            };
            closed_where_holds(arena, found, lo, hi)
        }
        (Extended::Finite(lo), Extended::PosInf) => match gosper_infinite(arena, body, var, lo) {
            Some(SumOutcome::Closed(v)) if !is_finite_value(arena, v) => {
                if v == arena.infinity || v == arena.neg_infinity {
                    SumOutcome::Divergent(Some(v))
                } else {
                    SumOutcome::Unevaluated
                }
            }
            Some(outcome) => outcome,
            None => SumOutcome::Unevaluated,
        },
        _ => SumOutcome::Unevaluated,
    }
}

/// [`gosper_closed`] for the upper limit `bound`, a symbol free of `body`;
/// without `below`, checked from the lower limit up only (`holds` is then
/// `bound ≥ lo − 1`).
///
/// A form wrong at one of the first upper limits gets the lower-limit terms
/// summed apart: up to the point from which the certificate is proved
/// ([`certificate_from`]) when that is known and at most
/// [`MAX_ENUMERATION_TERMS`] away, else one term at a time.
fn gosper_to_bound(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    bound: ExprId,
    below: bool,
) -> Option<FiniteClosed> {
    let mut start = lo;
    let mut peeled = Vec::new();
    for _ in 0..=MAX_GOSPER_PEEL {
        let s = gosper::gosper_sum(arena, body, var, start, bound)?;
        // (An exponential polynomial needs no such point: [`gosper_holds`].)
        let exp_poly = is_exp_poly(arena, s, bound) && is_exp_poly(arena, body, var);
        let proved = if exp_poly {
            None
        } else {
            certificate_from(arena, body, var, bound, s)
        };
        let Some(first) = as_i64(arena, start) else {
            let (holds, lower) = if exp_poly {
                (Holds::Everywhere, Lower::default())
            } else {
                symbolic_lower_holds(arena, body, var, start, bound, s, proved)?
            };
            return Some(FiniteClosed {
                value: s,
                holds,
                lower,
            });
        };
        if let Some(holds) = gosper_holds(arena, body, var, start, bound, s, below, proved) {
            peeled.push(s);
            let value = add_all(arena, &peeled);
            return Some(FiniteClosed::upper(value, holds));
        }
        let next = match proved {
            Some(from) if from > first && from.checked_sub(first)? <= MAX_ENUMERATION_TERMS => from,
            _ => first.checked_add(1)?,
        };
        for k in first..next {
            let at = arena.int(k);
            let t = subs::subs(arena, body, var, at);
            let t = eval::eval(arena, t);
            if !is_finite_value(arena, t) {
                return None;
            }
            peeled.push(t);
        }
        start = arena.int(next);
    }
    None
}

/// Largest absolute value of an integer from which a closed form is said to
/// hold; a pole or a root beyond is a refusal (the arithmetic on these
/// integers stays far inside `i64`).
const MAX_LIMIT_POINT: i64 = 1 << 62;

/// Is `k` within [`MAX_LIMIT_POINT`]?
fn is_limit_point(k: i64) -> bool {
    k.unsigned_abs() <= MAX_LIMIT_POINT.unsigned_abs()
}

/// The least `F` for which the certificate of Gosper's form `s` (upper limit
/// `bound`) is *proved* at every integer `k ≥ F`: with `body = P·H`, `P` the
/// polynomial part, and `T = U·H` the antidifference, `U` rational, `T(k +
/// 1) − T(k) = P(k)·H(k)` follows from `A(k)·H(k + 1) = B(k)·H(k)` where
/// `A(k) ≠ 0` and both values of `T` are finite.  That recurrence holds for
/// the values the crate gives factorials, `Γ` and powers at every integer
/// where they are finite, and for `C(n, k)` where the lower index is not
/// negative (below, `C` is 0 by convention and the recurrence of the
/// polynomial it is above does not see it).  So `F` is past the integer
/// roots of `A`, the negative lower indices, the poles of `H` and those of
/// the part of `s` in `bound`.  `None` when the shape shows no such `F`.
fn certificate_from(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    bound: ExprId,
    s: ExprId,
) -> Option<i64> {
    let (_, rest) = gosper::split_polynomial_factor(arena, body, var);
    let mut from = finite_from(arena, rest, var)?;
    for f in mul_factors(arena, rest) {
        let (base, _) = arena.as_base_exp(f);
        if let ExprNode::Binomial(_, low) = *arena.node(base)
            && depends_on(arena, base, var)
        {
            let (g, d) = integer_linear(arena, low, var)?;
            from = match g {
                0 if d >= 0 => from,
                1.. => from.max(ceil_div(d.checked_neg()?, g)?),
                _ => return None,
            };
        }
    }
    let (_, a) = gosper::hypergeometric_ratio(arena, rest, var)?;
    let a = eval::eval(arena, a);
    let a = polybridge::expr_to_poly(arena, a, var)?;
    if let Some(root) = greatest_integer_root(&a)? {
        from = from.max(root.checked_add(1)?);
    }
    for t in add_terms(arena, s) {
        if depends_on(arena, t, bound) {
            // `T(k + 1)` is the part at `bound = k`.
            from = from.max(finite_from(arena, t, bound)?);
        }
    }
    (from == i64::MIN || is_limit_point(from)).then_some(from)
}

/// The greatest integer root of a polynomial over ℚ (`Some(None)`: none;
/// `None`: the zero polynomial, or a root outside `i64`).
fn greatest_integer_root(p: &Poly) -> Option<Option<i64>> {
    if p.is_zero() {
        return None;
    }
    let (_, factors) = p.factor_over_z();
    let mut greatest = None;
    for (fac, _) in factors {
        if fac.degree() != Some(1) {
            continue;
        }
        let root = -fac.coeff(0) / fac.coeff(1);
        if root.is_integer() {
            let r = root.to_integer().to_i64()?;
            greatest = Some(greatest.map_or(r, |g: i64| g.max(r)));
        }
    }
    Some(greatest)
}

/// Where Gosper's closed form `s` of `Σ_{k=lo}^{N} body` holds, `lo` an
/// integer and `N` a fresh symbol; `None` when it is wrong at `N = lo − 1`
/// (the empty sum), at `N = lo`, or at a later `N` up to the point `proved`
/// from which its certificate is proved ([`certificate_from`]; at most
/// [`MAX_KARR_SCAN`] steps, more is `None`): `Σ_{k=−6}^{n} C(k + 2, k)/2ᵏ`
/// agreed at `n = −7` and `−6`, and was 8 too small from `n = −1` on, where
/// `C(1, −1) = 0` is followed by `C(2, 0) = 1`.
///
/// Below the lower limit Karr's convention gives `Σ(N) = Σ(N + 1) −
/// f(N + 1)`; the closed form is compared with it at `N = lo − 2, lo − 3,
/// …`: a term at a pole makes the sum undefined for every smaller `N`
/// (it holds everywhere it is defined); a difference gives `N ≥` the last
/// point that agreed.  The comparison stops early when both sides are
/// constant below: the terms are 0 there and so is every part of `s` that
/// depends on `N` ([`zero_below`]: `1/(N + 2)!`, `C(2N, N)`).  An
/// exponential polynomial `s` (`Σ P(N)·bᵢᴺ`) of an exponential polynomial
/// term holds everywhere: the difference of two such that vanishes for
/// every `N ≥ lo − 1` vanishes identically.  Without `below`, `N ≥ lo − 1`.
#[allow(clippy::too_many_arguments)]
fn gosper_holds(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    bound: ExprId,
    s: ExprId,
    below: bool,
    proved: Option<i64>,
) -> Option<Holds> {
    let lo_i = as_i64(arena, lo)?;
    let mut sum = arena.zero;
    if !form_is(arena, s, bound, lo_i.checked_sub(1)?, sum) {
        return None;
    }
    let last = proved.map_or(lo_i, |p| p.max(lo_i));
    if last.checked_sub(lo_i)? > MAX_KARR_SCAN {
        return None;
    }
    for k in lo_i..=last {
        let ke = arena.int(k);
        let t = subs::subs(arena, body, var, ke);
        let t = eval::eval(arena, t);
        if !is_finite_value(arena, t) {
            break;
        }
        let next = arena.add(&[sum, t]);
        sum = eval::eval(arena, next);
        if !form_is(arena, s, bound, k, sum) {
            return None;
        }
    }
    let lo_m1 = arena.int(lo_i - 1);
    if !below {
        return Some(Holds::at_least(lo_m1));
    }
    if is_exp_poly(arena, s, bound) && is_exp_poly(arena, body, var) {
        return Some(Holds::Everywhere);
    }
    let term_zero = zero_below(arena, body, var);
    let terms = add_terms(arena, s);
    let varying: Vec<ExprId> = terms
        .into_iter()
        .filter(|&t| depends_on(arena, t, bound))
        .collect();
    let varying = add_all(arena, &varying);
    let closed_zero = if depends_on(arena, varying, bound) {
        zero_below(arena, varying, bound)
    } else {
        Some(i64::MAX)
    };
    let mut karr = arena.zero;
    for step in 1..=MAX_KARR_SCAN {
        let Some(n) = lo_i.checked_sub(1 + step) else {
            break;
        };
        let k = arena.int(n + 1);
        let t = subs::subs(arena, body, var, k);
        let t = eval::eval(arena, t);
        if !is_finite_value(arena, t) {
            return Some(Holds::Everywhere);
        }
        let next = arena.sub(karr, t);
        karr = eval::eval(arena, next);
        if !form_is(arena, s, bound, n, karr) {
            let h = arena.int(n + 1);
            return Some(Holds::at_least(h));
        }
        if term_zero.is_some_and(|z| n <= z) && closed_zero.is_some_and(|z| n <= z) {
            return Some(Holds::Everywhere);
        }
    }
    Some(Holds::at_least(lo_m1))
}

/// Is the closed form `s` equal to `value` at `bound = n`?
fn form_is(arena: &mut Arena, s: ExprId, bound: ExprId, n: i64, value: ExprId) -> bool {
    let ne = arena.int(n);
    let at = subs::subs(arena, s, bound, ne);
    same_value(arena, at, value)
}

/// One step `T(k) − T(k − 1) = f(k)` of an antidifference at an integer.
enum Step {
    Right,
    Wrong,
    /// `f(k)` is undefined.
    NoTerm,
}

/// Where Gosper's closed form `s = T(N) − T(m − 1)` of `Σ_{k=m}^{N} body`
/// holds for a lower limit `m` that is not an integer; `None` where nothing
/// is proved.
///
/// * Everywhere, when both the term and the form are finite at every integer
///   and an anchor proves it: the form `G` for the lower limit 0 holds
///   everywhere ([`gosper_holds`]) and `s(N) = G(N) − G(m − 1)` identically
///   (Karr's additivity `Σ_m^n = Σ_0^n − Σ_0^{m−1}`).
/// * Else for `m ≥ F`, `N ≥ F − 1`, `F` the point from which the certificate
///   is proved ([`certificate_from`]) and the part of `s` in `m` is finite,
///   moved down while the single step `s(m = N = F − 1) = f(F − 1)` checks
///   exactly (at most [`MAX_KARR_SCAN`] steps).
///
/// Up to 0.60.1 the second case was `N ≥ m − 1` for every `m` (`Σ_{k=m}^{n}
/// C(k + 2, k)/2ᵏ` was `nan` at `m = −1, n = 3`, where it is 21/4, and
/// `−8` at `m = −6, n = −1`, where it is 0), or everywhere for a term
/// undefined below `F` (`Σ_{k=m}^{n} k·k! = (n + 1)! − m!` was `zoo` for the
/// empty sum at `m = −3, n = −4`).
fn symbolic_lower_holds(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    bound: ExprId,
    s: ExprId,
    proved: Option<i64>,
) -> Option<(Holds, Lower)> {
    let everywhere = (Holds::Everywhere, Lower::default());
    // The form for a lower limit that is a symbol of its own (`lo` may be an
    // expression, and may share symbols with `body`).
    let (m, sm) =
        if matches!(arena.node(lo), ExprNode::Symbol(_)) && !walk::contains(arena, body, lo) {
            (lo, s)
        } else {
            let m = subs::fresh_symbol(arena, "__sum_lower", &[body, var, lo, bound]);
            (m, gosper::gosper_sum(arena, body, var, m, bound)?)
        };
    let mut m_from = i64::MIN;
    let mut n_from = i64::MIN;
    for t in add_terms(arena, sm) {
        match (depends_on(arena, t, bound), depends_on(arena, t, m)) {
            (true, true) => return None,
            (true, false) => n_from = n_from.max(finite_from(arena, t, bound)?),
            (false, true) => m_from = m_from.max(finite_from(arena, t, m)?),
            (false, false) if is_finite_value(arena, t) => {}
            (false, false) => return None,
        }
    }
    let one = arena.one;
    if m_from == i64::MIN
        && n_from == i64::MIN
        && finite_from(arena, body, var) == Some(i64::MIN)
        && let zero = arena.zero
        && let Some(g) = gosper::gosper_sum(arena, body, var, zero, bound)
        && let Some(Holds::Everywhere) =
            gosper_holds(arena, body, var, zero, bound, g, true, proved)
    {
        let m_m1 = arena.sub(m, one);
        let g_lo = subs::subs(arena, g, bound, m_m1);
        let rhs = arena.sub(g, g_lo);
        if same_value(arena, sm, rhs) {
            return Some(everywhere);
        }
    }
    let mut from = proved?.max(m_from);
    if from == i64::MIN {
        // The certificate is proved, and `T` finite, at every integer.
        return Some(everywhere);
    }
    if !is_limit_point(from) {
        return None;
    }
    // `s(m = N = k)` against the term: is one step of the certificate right?
    let step = |arena: &mut Arena, k: i64| -> Step {
        let ke = arena.int(k);
        let t = subs::subs(arena, body, var, ke);
        let t = eval::eval(arena, t);
        if !is_finite_value(arena, t) {
            return Step::NoTerm;
        }
        let at = subs::subs(arena, sm, m, ke);
        if form_is(arena, at, bound, k, t) {
            Step::Right
        } else {
            Step::Wrong
        }
    };
    for k in [from, from + 1] {
        if matches!(step(arena, k), Step::Wrong) {
            return None;
        }
    }
    let mut pole = false;
    for _ in 0..MAX_KARR_SCAN {
        match step(arena, from - 1) {
            Step::Right => from -= 1,
            Step::Wrong => break,
            Step::NoTerm => {
                pole = true;
                break;
            }
        }
    }
    let mut lower = Lower::from(from, pole);
    if let Some(f) = &mut lower.from {
        f.dead_below = undefined_below(arena, body, var).is_some_and(|u| u >= from - 1);
    }
    Some((Holds::Everywhere, lower))
}

/// Is `a` equal to `b` (both evaluated): a zero difference, or one that
/// the simplifier proves 0.  Undefined values are equal to nothing.
fn same_value(arena: &mut Arena, a: ExprId, b: ExprId) -> bool {
    let a = eval::eval(arena, a);
    if !is_finite_value(arena, a) || !is_finite_value(arena, b) {
        return false;
    }
    let d = arena.sub(a, b);
    let d = eval::eval(arena, d);
    match as_rat(arena, d) {
        Some(r) => r.is_zero(),
        None => !walk::has_unevaluated(arena, d) && is_zero_expr(arena, d),
    }
}

/// Is `e` an exponential polynomial in `v`, `Σ c·vʲ·Π bᵢ^(aᵢ·v + cᵢ)` with
/// `v`-free `bᵢ`, `aᵢ`, `cᵢ`?  `C(P(v), m)` for an integer `m ≥ 0` is the
/// polynomial `P(P − 1)⋯(P − m + 1)/m!` at every integer (GKP).
fn is_exp_poly(arena: &mut Arena, e: ExprId, v: ExprId) -> bool {
    let expanded = arena.expand_expr(e);
    for t in add_terms(arena, expanded) {
        for f in mul_factors(arena, t) {
            let f = flatten_exponential(arena, f, v);
            if !depends_on(arena, f, v) || f == v {
                continue;
            }
            let (base, exp) = arena.as_base_exp(f);
            let ok = match *arena.node(base) {
                _ if !depends_on(arena, base, v) => linear_in_any(arena, exp, v).is_some(),
                ExprNode::Exp(x) => linear_in_any(arena, x, v).is_some(),
                ExprNode::Binomial(top, m) => {
                    as_i64(arena, exp).is_some_and(|p| p >= 0)
                        && as_i64(arena, m).is_some_and(|m| m >= 0)
                        && sym_poly_in(arena, top, v).is_some()
                }
                _ => sym_poly_in(arena, f, v).is_some(),
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// The largest integer `K` such that `e` evaluates to `0` at every integer
/// `v ≤ K`, from its shape: every term has a factor that vanishes there —
/// `1/(αv + β)!`, `1/Γ(αv + β)` (integers `α ≥ 1`, `β`) or `C(a, γv + δ)`
/// (integers `γ ≥ 1`, `δ`; a negative lower index, Graham–Knuth–Patashnik)
/// — and every other factor is finite there ([`finite_below`]).  `None`
/// when the shape shows nothing.
fn zero_below(arena: &mut Arena, e: ExprId, v: ExprId) -> Option<i64> {
    let mut bound = i64::MAX;
    for t in add_terms(arena, e) {
        let mut zero: Option<i64> = None;
        let mut finite = i64::MAX;
        for f in mul_factors(arena, t) {
            if !depends_on(arena, f, v) {
                if !is_finite_value(arena, f) {
                    return None;
                }
                continue;
            }
            if let Some(z) = vanishes_below(arena, f, v) {
                zero = Some(zero.map_or(z, |old: i64| old.max(z)));
                continue;
            }
            finite = finite.min(finite_below(arena, f, v)?);
        }
        bound = bound.min(zero?.min(finite));
    }
    (bound != i64::MAX).then_some(bound)
}

/// `(α, β)` with `e = α·v + β`, both integers (`α = 0` allowed).
fn integer_linear(arena: &Arena, e: ExprId, v: ExprId) -> Option<(i64, i64)> {
    let p = polybridge::expr_to_poly(arena, e, v)?;
    if p.degree().is_some_and(|d| d > 1) {
        return None;
    }
    let (a, b) = (p.coeff(1), p.coeff(0));
    if !a.is_integer() || !b.is_integer() {
        return None;
    }
    Some((a.to_integer().to_i64()?, b.to_integer().to_i64()?))
}

/// The largest `K` such that the factor `f` is 0 at every integer `v ≤ K`
/// (see [`zero_below`]).
fn vanishes_below(arena: &mut Arena, f: ExprId, v: ExprId) -> Option<i64> {
    let f = flatten_exponential(arena, f, v);
    let (base, exp) = arena.as_base_exp(f);
    let e = as_i64(arena, exp)?;
    match *arena.node(base) {
        // `1/(αv + β)!`: `(αv + β)!` is `zoo` for `αv + β ≤ −1`.
        ExprNode::Factorial(u) if e < 0 => {
            let (a, b) = integer_linear(arena, u, v)?;
            (a >= 1).then(|| (-1 - b).div_euclid(a))
        }
        // `1/Γ(αv + β)`: `Γ` is `zoo` for `αv + β ≤ 0`.
        ExprNode::Gamma(u) if e < 0 => {
            let (a, b) = integer_linear(arena, u, v)?;
            (a >= 1).then(|| (-b).div_euclid(a))
        }
        // `C(a, γv + δ)` with a negative lower index.
        ExprNode::Binomial(top, low) if e > 0 => {
            let (g, d) = integer_linear(arena, low, v)?;
            if g < 1 || (depends_on(arena, top, v) && integer_linear(arena, top, v).is_none()) {
                return None;
            }
            Some((-1 - d).div_euclid(g))
        }
        _ => None,
    }
}

/// The largest `K` such that the factor `f` is finite at every integer
/// `v ≤ K` (`i64::MAX`: everywhere): a polynomial, `b^(αv + β)` for a
/// nonzero number `b`, a positive power of `C(αv + β, γv + δ)` (integer
/// coefficients), a polynomial with rational coefficients to a negative
/// power (below its least integer root), `(αv + β)!` with `α ≤ −1`.
fn finite_below(arena: &mut Arena, f: ExprId, v: ExprId) -> Option<i64> {
    if sym_poly_in(arena, f, v).is_some() {
        return Some(i64::MAX);
    }
    let f = flatten_exponential(arena, f, v);
    let (base, exp) = arena.as_base_exp(f);
    if !depends_on(arena, base, v) {
        let nonzero = as_rat(arena, base).is_some_and(|r| !r.is_zero());
        return (nonzero && linear_in_any(arena, exp, v).is_some()).then_some(i64::MAX);
    }
    if let ExprNode::Exp(x) = *arena.node(f) {
        return linear_in_any(arena, x, v).map(|_| i64::MAX);
    }
    let e = as_i64(arena, exp)?;
    match *arena.node(base) {
        ExprNode::Binomial(top, low) if e > 0 => {
            integer_linear(arena, low, v)?;
            if depends_on(arena, top, v) {
                integer_linear(arena, top, v)?;
            }
            Some(i64::MAX)
        }
        ExprNode::Factorial(u) => {
            let (a, b) = integer_linear(arena, u, v)?;
            // `αv + β ≥ 0` for `v ≤ ⌊β/|α|⌋`.
            (a <= -1).then(|| b.div_euclid(-a))
        }
        _ if e < 0 => {
            let p = polybridge::expr_to_poly(arena, base, v)?;
            let (_, factors) = p.factor_over_z();
            let mut least = i64::MAX;
            for (fac, _) in factors {
                if fac.degree() != Some(1) {
                    continue;
                }
                let root = -fac.coeff(0) / fac.coeff(1);
                if root.is_integer() {
                    least = least.min(root.to_integer().to_i64()?);
                }
            }
            Some(least.saturating_sub(1))
        }
        _ => None,
    }
}

/// `⌈a/b⌉` for `b ≥ 1`.
fn ceil_div(a: i64, b: i64) -> Option<i64> {
    a.checked_neg()?.div_euclid(b).checked_neg()
}

/// The least `F` such that `e` is finite at every integer `v ≥ F`
/// (`i64::MIN`: at every integer), from its shape: every term a product
/// of factors that are finite from some point on — a polynomial, `b^(αv +
/// β)` for a nonzero number `b`, `exp` of a linear argument, a positive
/// power of `C(αv + β, γv + δ)` (integer coefficients), `(αv + β)!` or
/// `Γ(αv + β)` with integers `α ≥ 1`, `β` (or to a negative power: entire),
/// a polynomial with rational coefficients to a negative power (above
/// its greatest integer root), `C(αv + β, γv + δ)` to a negative power (from
/// where `0 ≤ γv + δ ≤ αv + β` stays), the logarithm of a polynomial over ℚ
/// (above its greatest integer root), and `sin`, `cos`, `sinh`, `cosh`,
/// `tanh`, `atan` of one.  `None` when the shape shows nothing.
fn finite_from(arena: &mut Arena, e: ExprId, v: ExprId) -> Option<i64> {
    let mut bound = i64::MIN;
    for t in add_terms(arena, e) {
        for f in mul_factors(arena, t) {
            bound = bound.max(factor_finite_from(arena, f, v)?);
        }
    }
    Some(bound)
}

/// [`finite_from`] of one factor.
fn factor_finite_from(arena: &mut Arena, f: ExprId, v: ExprId) -> Option<i64> {
    if !depends_on(arena, f, v) {
        return is_finite_value(arena, f).then_some(i64::MIN);
    }
    if sym_poly_in(arena, f, v).is_some() {
        return Some(i64::MIN);
    }
    let f = flatten_exponential(arena, f, v);
    let (base, exp) = arena.as_base_exp(f);
    if !depends_on(arena, base, v) {
        let nonzero = as_rat(arena, base).is_some_and(|r| !r.is_zero());
        return (nonzero && linear_in_any(arena, exp, v).is_some()).then_some(i64::MIN);
    }
    if let ExprNode::Exp(x) = *arena.node(f) {
        return linear_in_any(arena, x, v).map(|_| i64::MIN);
    }
    let past_roots = |arena: &mut Arena, u: ExprId| -> Option<i64> {
        let p = polybridge::expr_to_poly(arena, u, v)?;
        match greatest_integer_root(&p)? {
            Some(r) => r.checked_add(1),
            None => Some(i64::MIN),
        }
    };
    let Some(e) = as_i64(arena, exp) else {
        // `P(v)^(p/q)`: finite but at a root under a negative exponent.
        return if as_rat(arena, exp)?.is_positive() {
            polybridge::expr_to_poly(arena, base, v).map(|_| i64::MIN)
        } else {
            past_roots(arena, base)
        };
    };
    match *arena.node(base) {
        ExprNode::Binomial(top, low) if e > 0 => {
            integer_linear(arena, low, v)?;
            if depends_on(arena, top, v) {
                integer_linear(arena, top, v)?;
            }
            Some(i64::MIN)
        }
        ExprNode::Binomial(top, low) => {
            let (a, b) = integer_linear(arena, top, v)?;
            let (g, d) = integer_linear(arena, low, v)?;
            // `p·v + q ≥ 0` from some point on.
            let nonneg_from = |p: i64, q: i64| match p {
                0 if q >= 0 => Some(i64::MIN),
                1.. => ceil_div(q.checked_neg()?, p),
                _ => None,
            };
            let low_from = nonneg_from(g, d)?;
            Some(low_from.max(nonneg_from(a.checked_sub(g)?, b.checked_sub(d)?)?))
        }
        ExprNode::Ln(u) if e > 0 => past_roots(arena, u),
        ExprNode::Sin(u)
        | ExprNode::Cos(u)
        | ExprNode::Sinh(u)
        | ExprNode::Cosh(u)
        | ExprNode::Tanh(u)
        | ExprNode::Atan(u)
            if e > 0 =>
        {
            polybridge::expr_to_poly(arena, u, v).map(|_| i64::MIN)
        }
        ExprNode::Factorial(u) | ExprNode::Gamma(u) => {
            let (a, b) = integer_linear(arena, u, v)?;
            if a < 1 {
                return None;
            }
            if e < 0 {
                return Some(i64::MIN);
            }
            // `(αv + β)!` is finite for `αv + β ≥ 0`, `Γ(αv + β)` for `αv + β ≥ 1`.
            let least = if matches!(arena.node(base), ExprNode::Factorial(_)) {
                0
            } else {
                1
            };
            ceil_div(least - b, a)
        }
        _ if e < 0 => past_roots(arena, base),
        _ => None,
    }
}

/// The greatest `U` such that `e` is undefined (`zoo` or `nan`) at every
/// integer `v ≤ U`: some term has a factor `(αv + β)!` or `Γ(αv + β)`
/// (integers `α ≥ 1`, `β`) to a positive power, at a pole there — and a
/// product or sum with an undefined part is undefined.  `None` when no
/// term shows one.
fn undefined_below(arena: &mut Arena, e: ExprId, v: ExprId) -> Option<i64> {
    let mut bound: Option<i64> = None;
    for t in add_terms(arena, e) {
        for f in mul_factors(arena, t) {
            let (base, exp) = arena.as_base_exp(f);
            if !as_i64(arena, exp).is_some_and(|p| p > 0) {
                continue;
            }
            let (u, top) = match *arena.node(base) {
                // `(αv + β)!` is `zoo` for `αv + β ≤ −1`, `Γ(αv + β)` for `≤ 0`.
                ExprNode::Factorial(u) => (u, -1),
                ExprNode::Gamma(u) => (u, 0),
                _ => continue,
            };
            let Some((a, b)) = integer_linear(arena, u, v) else {
                continue;
            };
            if a >= 1 {
                let z = (top - b).div_euclid(a);
                bound = Some(bound.map_or(z, |old| old.max(z)));
            }
        }
    }
    bound
}

// ═══════════════════════════════════════════════════════════════════════════
// Polynomials in k with symbolic coefficients
// ═══════════════════════════════════════════════════════════════════════════

/// Decompose `expr` (after expansion) as `Σ c_j·var^j` where each `c_j` is
/// free of `var`.  Returns `None` if `expr` is not polynomial in `var`.
pub(crate) fn sym_poly_in(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Option<Vec<(usize, ExprId)>> {
    let expanded = arena.expand_expr(expr);
    let terms = add_terms(arena, expanded);
    let mut acc: Vec<(usize, Vec<ExprId>)> = Vec::new();
    for t in terms {
        let (power, coeff) = monomial_in(arena, t, var)?;
        if let Some(slot) = acc.iter_mut().find(|(p, _)| *p == power) {
            slot.1.push(coeff);
        } else {
            acc.push((power, vec![coeff]));
        }
    }
    acc.sort_by_key(|(p, _)| *p);
    let mut out = Vec::with_capacity(acc.len());
    for (p, coeffs) in acc {
        let c = add_all(arena, &coeffs);
        let c = eval::eval(arena, c);
        if !arena.is_zero_structural(c) {
            out.push((p, c));
        }
    }
    Some(out)
}

/// `t = c·var^p` with `c` free of `var`.
fn monomial_in(arena: &mut Arena, t: ExprId, var: ExprId) -> Option<(usize, ExprId)> {
    if !depends_on(arena, t, var) {
        return Some((0, t));
    }
    if t == var {
        return Some((1, arena.one));
    }
    match arena.node(t).clone() {
        ExprNode::Pow(base, exp) if base == var => {
            let n = as_i64(arena, exp)?;
            if n < 0 {
                return None;
            }
            Some((n as usize, arena.one))
        }
        ExprNode::Mul(ref factors) => {
            let mut power = 0usize;
            let mut consts = Vec::new();
            let mut seen_var = false;
            for &f in factors.iter() {
                if !depends_on(arena, f, var) {
                    consts.push(f);
                } else if f == var {
                    if seen_var {
                        return None;
                    }
                    seen_var = true;
                    power = 1;
                } else if let ExprNode::Pow(base, exp) = arena.node(f).clone()
                    && base == var
                {
                    let n = as_i64(arena, exp)?;
                    if n < 0 || seen_var {
                        return None;
                    }
                    seen_var = true;
                    power = n as usize;
                } else {
                    return None;
                }
            }
            let c = mul_all(arena, &consts);
            Some((power, c))
        }
        _ => None,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Faulhaber
// ═══════════════════════════════════════════════════════════════════════════

/// Coefficients (ascending) of the Faulhaber polynomial
/// `S_p(n) = Σ_{k=1}^{n} k^p` using `B₁ = +1/2`:
///
/// `S_p(n) = 1/(p+1) · Σ_{j=0}^{p} C(p+1, j) · B⁺_j · n^{p+1−j}` (the
/// crate's Bernoulli numbers are the `B⁺_j`).
pub(crate) fn faulhaber_coefficients(p: usize) -> Poly {
    let mut coeffs = vec![Q::zero(); p + 2];
    let inv = Q::one() / rat_i(p as i64 + 1);
    for j in 0..=p {
        let bj = bernoulli(j);
        if bj.is_zero() {
            continue;
        }
        let c = Q::from_integer(binomial((p + 1) as u64, j as u64));
        let power = p + 1 - j;
        coeffs[power] += &inv * c * bj;
    }
    Poly::from_coeffs(coeffs)
}

/// `Σ_{k=1}^{n} k^p` as an expression in `n`.
pub(crate) fn faulhaber_from_one(arena: &mut Arena, p: usize, n: ExprId) -> ExprId {
    let poly = faulhaber_coefficients(p);
    poly_at(arena, &poly, n)
}

/// Evaluate a rational-coefficient polynomial at an arbitrary expression.
fn poly_at(arena: &mut Arena, poly: &Poly, x: ExprId) -> ExprId {
    let mut terms = Vec::new();
    for (i, c) in poly.coeffs().iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let ce = rat_expr(arena, c.clone());
        let t = if i == 0 {
            ce
        } else {
            let xi = pow_rat(arena, x, &rat_i(i as i64));
            arena.mul(&[ce, xi])
        };
        terms.push(t);
    }
    let s = add_all(arena, &terms);
    eval::eval(arena, s)
}

/// `Σ_{k=lo}^{hi} P(k)` for a rational-coefficient polynomial `P`.
fn faulhaber_poly(arena: &mut Arena, poly: &Poly, lo: ExprId, hi: ExprId) -> ExprId {
    let sym: Vec<(usize, ExprId)> = poly
        .coeffs()
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, c)| (i, rat_expr(arena, c.clone())))
        .collect();
    faulhaber_sym(arena, &sym, lo, hi)
}

/// `Σ_{k=lo}^{hi} Σ_j c_j k^j = Σ_j c_j (S_j(hi) − S_j(lo − 1))`.
fn faulhaber_sym(arena: &mut Arena, poly: &[(usize, ExprId)], lo: ExprId, hi: ExprId) -> ExprId {
    let lo_is_one = as_i64(arena, lo) == Some(1);
    let one = arena.one;
    let lo_m1 = arena.sub(lo, one);
    let lo_m1 = eval::eval(arena, lo_m1);
    let mut terms = Vec::new();
    for &(p, c) in poly {
        let s_hi = faulhaber_from_one(arena, p, hi);
        let s = if lo_is_one {
            s_hi
        } else {
            let s_lo = faulhaber_from_one(arena, p, lo_m1);
            arena.sub(s_hi, s_lo)
        };
        terms.push(arena.mul(&[c, s]));
    }
    let total = add_all(arena, &terms);
    let expanded = arena.expand_expr(total);
    eval::eval(arena, expanded)
}

// ═══════════════════════════════════════════════════════════════════════════
// Terms that are 0 at all but finitely many integers
// ═══════════════════════════════════════════════════════════════════════════

/// The exponent polynomial `g` (over ℚ, in `var`) of a factor that is
/// `0^g(k)`: 1 where `g(k) = 0`, 0 where `g(k) > 0` and undefined where `g(k)
/// < 0`.  `0^|u|` is `0^(u²)`, and so is `KroneckerDelta(i, j)` with `u = i −
/// j`.  `None` for another factor.
fn zero_power_exponent(arena: &mut Arena, f: ExprId, var: ExprId) -> Option<Poly> {
    let (u, squared) = match *arena.node(f) {
        ExprNode::Pow(base, exp) if arena.is_zero_structural(base) => match *arena.node(exp) {
            ExprNode::Abs(u) => (u, true),
            _ => (exp, false),
        },
        ExprNode::KroneckerDelta(i, j) => (arena.sub(i, j), true),
        _ => return None,
    };
    if !depends_on(arena, u, var) {
        return None;
    }
    let p = polybridge::expr_to_poly(arena, u, var)?;
    (!p.is_constant()).then(|| if squared { &p * &p } else { p })
}

/// The integers `lo ≤ k ≤ hi` (`None`: no upper end) with `g(k) = 0`, and
/// whether `g(k) < 0` for some integer of the range.  A linear `g` is solved;
/// for another every integer up to Cauchy's bound on the roots is tried, at
/// most [`MAX_ENUMERATION_TERMS`] of them (`None` beyond), and past the bound
/// the sign is that of `g` just above it.
fn exponent_zeros(g: &Poly, lo: &BigInt, hi: Option<&BigInt>) -> Option<(Vec<BigInt>, bool)> {
    let deg = g.degree()?;
    let lead = g.leading_coeff()?;
    if hi.is_some_and(|h| h < lo) {
        return Some((Vec::new(), false));
    }
    if deg == 1 {
        let root = -(g.coeff(0) / lead);
        let negative = if lead.is_positive() {
            Q::from_integer(lo.clone()) < root
        } else {
            hi.is_none_or(|h| Q::from_integer(h.clone()) > root)
        };
        let at = root.is_integer().then(|| root.to_integer());
        let zeros = at
            .into_iter()
            .filter(|k| k >= lo && hi.is_none_or(|h| k <= h))
            .collect();
        return Some((zeros, negative));
    }
    let bound = g.coeffs()[..deg]
        .iter()
        .map(|c| (c / lead).abs())
        .fold(Q::zero(), |m, r| if r > m { r } else { m });
    let bound = bound.ceil().to_integer() + BigInt::from(2);
    let mut zeros = Vec::new();
    let mut negative = hi.is_none_or(|h| *h > bound)
        && g.eval(&Q::from_integer(lo.max(&bound).clone()))
            .is_negative();
    let end = hi.map_or(&bound, |h| h.min(&bound));
    if end - lo >= BigInt::from(MAX_ENUMERATION_TERMS) {
        return None;
    }
    let mut k = lo.clone();
    while k <= *end {
        let v = g.eval(&Q::from_integer(k.clone()));
        if v.is_zero() {
            zeros.push(k.clone());
        }
        negative |= v.is_negative();
        k += 1;
    }
    Some((zeros, negative))
}

/// [`finite_from`] with a `var`-free symbolic base allowed under a linear
/// exponent: `a^k` is undefined at the one point `a = 0`, `k < 0`.
fn rest_finite_from(arena: &mut Arena, e: ExprId, v: ExprId) -> Option<i64> {
    let mut bound = i64::MIN;
    for t in add_terms(arena, e) {
        for f in mul_factors(arena, t) {
            let flat = flatten_exponential(arena, f, v);
            let (base, exp) = arena.as_base_exp(flat);
            if !depends_on(arena, base, v)
                && is_finite_value(arena, base)
                && !arena.is_zero_structural(base)
                && linear_in_any(arena, exp, v).is_some()
            {
                continue;
            }
            bound = bound.max(factor_finite_from(arena, f, v)?);
        }
    }
    Some(bound)
}

/// `Σ_{k=lo}^{hi} body` (`hi = None`: `∞`) for a product `body` with a factor
/// that is 0 at all but finitely many integers `k` ([`zero_power_exponent`]):
/// the terms at those integers, added.  `None` when `body` has no such factor;
/// `Some(None)` when it has one and the sum is not known, or is undefined for
/// some upper limits only (`Σ_{k=0}^{n} 0^(3 − k)`, for `n > 3`).
///
/// The geometric rule read `0^(k − 1)` as `0^k·0^(−1)`, up to 0.63: `nan`
/// for `Σ_{k=1}^{∞} 0^(k − 1)` and for `k = 1..2049`, where the sum is 1 as
/// for `k = 1..5`, which is added term by term.
fn few_terms_sum(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: Option<ExprId>,
) -> Option<Option<FiniteClosed>> {
    let mut exponents = Vec::new();
    let mut rest = Vec::new();
    for f in mul_factors(arena, body) {
        match zero_power_exponent(arena, f, var) {
            Some(g) => exponents.push(g),
            None => rest.push(f),
        }
    }
    if exponents.is_empty() {
        return None;
    }
    let rest = mul_all(arena, &rest);
    Some(few_terms_value(arena, &exponents, rest, var, lo, hi))
}

fn few_terms_value(
    arena: &mut Arena,
    exponents: &[Poly],
    rest: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: Option<ExprId>,
) -> Option<FiniteClosed> {
    let integer = |arena: &Arena, e: ExprId| {
        as_rat(arena, e)
            .filter(|q| q.is_integer())
            .map(|q| q.to_integer())
    };
    let finite_from = rest_finite_from(arena, rest, var)?;
    let at = |arena: &mut Arena, k: &BigInt| -> Option<ExprId> {
        let ke = rat_expr(arena, Q::from_integer(k.clone()));
        let v = subs::subs(arena, rest, var, ke);
        let v = eval::eval(arena, v);
        is_finite_value(arena, v).then_some(v)
    };
    let lo_i = integer(arena, lo);
    let hi_i = hi.and_then(|h| integer(arena, h));

    // One factor `0^(αk + β)` with `α > 0`: undefined below `c = ⌈−β/α⌉`, 0
    // above, so `T(k) = −f(c)·0^(k + 1 − c)` is an antidifference for `k ≥ c −
    // 1`, whatever the limits.
    if let [g] = exponents
        && g.degree() == Some(1)
        && g.coeff(1).is_positive()
    {
        let root = -(g.coeff(0) / g.coeff(1));
        let c = root.ceil().to_integer();
        let c_i = c.to_i64().filter(|&v| is_limit_point(v));
        let symbolic = lo_i.is_none() || (hi.is_some() && hi_i.is_none());
        if let Some(c_i) = c_i
            && symbolic
            && finite_from <= c_i
            && lo_i.as_ref().is_none_or(|l| *l >= c)
        {
            let value = if root.is_integer() {
                let first = at(arena, &c)?;
                let zero = arena.zero;
                let from = arena.int(c_i);
                let below = arena.sub(lo, from);
                let mut parts = vec![arena.pow(zero, below)];
                if let Some(hi) = hi {
                    let next = arena.int(1 - c_i);
                    let above = arena.add(&[hi, next]);
                    let above = arena.pow(zero, above);
                    parts.push(arena.neg(above));
                }
                let jump = add_all(arena, &parts);
                arena.mul(&[first, jump])
            } else {
                arena.zero
            };
            return Some(FiniteClosed {
                value,
                holds: Holds::Everywhere,
                lower: Lower::from(c_i, true),
            });
        }
    }

    // Otherwise from a number on: the integers where every factor is 1.
    let lo_i = lo_i?;
    if BigInt::from(finite_from) > lo_i {
        return None;
    }
    let mut points: Option<Vec<BigInt>> = None;
    for g in exponents {
        let (zeros, negative) = exponent_zeros(g, &lo_i, hi_i.as_ref())?;
        if negative {
            // An undefined term: no sum (`pole_in_range`).
            return hi_i
                .is_some()
                .then(|| FiniteClosed::everywhere(arena.complex_infinity()));
        }
        points = Some(match points {
            None => zeros,
            Some(old) => old.into_iter().filter(|k| zeros.contains(k)).collect(),
        });
    }
    let points = points?;
    let mut terms = Vec::with_capacity(points.len());
    for k in &points {
        terms.push(at(arena, k)?);
    }
    let value = add_all(arena, &terms);
    let last = points.into_iter().max().unwrap_or(lo_i - BigInt::one());
    let holds = if hi.is_some() && hi_i.is_none() {
        Holds::at_least(rat_expr(arena, Q::from_integer(last)))
    } else {
        Holds::Everywhere
    };
    Some(FiniteClosed::upper(value, holds))
}

// ═══════════════════════════════════════════════════════════════════════════
// Rational functions of k: partial fractions + harmonic / digamma
// ═══════════════════════════════════════════════════════════════════════════

/// A pole term `c·(k + β)^(−m)`.
#[derive(Debug, Clone)]
struct PoleTerm {
    c: Q,
    beta: Q,
    m: u32,
}

/// Decompose a rational function of `var` (rational coefficients) into a
/// polynomial part and pole terms.  Returns `None` if `body` is not a
/// rational function with a non-constant denominator, or has a pole term
/// that is not of the form `c/(αk+β)^m`.
fn rational_decompose(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
) -> Option<(Poly, Vec<PoleTerm>)> {
    let body = combine_fractions(arena, body);
    let (n, d) = polybridge::as_numer_denom(arena, body);
    let np = polybridge::expr_to_poly(arena, n, var)?;
    let dp = polybridge::expr_to_poly(arena, d, var)?;
    if dp.is_zero() || dp.is_constant() || np.is_zero() {
        return None;
    }
    let decomposed = apart::apart(arena, body, var);
    let terms = add_terms(arena, decomposed);
    let mut poly_part = Poly::zero();
    let mut poles = Vec::new();
    for t in terms {
        if let Some(p) = polybridge::expr_to_poly(arena, t, var) {
            poly_part = &poly_part + &p;
            continue;
        }
        poles.push(as_pole_term(arena, t, var)?);
    }
    Some((poly_part, poles))
}

fn as_pole_term(arena: &mut Arena, t: ExprId, var: ExprId) -> Option<PoleTerm> {
    let (c, rest) = arena.as_coeff_term(t);
    let ExprNode::Pow(base, exp) = arena.node(rest).clone() else {
        return None;
    };
    let e = as_i64(arena, exp)?;
    if e >= 0 {
        return None;
    }
    let m = (-e) as u32;
    let (alpha, beta0) = linear_in(arena, base, var)?;
    // c·(αk+β')^(−m) = c·α^(−m)·(k + β'/α)^(−m)
    let coeff = c * rat_pow_i(&alpha, -(m as i64));
    Some(PoleTerm {
        c: coeff,
        beta: beta0 / alpha,
        m,
    })
}

/// Group poles by `(m, frac(β))`; each group sorted by `β`.
fn group_poles(poles: &[PoleTerm]) -> Vec<Vec<PoleTerm>> {
    let mut groups: Vec<Vec<PoleTerm>> = Vec::new();
    for p in poles {
        let fp = frac_part(&p.beta);
        if let Some(g) = groups
            .iter_mut()
            .find(|g| g[0].m == p.m && frac_part(&g[0].beta) == fp)
        {
            g.push(p.clone());
        } else {
            groups.push(vec![p.clone()]);
        }
    }
    for g in &mut groups {
        g.sort_by(|a, b| a.beta.cmp(&b.beta));
    }
    groups
}

/// `G_m(x)` — the "partial sum function" for `Σ 1/(k+β)^m`:
/// `harmonic(x)` for integer offsets and `m = 1`, `digamma(x+1)` otherwise.
fn partial_sum_fn(arena: &mut Arena, x: ExprId, integer_offsets: bool) -> ExprId {
    if integer_offsets {
        arena.harmonic(x)
    } else {
        let one = arena.one;
        let x1 = arena.add(&[x, one]);
        arena.digamma(x1)
    }
}

/// `T(N) = Σ_i c_i G_m(N + β_i)` re-expressed relative to the smallest `β`
/// in the group, so that integer-shifted poles telescope exactly.
///
/// Poles more than [`MAX_TELESCOPE_SHIFT`] beyond the smallest `β` are not
/// expanded term by term; for `m = 1` they keep their own
/// `harmonic` / `digamma` value instead (still exact, just less compact).
/// Returns `None` if the group needs a generalised harmonic number
/// (`m ≥ 2` with non-zero total coefficient, or a far `m ≥ 2` pole).
fn pole_group_partial(arena: &mut Arena, group: &[PoleTerm], n_expr: ExprId) -> Option<ExprId> {
    let m = group[0].m;
    let b0 = group[0].beta.clone();
    let integer_offsets = b0.is_integer();
    let mut terms = Vec::new();
    let mut csum = Q::zero();
    let mut far = Vec::new();
    for p in group {
        let d = (&p.beta - &b0).to_integer().to_i64()?;
        if d > MAX_TELESCOPE_SHIFT {
            far.push(p);
            continue;
        }
        csum += &p.c;
        for j in 1..=d {
            let shift = &b0 + rat_i(j);
            let x = add_rat(arena, n_expr, &shift);
            let inv = pow_rat(arena, x, &rat_i(-(m as i64)));
            let ce = rat_expr(arena, p.c.clone());
            terms.push(arena.mul(&[ce, inv]));
        }
    }
    if !csum.is_zero() {
        let x = add_rat(arena, n_expr, &b0);
        let g = if m == 1 {
            partial_sum_fn(arena, x, integer_offsets)
        } else {
            polygamma_partial_sum(arena, x, m)
        };
        let ce = rat_expr(arena, csum);
        terms.push(arena.mul(&[ce, g]));
    }
    for p in far {
        let x = add_rat(arena, n_expr, &p.beta);
        let g = if m == 1 {
            partial_sum_fn(arena, x, integer_offsets)
        } else {
            polygamma_partial_sum(arena, x, m)
        };
        let ce = rat_expr(arena, p.c.clone());
        terms.push(arena.mul(&[ce, g]));
    }
    Some(add_all(arena, &terms))
}

/// `G_m(y) = (−1)^{m−1}·ψ^{(m−1)}(y + 1)/(m − 1)!` for `m ≥ 2`, the partial
/// sum function of `1/y^m`: `G_m(y) − G_m(y − 1) = 1/y^m` by the recurrence
/// `ψ^{(k)}(y + 1) = ψ^{(k)}(y) + (−1)^k k!/y^{k+1}` (DLMF 5.15.5).  It is
/// `ζ(m) − ζ(m, y + 1)`, i.e. SymPy's `harmonic(y, m) − ζ(m)`, and `eval`
/// folds it exactly at integers.  Before 0.31 a group needing it was
/// refused: `Σ_{k=1}^{n} 1/k²` had no closed form (SymPy:
/// `summation(1/k**2, (k, 1, n))` → `harmonic(n, 2)`).
fn polygamma_partial_sum(arena: &mut Arena, y: ExprId, m: u32) -> ExprId {
    let one = arena.one;
    let y1 = arena.add(&[y, one]);
    let order = arena.int(i64::from(m) - 1);
    let psi = arena.polygamma(order, y1);
    let mut c = Q::one() / Q::from_integer(factorial(u64::from(m) - 1));
    if m % 2 == 1 {
        // (−1)^{m−1} = 1 for odd m
    } else {
        c = -c;
    }
    let ce = rat_expr(arena, c);
    arena.mul(&[ce, psi])
}

/// `Σ_{k=lo}^{hi} (αk + β)^(−m)` for a rational `α ≠ 0`, an integer
/// `m ≥ 1` and a symbolic `k`-free `β` (the rational-coefficient case is
/// [`rational_sum_finite`]): `α^(−m)·(G_m(hi + β/α) − G_m(lo − 1 + β/α))`
/// with `G_1 = harmonic` (`H(x) − H(x − 1) = 1/x` for every `x` that is
/// not a negative integer) and [`polygamma_partial_sum`] for `m ≥ 2`.
/// `Σ_{k=1}^{n} 1/(n + k)` was refused (it is `harmonic(2n) − harmonic(n)`;
/// SymPy 1.14 leaves the `Sum` unevaluated).
fn symbolic_pole_sum(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    let ExprNode::Pow(base, exp) = *arena.node(body) else {
        return None;
    };
    let m = -as_i64(arena, exp)?;
    if !(1..=MAX_RESIDUE_DEGREE as i64).contains(&m) {
        return None;
    }
    let (alpha, beta) = linear_in_sym(arena, base, var)?;
    if as_rat(arena, beta).is_some() {
        return None;
    }
    let inv_alpha = rat_expr(arena, Q::one() / &alpha);
    let shift = arena.mul(&[beta, inv_alpha]);
    let one = arena.one;
    let hi_x = arena.add(&[hi, shift]);
    let lo_m1 = arena.sub(lo, one);
    let lo_x = arena.add(&[lo_m1, shift]);
    let partial = |arena: &mut Arena, x: ExprId| -> ExprId {
        let x = eval::eval(arena, x);
        if m == 1 {
            arena.harmonic(x)
        } else {
            polygamma_partial_sum(arena, x, m as u32)
        }
    };
    let scale = rat_expr(arena, rat_pow_i(&alpha, -m));
    // `G_m(lo − 1 + β/α)` is at a pole for an integer `lo + β/α ≤ 0`: `Σ_{k=1}^{n}
    // 1/(n + k) = H(2n) − H(n)` holds for `n ≥ 0`, and `Σ_{k=0}^{n} 1/(k + a) =
    // H(n + a) − H(a − 1)` for `a > 0` and for an `a` that is no integer.
    let lower = shifted_lower(arena, lo, hi, shift);
    // Every `k + β/α` of the range negative (`hi + β/α` a negative integer:
    // the range ends before the pole): with `j = −(k + β/α)` the sum is
    // `(−1)^m·Σ_{j=J₁}^{J₂} j^(−m)`, `J₁ = −(hi + β/α)`, `J₂ = −(lo + β/α)`.
    // `G_m` at the negative integers it reaches otherwise is a pole on
    // both ends: `Σ_{x=0}^{b−1} (x − b)^(−2)` for an integer `b` was `zoo`
    // (it is `π²/6 − ψ′(b + 1)`).
    let hi_v = eval::eval(arena, hi_x);
    if let Some(h) = as_i64(arena, hi_v)
        && h < 0
    {
        let j1_m1 = arena.int(-h - 1);
        let neg_lo = arena.neg(lo_x);
        let j2 = arena.sub(neg_lo, one);
        let top = partial(arena, j2);
        let bottom = partial(arena, j1_m1);
        let diff = arena.sub(top, bottom);
        let sign = arena.int(if m % 2 == 0 { 1 } else { -1 });
        return Some(FiniteClosed::everywhere(arena.mul(&[scale, sign, diff])));
    }
    let top = partial(arena, hi_x);
    let bottom = partial(arena, lo_x);
    let diff = arena.sub(top, bottom);
    Some(FiniteClosed {
        value: arena.mul(&[scale, diff]),
        holds: Holds::Everywhere,
        lower,
    })
}

/// The condition that `lo + shift` is no integer `≤ 0` (nothing where `hi +
/// shift ≥ 0`: a term is at a pole then) of a form in `H`, `ψ` or `Γ` of `lo +
/// shift` and `hi + shift`.  A `shift` made of the limits' own symbols is an
/// integer as they are.  A free parameter in it was taken as generic up to
/// 0.63: `Σ_{k=0}^{n} 1/(k + a)` was `nan` at `a = −5`, `n = 3`, where it is
/// −77/60.
fn shifted_lower(arena: &mut Arena, lo: ExprId, hi: ExprId, shift: ExprId) -> Lower {
    let limit_symbols: Vec<ExprId> = [lo, hi]
        .iter()
        .flat_map(|&e| walk::free_symbols(arena, e))
        .collect();
    let own = walk::free_symbols(arena, shift);
    let integers = !own.is_empty() && own.iter().all(|s| limit_symbols.contains(s));
    let first = arena.add(&[lo, shift]);
    let first = eval::eval(arena, first);
    let last = arena.add(&[hi, shift]);
    let last = eval::eval(arena, last);
    Lower {
        shifted: vec![ShiftedEnds {
            first,
            last,
            integers,
        }],
        ..Lower::default()
    }
}

/// Where the antidifference `T` of a group of poles `c_i/(k + β_i)^m`
/// ([`pole_group_partial`]) is finite at `lo − 1`: nothing to exclude for
/// offsets that are not integers; `T` rational (the coefficients add up to
/// 0) with its poles at `lo = 1 − β_max … −β_min`; or with a harmonic or
/// polygamma function, at a pole for every `lo ≤ −β_min`.  The term is at a
/// pole at `k = −β_min`.
fn pole_group_lower(group: &[PoleTerm]) -> Option<Lower> {
    let (Some(first), Some(last)) = (group.first(), group.last()) else {
        return Some(Lower::default());
    };
    if !first.beta.is_integer() {
        return Some(Lower::default());
    }
    let small = |q: &Q| q.to_integer().to_i64().filter(|&v| is_limit_point(v));
    let (least, most) = (small(&first.beta)?, small(&last.beta)?);
    let total: Q = group.iter().map(|p| p.c.clone()).sum();
    if total.is_zero() && most - least <= MAX_TELESCOPE_SHIFT {
        return Some(Lower {
            outside: Some((1 - most, -least)),
            ..Lower::default()
        });
    }
    Some(Lower::from(1 - least, true))
}

fn rational_sum_finite(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    let (poly_part, poles) = rational_decompose(arena, body, var)?;
    let mut lower = Lower::default();
    let mut parts = Vec::new();
    if !poly_part.is_zero() {
        parts.push(faulhaber_poly(arena, &poly_part, lo, hi));
    }
    let one = arena.one;
    let lo_m1 = arena.sub(lo, one);
    let lo_m1 = eval::eval(arena, lo_m1);
    for group in group_poles(&poles) {
        let t_hi = pole_group_partial(arena, &group, hi)?;
        let t_lo = pole_group_partial(arena, &group, lo_m1)?;
        parts.push(arena.sub(t_hi, t_lo));
        lower = lower.and(pole_group_lower(&group)?);
    }
    let total = add_all(arena, &parts);
    Some(FiniteClosed {
        value: eval::eval(arena, total),
        holds: Holds::Everywhere,
        lower,
    })
}

/// Infinite rational sums `Σ_{k=lo}^{∞} N(k)/D(k)`.
fn rational_sum_infinite(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let (poly_part, poles) = rational_decompose(arena, body, var)?;
    if !poly_part.is_zero() {
        let lc = poly_part.leading_coeff().cloned().unwrap_or_else(Q::zero);
        return Some(SumOutcome::Divergent(infinity_of_sign(
            arena,
            SignSet::from_ordering(lc.cmp(&Q::zero())),
        )));
    }
    // Simple poles: total coefficient must vanish for convergence.
    let simple_total: Q = poles.iter().filter(|p| p.m == 1).map(|p| p.c.clone()).sum();
    if !simple_total.is_zero() {
        return Some(SumOutcome::Divergent(infinity_of_sign(
            arena,
            SignSet::from_ordering(simple_total.cmp(&Q::zero())),
        )));
    }
    // Integer-offset simple poles: use harmonic numbers only if their
    // own coefficient sum vanishes (so Euler's γ cancels); otherwise digamma.
    let int_simple_total: Q = poles
        .iter()
        .filter(|p| p.m == 1 && p.beta.is_integer())
        .map(|p| p.c.clone())
        .sum();
    let use_harmonic = int_simple_total.is_zero();

    let mut parts = Vec::new();
    for group in group_poles(&poles) {
        let m = group[0].m;
        let b0 = group[0].beta.clone();
        let csum: Q = group.iter().map(|p| p.c.clone()).sum();
        if m == 1 {
            // Σ_{k=lo}^{∞} Σ_i c_i/(k+β_i) = −Σ_i c_i ψ(lo + β_i)   (Σ c_i = 0 overall)
            // Within the group, ψ(x + d) = ψ(x) + Σ_{j<d} 1/(x+j), so only the
            // group's total coefficient multiplies a ψ / harmonic value.
            // Poles shifted by more than MAX_TELESCOPE_SHIFT keep their own ψ.
            let x0 = add_rat(arena, lo, &b0);
            let psi = |arena: &mut Arena, x: ExprId, integer: bool| -> ExprId {
                if use_harmonic && integer {
                    // ψ(x) = H_{x−1} − γ; γ cancels overall.
                    let one = arena.one;
                    let xm1 = arena.sub(x, one);
                    let xm1 = eval::eval(arena, xm1);
                    arena.harmonic(xm1)
                } else {
                    arena.digamma(x)
                }
            };
            let mut near_sum = Q::zero();
            for p in &group {
                let d = (&p.beta - &b0).to_integer().to_i64()?;
                if d > MAX_TELESCOPE_SHIFT {
                    let x = add_rat(arena, lo, &p.beta);
                    let g = psi(arena, x, p.beta.is_integer());
                    let ce = rat_expr(arena, -p.c.clone());
                    parts.push(arena.mul(&[ce, g]));
                    continue;
                }
                near_sum += &p.c;
                for j in 0..d {
                    let x = add_rat(arena, x0, &rat_i(j));
                    let inv = pow_rat(arena, x, &(-Q::one()));
                    let ce = rat_expr(arena, -p.c.clone());
                    parts.push(arena.mul(&[ce, inv]));
                }
            }
            if !near_sum.is_zero() {
                let g = psi(arena, x0, b0.is_integer());
                let ce = rat_expr(arena, -near_sum);
                parts.push(arena.mul(&[ce, g]));
            }
        } else if csum.is_zero() {
            // Pure telescoping: −Σ_i c_i Σ_{j=0}^{d_i−1} (lo + β_0 + j)^(−m)
            for p in &group {
                let d = (&p.beta - &b0).to_integer().to_i64()?;
                if d > MAX_TELESCOPE_SHIFT {
                    return None;
                }
                for j in 0..d {
                    let shift = &b0 + rat_i(j);
                    let x = add_rat(arena, lo, &shift);
                    let inv = pow_rat(arena, x, &rat_i(-(m as i64)));
                    let ce = rat_expr(arena, -p.c.clone());
                    parts.push(arena.mul(&[ce, inv]));
                }
            }
        } else {
            // Each term is a Hurwitz zeta value ζ(m, lo+β): in closed form
            // for integer and half-integer offsets, else as the polygamma
            // `(−1)^m ψ^{(m−1)}(q)/(m−1)!` (`Σ_{k≥m} 1/k² = ψ′(m)` for a
            // symbolic `m`, `Σ_{k≥0} 1/(k + 1/3)² = ψ′(1/3)` were refused;
            // SymPy 1.14 gives the same values as `lerchphi(1, 2, m)` and a
            // polylog expression).
            for p in &group {
                let x = add_rat(arena, lo, &p.beta);
                let q = eval::eval(arena, x);
                let closed =
                    as_rat(arena, q).and_then(|qr| hurwitz_zeta_closed(arena, m as usize, &qr));
                let z = match closed {
                    Some(z) => z,
                    None => {
                        if as_rat(arena, q).is_some_and(|qr| !qr.is_positive()) {
                            return None;
                        }
                        let one = arena.one;
                        let qm1 = arena.sub(q, one);
                        let qm1 = eval::eval(arena, qm1);
                        // ζ(m, q) = −G_m(q − 1) with G_m of [`polygamma_partial_sum`]
                        let g = polygamma_partial_sum(arena, qm1, m);
                        arena.neg(g)
                    }
                };
                let ce = rat_expr(arena, p.c.clone());
                parts.push(arena.mul(&[ce, z]));
            }
        }
    }
    let total = add_all(arena, &parts);
    Some(SumOutcome::Closed(eval::eval(arena, total)))
}

// ═══════════════════════════════════════════════════════════════════════════
// Zeta-type constants
// ═══════════════════════════════════════════════════════════════════════════

/// `ζ(2m) = (−1)^{m+1} B_{2m} (2π)^{2m} / (2·(2m)!)` — returns the rational
/// factor `r` such that `ζ(2m) = r·π^{2m}`.
pub(crate) fn zeta_even_rational(m: usize) -> Q {
    let two_m = 2 * m;
    let b = bernoulli(two_m);
    let sign = if m % 2 == 1 { Q::one() } else { -Q::one() };
    let two_pow = rat_pow_i(&rat_i(2), two_m as i64);
    let denom = Q::from_integer(factorial(two_m as u64)) * rat_i(2);
    sign * b * two_pow / denom
}

/// Euler numbers `E_0, E_2, E_4, …` (E_{2n} for the given `n`).
pub(crate) fn euler_number(n: usize) -> BigInt {
    // Σ_{k=0}^{n} C(2n, 2k) E_{2k} = 0 for n ≥ 1, E_0 = 1.
    let mut e = vec![BigInt::one()];
    for nn in 1..=n {
        let mut acc = BigInt::zero();
        for (k, ek) in e.iter().enumerate() {
            acc += binomial(2 * nn as u64, 2 * k as u64) * ek;
        }
        e.push(-acc);
    }
    e[n].clone()
}

/// The largest exponent `p` of a `p`-series whose closed form needs the
/// Bernoulli number `B_p` (`ζ(p)`, even `p`) or the Euler number `E_{p−1}`
/// (`β(p)`, odd `p`): `B₃₀₀₀₀` takes seconds (`ntheory::bernoulli` and
/// `ntheory::euler_number` have the same bound).  Beyond it `ζ(p)` stays a
/// node and `β(p)` is refused: up to 0.57 `Σ_{k≥1} 1/k^(2⁵³)` asked the
/// tangent-number table behind `B_p` for 144 PB and aborted the process,
/// and `1/k^65536` ran for minutes.  The closed forms that need only the
/// powers `2^p`, `j^(−p)` are bounded by the bits of those powers
/// ([`exact_power_exponent`]).
const MAX_EXACT_SERIES_EXPONENT: usize = 30_000;

/// Whether `2^p` (and `j^p` for the shifts `j ≤ MAX_TELESCOPE_SHIFT`) may be
/// formed exactly: `p` within [`cast::MAX_POWER_BITS`](crate::base::cast::MAX_POWER_BITS),
/// the bit bound of exact powers.
fn exact_power_exponent(p: usize) -> bool {
    crate::base::cast::bounded_len(p, crate::base::cast::MAX_POWER_BITS).is_some()
}

/// Exact value of `ζ(p)` for integer `p ≥ 2`.
///
/// Even `p` gives the elementary closed form (`ζ(2) = π²/6`, `ζ(4) = π⁴/90`,
/// …, via Bernoulli numbers) up to [`MAX_EXACT_SERIES_EXPONENT`]; odd
/// `p ≥ 3` has no elementary closed form and is returned as the `Zeta(p)`
/// node (`ζ(3)` is Apéry's constant), as is an even `p` beyond the bound.
/// Returns `None` for `p < 2` (the harmonic series diverges) and beyond
/// `i64`.
pub(crate) fn zeta_value(arena: &mut Arena, p: usize) -> Option<ExprId> {
    if p < 2 {
        return None;
    }
    if p % 2 == 1 || p > MAX_EXACT_SERIES_EXPONENT {
        let pe = arena.int(i64::try_from(p).ok()?);
        return Some(arena.zeta(pe));
    }
    let r = zeta_even_rational(p / 2);
    let re = rat_expr(arena, r);
    let pi = arena.pi;
    let pip = pow_rat(arena, pi, &rat_i(p as i64));
    let v = arena.mul(&[re, pip]);
    Some(eval::eval(arena, v))
}

/// Dirichlet eta `η(p) = Σ_{k≥1} (−1)^{k+1}/k^p = (1 − 2^{1−p}) ζ(p)`; `η(1) = ln 2`.
fn eta_value(arena: &mut Arena, p: usize) -> Option<ExprId> {
    if p == 1 {
        let two = arena.int(2);
        return Some(arena.ln(two));
    }
    if !exact_power_exponent(p) {
        return None;
    }
    let z = zeta_value(arena, p)?;
    let factor = Q::one() - rat_pow_i(&rat_i(2), 1 - p as i64);
    let fe = rat_expr(arena, factor);
    let v = arena.mul(&[fe, z]);
    Some(eval::eval(arena, v))
}

/// Dirichlet beta `β(p) = Σ_{k≥0} (−1)^k/(2k+1)^p`; closed form for odd `p`:
/// `β(2m+1) = (−1)^m E_{2m} π^{2m+1} / (4^{m+1} (2m)!)`, and `β(2) = G`
/// (Catalan's constant).  Even `p ≥ 4` has no known closed form.
fn dirichlet_beta_value(arena: &mut Arena, p: usize) -> Option<ExprId> {
    if p == 2 {
        return Some(arena.catalan);
    }
    if p.is_multiple_of(2) || p > MAX_EXACT_SERIES_EXPONENT {
        return None;
    }
    let m = (p - 1) / 2;
    let e = euler_number(m);
    let sign = if m.is_multiple_of(2) {
        BigInt::one()
    } else {
        -BigInt::one()
    };
    let denom = rat_pow_i(&rat_i(4), m as i64 + 1) * Q::from_integer(factorial(2 * m as u64));
    let r = Q::from_integer(sign * e) / denom;
    let re = rat_expr(arena, r);
    let pi = arena.pi;
    let pip = pow_rat(arena, pi, &rat_i(p as i64));
    let v = arena.mul(&[re, pip]);
    Some(eval::eval(arena, v))
}

/// Hurwitz zeta `ζ(m, q) = Σ_{k≥0} 1/(k+q)^m` for integer `m ≥ 2` and the
/// rational offsets we can handle exactly: positive integers and
/// half-integers, with `m` even.
fn hurwitz_zeta_closed(arena: &mut Arena, m: usize, q: &Q) -> Option<ExprId> {
    if m < 2 || !q.is_positive() {
        return None;
    }
    if q.is_integer() {
        let qi = q.to_integer().to_i64()?;
        // `j^(−m)` for `j < q` is exact.
        if qi > MAX_TELESCOPE_SHIFT || (qi > 1 && !exact_power_exponent(m)) {
            return None;
        }
        let z = zeta_value(arena, m)?;
        let mut acc = Q::zero();
        for j in 1..qi {
            acc += rat_pow_i(&rat_i(j), -(m as i64));
        }
        let ce = rat_expr(arena, -acc);
        let v = arena.add(&[z, ce]);
        return Some(eval::eval(arena, v));
    }
    // half-integer q = n + 1/2 with n ≥ 0: ζ(m, 1/2) = (2^m − 1) ζ(m)
    let two_q = q * rat_i(2);
    if two_q.is_integer() {
        let n = ((q - Q::new(BigInt::one(), BigInt::from(2))).to_integer()).to_i64()?;
        if !(0..=MAX_TELESCOPE_SHIFT).contains(&n) || !exact_power_exponent(m) {
            return None;
        }
        let z = zeta_value(arena, m)?;
        let factor = rat_pow_i(&rat_i(2), m as i64) - Q::one();
        let mut acc = Q::zero();
        for j in 0..n {
            let x = rat_i(j) + Q::new(BigInt::one(), BigInt::from(2));
            acc += rat_pow_i(&x, -(m as i64));
        }
        let fe = rat_expr(arena, factor);
        let ce = rat_expr(arena, -acc);
        let fz = arena.mul(&[fe, z]);
        let v = arena.add(&[fz, ce]);
        return Some(eval::eval(arena, v));
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// Telescoping  g(k) − g(k+d)
// ═══════════════════════════════════════════════════════════════════════════

/// If `terms = [A, B]` with `B(k+d) = −A(k)` (or vice versa) for some
/// `d ∈ {1,2,3}`, returns `(g, d)` such that `body = g(k) − g(k+d)`.
fn telescoping_form(arena: &mut Arena, terms: &[ExprId], var: ExprId) -> Option<(ExprId, i64)> {
    if terms.len() != 2 {
        return None;
    }
    let (a, b) = (terms[0], terms[1]);
    for d in 1..=3i64 {
        let de = arena.int(d);
        let shifted_var = arena.add(&[var, de]);
        let b_shift = subs::subs(arena, b, var, shifted_var);
        let test = arena.add(&[a, b_shift]);
        if is_zero_expr(arena, test) {
            return Some((b, d));
        }
        let a_shift = subs::subs(arena, a, var, shifted_var);
        let test = arena.add(&[b, a_shift]);
        if is_zero_expr(arena, test) {
            return Some((a, d));
        }
    }
    None
}

fn telescoping_finite(
    arena: &mut Arena,
    terms: &[ExprId],
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    let (g, d) = telescoping_form(arena, terms, var)?;
    // Σ_{k=lo}^{hi} [g(k) − g(k+d)] = Σ_{j=0}^{d−1} [g(lo+j) − g(hi+1+j)]
    let mut parts = Vec::new();
    for j in 0..d {
        let je = arena.int(j);
        let lo_j = arena.add(&[lo, je]);
        let hi_j = arena.int(j + 1);
        let hi_j = arena.add(&[hi, hi_j]);
        let g_lo = subs::subs(arena, g, var, lo_j);
        let g_hi = subs::subs(arena, g, var, hi_j);
        parts.push(arena.sub(g_lo, g_hi));
    }
    let total = add_all(arena, &parts);
    let value = eval::eval(arena, total);
    // `g` finite from `F` on: right for `lo ≥ F`, `hi ≥ F − 1`.  A `g` whose
    // shape shows no `F`: right where every `g(lo + j)` is part of a term.
    let (holds, lower) = match finite_from(arena, g, var) {
        Some(i64::MIN) => (Holds::Everywhere, Lower::default()),
        Some(from) if is_limit_point(from) => {
            let below = arena.int(from - 1);
            let t = add_all(arena, terms);
            let t = subs::subs(arena, t, var, below);
            let t = eval::eval(arena, t);
            let pole = !is_finite_value(arena, t);
            (Holds::Everywhere, Lower::from(from, pole))
        }
        _ if as_i64(arena, lo).is_some() => (Holds::Everywhere, Lower::default()),
        _ => {
            let h = add_rat(arena, lo, &rat_i(d - 1));
            (Holds::at_least(h), Lower::default())
        }
    };
    Some(FiniteClosed {
        value,
        holds,
        lower,
    })
}

/// Infinite telescoping: needs `lim_{N→∞} g(N)`.  Only rational-function
/// tails are trusted (their limit is computed exactly here).
fn telescoping_infinite(
    arena: &mut Arena,
    terms: &[ExprId],
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let (g, d) = telescoping_form(arena, terms, var)?;
    let limit = limit_at_infinity(arena, g, var)?;
    let mut parts = Vec::new();
    for j in 0..d {
        let je = arena.int(j);
        let lo_j = arena.add(&[lo, je]);
        let g_lo = subs::subs(arena, g, var, lo_j);
        parts.push(arena.sub(g_lo, limit));
    }
    let total = add_all(arena, &parts);
    Some(SumOutcome::Closed(eval::eval(arena, total)))
}

/// Exact `lim_{k→∞} f(k)` for the shapes we can decide without the general
/// limit engine: rational functions of `k` (finite limits only), sums of
/// such terms, and hypergeometric-type terms whose exact Stirling growth
/// analysis shows they tend to zero (`P(k)·r^k` with `|r| < 1`,
/// `1/(k+1)!`, `k!/k^k`, …).
pub(crate) fn limit_at_infinity(arena: &mut Arena, f: ExprId, var: ExprId) -> Option<ExprId> {
    if !depends_on(arena, f, var) {
        return Some(f);
    }
    if let Some(l) = rational_limit_at_infinity(arena, f, var) {
        return l.map(|r| rat_expr(arena, r));
    }
    if let Some(l) = symbolic_rational_limit(arena, f, var) {
        return Some(l);
    }
    if let ExprNode::Add(ref terms) = arena.node(f).clone() {
        let terms: Vec<ExprId> = terms.to_vec();
        let mut limits = Vec::with_capacity(terms.len());
        for t in terms {
            limits.push(limit_at_infinity(arena, t, var)?);
        }
        let s = add_all(arena, &limits);
        return Some(eval::eval(arena, s));
    }
    // Constant factors: c · g(k)
    if let ExprNode::Mul(ref factors) = arena.node(f).clone() {
        let factors: Vec<ExprId> = factors.to_vec();
        let (consts, varf): (Vec<ExprId>, Vec<ExprId>) = factors
            .iter()
            .copied()
            .partition(|&g| !depends_on(arena, g, var));
        if !consts.is_empty() && !varf.is_empty() {
            let inner = mul_all(arena, &varf);
            let l = limit_at_infinity(arena, inner, var)?;
            let mut all = consts;
            all.push(l);
            let p = arena.mul(&all);
            return Some(eval::eval(arena, p));
        }
    }
    // Growth analysis needs monomial factors: replace every polynomial
    // factor `P(k)` (rational coefficients) by its leading term `lc·k^d`,
    // which has the same asymptotic growth.
    let dominant = dominant_factor_form(arena, f, var);
    if crate::calculus::convergence::growth_exponents(arena, dominant, var)
        .is_some_and(|g| g.tends_to_zero().is_true())
    {
        return Some(arena.zero);
    }
    None
}

/// Replace polynomial factors of `f` (with rational coefficients, degree
/// ≥ 1) by their leading monomials.  Only the growth rate is preserved.
fn dominant_factor_form(arena: &mut Arena, f: ExprId, var: ExprId) -> ExprId {
    let factors = mul_factors(arena, f);
    let mut out = Vec::with_capacity(factors.len());
    let mut changed = false;
    for g in factors {
        let replaced = match arena.node(g).clone() {
            ExprNode::Add(_) => polybridge::expr_to_poly(arena, g, var).and_then(|p| {
                let d = p.degree()?;
                let lc = p.leading_coeff()?.clone();
                let ce = rat_expr(arena, lc);
                let kd = pow_rat(arena, var, &rat_i(d as i64));
                Some(arena.mul(&[ce, kd]))
            }),
            ExprNode::Pow(base, exp)
                if matches!(arena.node(base), ExprNode::Add(_)) && !depends_on(arena, exp, var) =>
            {
                polybridge::expr_to_poly(arena, base, var).and_then(|p| {
                    let d = p.degree()?;
                    let lc = p.leading_coeff()?.clone();
                    let ce = rat_expr(arena, lc);
                    let kd = pow_rat(arena, var, &rat_i(d as i64));
                    let mono = arena.mul(&[ce, kd]);
                    Some(arena.pow(mono, exp))
                })
            }
            _ => None,
        };
        match replaced {
            Some(r) => {
                changed = true;
                out.push(r);
            }
            None => out.push(g),
        }
    }
    if changed {
        let p = mul_all(arena, &out);
        eval::eval(arena, p)
    } else {
        f
    }
}

/// `lim_{k→∞} N(k)/D(k)` for polynomials with `k`-free symbolic
/// coefficients whose denominator's leading coefficient is certainly
/// nonzero: `0` for `deg N < deg D`, `lc N/lc D` for equal degrees.  The
/// telescoping `Σ_{k≥0} (1/(k + a) − 1/(k + a + 1))` was refused for want of
/// `lim 1/(k + a)` (SymPy 1.14: `1/a`).
fn symbolic_rational_limit(arena: &mut Arena, f: ExprId, var: ExprId) -> Option<ExprId> {
    let f = combine_fractions(arena, f);
    let (n, d) = polybridge::as_numer_denom(arena, f);
    let np = sym_poly_in(arena, n, var)?;
    let dp = sym_poly_in(arena, d, var)?;
    let (&(dd, dlc), &(dn, nlc)) = (dp.last()?, np.last()?);
    if dd == 0 || !const_nonzero(arena, dlc) {
        return None;
    }
    if dn < dd {
        return Some(arena.zero);
    }
    if dn == dd {
        let q = arena.div(nlc, dlc);
        return Some(eval::eval(arena, q));
    }
    None
}

/// `lim_{k→∞}` of a rational function with rational coefficients.
/// `Some(None)` means the limit is infinite.
fn rational_limit_at_infinity(arena: &mut Arena, f: ExprId, var: ExprId) -> Option<Option<Q>> {
    let (n, d) = polybridge::as_numer_denom(arena, f);
    let np = polybridge::expr_to_poly(arena, n, var)?;
    let dp = polybridge::expr_to_poly(arena, d, var)?;
    if dp.is_zero() {
        return None;
    }
    if np.is_zero() {
        return Some(Some(Q::zero()));
    }
    let dn = np.degree()?;
    let dd = dp.degree()?;
    if dn < dd {
        Some(Some(Q::zero()))
    } else if dn == dd {
        Some(Some(np.coeff(dn) / dp.coeff(dd)))
    } else {
        Some(None)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Term shape analysis (hypergeometric monomials)
// ═══════════════════════════════════════════════════════════════════════════

/// Normalised multiplicative structure of a summand `t(k)`:
///
/// ```text
/// t(k) = constant · (−1)^k[if alternating] · numeric_base^k · Π baseᵢ^(aᵢ·k)
///        · Π (k + βⱼ)^pⱼ · Π ((αₗ k + βₗ)!)^eₗ · Π C(nᵣ, k)^eᵣ
/// ```
///
/// Every factor is either `k`-free (folded into `constant`) or one of the
/// recognised shapes; otherwise [`term_shape`] returns `None`.
#[derive(Debug, Clone)]
pub(crate) struct TermShape {
    /// Product of all `k`-free factors (including `base^b` leftovers).
    pub(crate) constant: ExprId,
    /// A `(−1)^k` alternation is present.
    pub(crate) alternating: bool,
    /// Exact rational `Π rᵢ^{aᵢ}` over numeric bases with integer `aᵢ`.
    pub(crate) numeric_base: Q,
    /// Symbolic geometric bases `(base, a)` meaning `base^(a·k)`.
    pub(crate) bases: Vec<(ExprId, Q)>,
    /// Monic linear powers `(β, p)` meaning `(k + β)^p`, sorted by `β`.
    pub(crate) lin_pows: Vec<(Q, Q)>,
    /// Factorial factors `(α, β, e)` meaning `((α·k + β)!)^e`, sorted.
    pub(crate) facts: Vec<(Q, Q, i64)>,
    /// Binomial factors `(n, e)` meaning `C(n, k)^e` with `n` free of `k`.
    pub(crate) binomials: Vec<(ExprId, i64)>,
}

impl TermShape {
    fn is_pure_lin_pows(&self) -> bool {
        self.bases.is_empty()
            && self.numeric_base.is_one()
            && self.facts.is_empty()
            && self.binomials.is_empty()
    }

    /// Combined geometric base `Y = numeric_base · Π baseᵢ^{aᵢ}` (with the
    /// sign alternation folded in), or `None` when there is none.
    pub(crate) fn geometric_base(&self, arena: &mut Arena) -> Option<ExprId> {
        if self.bases.is_empty() && self.numeric_base.is_one() && !self.alternating {
            return None;
        }
        let mut factors = Vec::new();
        let mut num = self.numeric_base.clone();
        if self.alternating {
            num = -num;
        }
        if !num.is_one() {
            factors.push(rat_expr(arena, num));
        }
        for (b, a) in &self.bases {
            factors.push(pow_rat(arena, *b, a));
        }
        let y = mul_all(arena, &factors);
        Some(eval::eval(arena, y))
    }
}

/// What a reader of [`TermShape`] wants to know of a term with a fractional
/// power of a product or of a power, which comes apart
/// (`(u·v)^q = u^q·v^q`, `(b^p)^q = b^{pq}`) only where the parts are `≥ 0`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum TermRange {
    /// The terms at every index `k ≥ lo`.
    From(ExprId),
    /// The terms at all large `k`.
    Eventual,
    /// The size of the terms: `|u·v|^q = |u|^q·|v|^q` always.
    Modulus,
}

/// Is the `k`-free `e` proved `≥ 0`?
fn const_nonnegative(arena: &mut Arena, e: ExprId) -> bool {
    use crate::base::assumptions::{AssumptionCache, Props};
    match const_sign(arena, e) {
        SignSet::UNKNOWN => {
            Truth::from(AssumptionCache::new().query(arena, e, Props::NONNEGATIVE)).is_true()
        }
        sign => sign != SignSet::NEGATIVE,
    }
}

/// Is `e` proved `≥ 0` at the indices of `range` (for [`TermRange::Modulus`]:
/// may it be taken so)?
fn nonnegative_in(arena: &mut Arena, e: ExprId, var: ExprId, range: TermRange) -> bool {
    let mut open = vec![e];
    while let Some(e) = open.pop() {
        let lo = match range {
            TermRange::Modulus => return true,
            _ if !depends_on(arena, e, var) => {
                if !const_nonnegative(arena, e) {
                    return false;
                }
                continue;
            }
            TermRange::From(lo) => lo,
            TermRange::Eventual => match rational_root_bound(arena, e, var) {
                Some(bound) => arena.int(bound),
                None => return false,
            },
        };
        match arena.node(e).clone() {
            ExprNode::Mul(children) => open.extend(children),
            ExprNode::Pow(b, r) if arena.as_num(r).is_some() => open.push(b),
            // `u! = Γ(u + 1) > 0` for a real `u ≥ 0`.
            ExprNode::Factorial(u) if positive_on_range(arena, u, var, lo, true) => {}
            ExprNode::Gamma(u) if positive_on_range(arena, u, var, lo, false) => {}
            _ if positive_on_range(arena, e, var, lo, true) => {}
            _ => return false,
        }
    }
    true
}

/// Analyse the multiplicative structure of `body` with respect to `var` at
/// the indices of `range`.
pub(crate) fn term_shape(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    range: TermRange,
) -> Option<TermShape> {
    let mut shape = TermShape {
        constant: arena.one,
        alternating: false,
        numeric_base: Q::one(),
        bases: Vec::new(),
        lin_pows: Vec::new(),
        facts: Vec::new(),
        binomials: Vec::new(),
    };
    let mut consts: Vec<ExprId> = Vec::new();
    let factors = mul_factors(arena, body);
    for f in factors {
        shape_factor(arena, f, var, range, &Q::one(), &mut shape, &mut consts)?;
    }
    shape.constant = mul_all(arena, &consts);
    shape.constant = eval::eval(arena, shape.constant);
    // Merge & sort.
    shape.lin_pows = merge_pairs(shape.lin_pows);
    shape.facts.sort_by_key(|a| (a.0.clone(), a.1.clone()));
    let mut merged_facts: Vec<(Q, Q, i64)> = Vec::new();
    for (a, b, e) in shape.facts {
        if let Some(last) = merged_facts.last_mut()
            && last.0 == a
            && last.1 == b
        {
            last.2 += e;
        } else {
            merged_facts.push((a, b, e));
        }
    }
    merged_facts.retain(|f| f.2 != 0);
    shape.facts = merged_facts;
    let mut merged_bases: Vec<(ExprId, Q)> = Vec::new();
    for (b, a) in shape.bases {
        if let Some(slot) = merged_bases.iter_mut().find(|(bb, _)| *bb == b) {
            slot.1 += a;
        } else {
            merged_bases.push((b, a));
        }
    }
    merged_bases.retain(|(_, a)| !a.is_zero());
    merged_bases.sort_by(|(a, _), (b, _)| arena.canonical_cmp(*a, *b));
    shape.bases = merged_bases;
    let mut merged_bin: Vec<(ExprId, i64)> = Vec::new();
    for (n, e) in shape.binomials {
        if let Some(slot) = merged_bin.iter_mut().find(|(nn, _)| *nn == n) {
            slot.1 += e;
        } else {
            merged_bin.push((n, e));
        }
    }
    merged_bin.retain(|(_, e)| *e != 0);
    shape.binomials = merged_bin;
    Some(shape)
}

fn merge_pairs(mut v: Vec<(Q, Q)>) -> Vec<(Q, Q)> {
    v.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out: Vec<(Q, Q)> = Vec::new();
    for (b, p) in v {
        if let Some(last) = out.last_mut()
            && last.0 == b
        {
            last.1 += p;
        } else {
            out.push((b, p));
        }
    }
    out.retain(|(_, p)| !p.is_zero());
    out
}

/// Classify one multiplicative factor raised to the rational power `outer`:
/// `None` also where that power does not come apart at the indices of
/// `range`.  Up to 0.62 it always did: `Σ_{k≥0} ((−1/2)^{2k})^{1/2}` was
/// `Σ (−1/2)^k = 2/3` (it is `Σ (1/2)^k = 2`).
fn shape_factor(
    arena: &mut Arena,
    f: ExprId,
    var: ExprId,
    range: TermRange,
    outer: &Q,
    shape: &mut TermShape,
    consts: &mut Vec<ExprId>,
) -> Option<()> {
    if !depends_on(arena, f, var) {
        let c = pow_rat(arena, f, outer);
        consts.push(c);
        return Some(());
    }
    if f == var {
        shape.lin_pows.push((Q::zero(), outer.clone()));
        return Some(());
    }
    match arena.node(f).clone() {
        ExprNode::Pow(base, exp) => {
            if !depends_on(arena, exp, var) {
                let p = as_rat(arena, exp)?;
                let total = outer * &p;
                if !(outer.is_integer()
                    || (p > -Q::one() && p <= Q::one())
                    || nonnegative_in(arena, base, var, range))
                {
                    return None;
                }
                shape_factor(arena, base, var, range, &total, shape, consts)
            } else {
                if depends_on(arena, base, var) {
                    return None;
                }
                let (a, b) = linear_in_sym(arena, exp, var)?;
                shape_geometric_power(arena, base, &a, b, outer, shape, consts)
            }
        }
        ExprNode::Exp(arg) => {
            let (a, b) = linear_in_sym(arena, arg, var)?;
            let e = arena.e_const;
            shape_geometric_power(arena, e, &a, b, outer, shape, consts)
        }
        ExprNode::Factorial(arg) => {
            let e = outer.to_integer();
            if !outer.is_integer() {
                return None;
            }
            let (alpha, beta) = linear_in(arena, arg, var)?;
            shape.facts.push((alpha, beta, e.to_i64()?));
            Some(())
        }
        ExprNode::Gamma(arg) => {
            if !outer.is_integer() {
                return None;
            }
            let (alpha, beta) = linear_in(arena, arg, var)?;
            shape
                .facts
                .push((alpha, beta - Q::one(), outer.to_integer().to_i64()?));
            Some(())
        }
        ExprNode::Binomial(n, kk) => {
            if !outer.is_integer() {
                return None;
            }
            let e = outer.to_integer().to_i64()?;
            if kk == var && !depends_on(arena, n, var) {
                shape.binomials.push((n, e));
                return Some(());
            }
            // C(2k, k) = (2k)!/(k!)²
            if kk == var
                && let Some((a, b)) = linear_in(arena, n, var)
            {
                shape.facts.push((a, b, e));
                shape.facts.push((Q::one(), Q::zero(), -e));
                let nm = arena.sub(n, var);
                let (a2, b2) = linear_in(arena, nm, var)?;
                shape.facts.push((a2, b2, -e));
                return Some(());
            }
            None
        }
        ExprNode::Mul(ref inner) => {
            let inner: Vec<ExprId> = inner.to_vec();
            if !outer.is_integer() {
                let mut open = inner
                    .iter()
                    .filter(|&&g| !nonnegative_in(arena, g, var, range));
                if open.next().is_some() && open.next().is_some() {
                    return None;
                }
            }
            for g in inner {
                shape_factor(arena, g, var, range, outer, shape, consts)?;
            }
            Some(())
        }
        ExprNode::Add(_) => {
            // Polynomial in k with rational coefficients → linear factors.
            let p = polybridge::expr_to_poly(arena, f, var)?;
            shape_polynomial(arena, &p, var, range, outer, shape, consts)
        }
        ExprNode::Neg(inner) => {
            if !outer.is_integer() && !nonnegative_in(arena, inner, var, range) {
                return None;
            }
            let m1 = arena.neg_one;
            let c = pow_rat(arena, m1, outer);
            consts.push(c);
            shape_factor(arena, inner, var, range, outer, shape, consts)
        }
        _ => None,
    }
}

/// `(base^(a·k + b))^q` with `base` and `b` free of the integer `k`.  For an
/// integer `q` that is `base^(q(a·k + b))`; for any other rational `q` it
/// is `c^(q·a·k)·(base^b)^q` when `base^(a·k) = c^(a·k)` with `c ≥ 0`: `c =
/// base` proved `≥ 0`, or `c = |base|` for a real `base` and an even `a`.
fn shape_geometric_power(
    arena: &mut Arena,
    base: ExprId,
    a: &Q,
    b: ExprId,
    q: &Q,
    shape: &mut TermShape,
    consts: &mut Vec<ExprId>,
) -> Option<()> {
    use crate::base::assumptions::{AssumptionCache, Props};
    let real = |arena: &mut Arena, e: ExprId| {
        const_sign(arena, e) != SignSet::UNKNOWN
            || Truth::from(AssumptionCache::new().query(arena, e, Props::REAL)).is_true()
    };
    let qa = a * q;
    let nonnegative = base == arena.e_const || const_nonnegative(arena, base);
    if q.is_integer() || (nonnegative && real(arena, b)) {
        let qb = scale_const(arena, b, q);
        return shape_geometric(arena, base, &qa, qb, shape, consts);
    }
    let c = if nonnegative {
        base
    } else if (a / rat_i(2)).is_integer() && real(arena, base) {
        let c = arena.abs(base);
        eval::eval(arena, c)
    } else {
        return None;
    };
    if !arena.is_zero_structural(b) {
        let at_zero = pow_const(arena, base, b);
        let at_zero = pow_rat(arena, at_zero, q);
        consts.push(at_zero);
    }
    let zero = arena.zero;
    shape_geometric(arena, c, &qa, zero, shape, consts)
}

/// `base^(a·k + b)` with `base` and `b` free of `k` (`b` may be symbolic).
fn shape_geometric(
    arena: &mut Arena,
    base: ExprId,
    a: &Q,
    b: ExprId,
    shape: &mut TermShape,
    consts: &mut Vec<ExprId>,
) -> Option<()> {
    if a.is_zero() {
        let c = pow_const(arena, base, b);
        consts.push(c);
        return Some(());
    }
    if let Some(r) = as_rat(arena, base) {
        if r.is_zero() {
            return None;
        }
        if a.is_integer() {
            let ai = a.to_integer().to_i64()?;
            if r == -Q::one() {
                if ai.rem_euclid(2) == 1 {
                    shape.alternating = !shape.alternating;
                }
            } else {
                shape.numeric_base *= rat_pow_i(&r, ai);
            }
            if !arena.is_zero_structural(b) {
                let c = pow_const(arena, base, b);
                consts.push(c);
            }
            return Some(());
        }
        // Non-integer multiple of k (e.g. 2^(k/2)) — keep as symbolic base.
        shape.bases.push((base, a.clone()));
        if !arena.is_zero_structural(b) {
            let c = pow_const(arena, base, b);
            consts.push(c);
        }
        return Some(());
    }
    shape.bases.push((base, a.clone()));
    if !arena.is_zero_structural(b) {
        let c = pow_const(arena, base, b);
        consts.push(c);
    }
    Some(())
}

/// `P(k)^outer` for a rational-coefficient polynomial: factor over ℤ and
/// require every irreducible factor to be linear.
fn shape_polynomial(
    arena: &mut Arena,
    p: &Poly,
    var: ExprId,
    range: TermRange,
    outer: &Q,
    shape: &mut TermShape,
    consts: &mut Vec<ExprId>,
) -> Option<()> {
    let (content, factors) = p.factor_over_z();
    if content.is_zero() {
        return None;
    }
    if !outer.is_integer() {
        // The fractional power comes apart when one factor at most may be
        // negative, and that one is not a power itself.
        let mut open = usize::from(content.is_negative());
        for (fac, mult) in &factors {
            let g = poly_expr(arena, fac, var);
            if !nonnegative_in(arena, g, var, range) {
                open += *mult as usize;
            }
        }
        if open > 1 {
            return None;
        }
    }
    if !content.is_one() {
        let c = rat_expr(arena, content);
        let c = pow_rat(arena, c, outer);
        consts.push(c);
    }
    for (fac, mult) in factors {
        if fac.degree() != Some(1) {
            return None;
        }
        let alpha = fac.coeff(1);
        let beta = fac.coeff(0);
        let e = outer * rat_i(mult as i64);
        if !alpha.is_one() {
            if alpha.is_negative() && !e.is_integer() {
                return None;
            }
            let ae = rat_expr(arena, alpha.clone());
            let c = pow_rat(arena, ae, &e);
            consts.push(c);
        }
        shape.lin_pows.push((beta / alpha, e));
    }
    Some(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Binomial sums
// ═══════════════════════════════════════════════════════════════════════════

/// Stirling numbers of the second kind `S(m, j)` for `0 ≤ j ≤ m`.
fn stirling_second_row(m: usize) -> Vec<Q> {
    // S(0,0) = 1; S(m, j) = j·S(m−1, j) + S(m−1, j−1).
    let mut row = vec![Q::one()];
    for _ in 0..m {
        let mut next = vec![Q::zero(); row.len() + 1];
        for (j, s) in row.iter().enumerate() {
            next[j] += rat_i(j as i64) * s;
            next[j + 1] += s;
        }
        row = next;
    }
    row
}

/// Split `k`-free factors into those of the form `b^n` (exponent
/// structurally equal to `n`) and the rest, returning `(Π b, Π rest)`.
///
/// In the binomial identities `n` is the sum's upper bound, hence an
/// integer, so `q^n` may be folded into the closed form's base without a
/// branch-cut concern: `(1 + x)^n·q^n = ((1 + x)·q)^n`.  This is what turns
/// `Σ C(n,k) p^k q^{n−k}` into `(p + q)^n` rather than `(1 + p/q)^n·q^n`.
fn split_pow_n(arena: &mut Arena, factors: &[ExprId], n: ExprId) -> (ExprId, ExprId) {
    let mut bases = Vec::new();
    let mut rest = Vec::new();
    for &f in factors {
        match arena.node(f) {
            ExprNode::Pow(b, e) if *e == n => bases.push(*b),
            _ => rest.push(f),
        }
    }
    let q = mul_all(arena, &bases);
    let r = mul_all(arena, &rest);
    (q, r)
}

/// `e·q` over a common denominator (identity when `q` is 1).
fn scale_and_tidy(arena: &mut Arena, e: ExprId, q: ExprId) -> ExprId {
    let m = if q == arena.one {
        e
    } else {
        arena.mul(&[e, q])
    };
    let t = arena.together_expr(m);
    eval::eval(arena, t)
}

/// `Σ_{k=0}^{n} P(k)·C(n,k)·x^k` for a polynomial `P` (symbolic `k`-free
/// coefficients allowed) via the falling-factorial basis:
/// `k^(j)·C(n,k) = n^(j)·C(n−j, k−j)`, so the sum is
/// `Σ_j s_j·n^(j)·x^j·(1+x)^{n−j}` where `P(k) = Σ_j s_j·k^(j)`, for
/// `n ≥ 0` (at a negative `n` the sum from 0 is 0: empty, or a reversed
/// range of terms with `C(n, k < 0) = 0`); the case `x = −1` for every
/// `n`.
fn binomial_poly_sum(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    if as_i64(arena, lo) != Some(0) {
        return None;
    }
    let mut consts = Vec::new();
    let mut poly_factors = Vec::new();
    let mut binomial_n: Option<ExprId> = None;
    let mut x_parts = Vec::new();
    for f in mul_factors(arena, body) {
        let f = flatten_exponential(arena, f, var);
        if !depends_on(arena, f, var) {
            consts.push(f);
            continue;
        }
        match arena.node(f).clone() {
            ExprNode::Binomial(n, kk) if kk == var && !depends_on(arena, n, var) => {
                if binomial_n.is_some() {
                    return None;
                }
                binomial_n = Some(n);
            }
            ExprNode::Pow(base, exp)
                if !depends_on(arena, base, var) && depends_on(arena, exp, var) =>
            {
                let (a, b) = linear_in_sym(arena, exp, var)?;
                x_parts.push(pow_rat(arena, base, &a));
                if !arena.is_zero_structural(b) {
                    consts.push(pow_const(arena, base, b));
                }
            }
            _ => {
                sym_poly_in(arena, f, var)?;
                poly_factors.push(f);
            }
        }
    }
    let n = binomial_n?;
    if poly_factors.is_empty() {
        return None; // the shape table handles the pure cases
    }
    let diff = arena.sub(hi, n);
    let diff = eval::eval(arena, diff);
    if !arena.is_zero_structural(diff) {
        return None;
    }
    let p_expr = mul_all(arena, &poly_factors);
    let monomials = sym_poly_in(arena, p_expr, var)?;
    let deg = monomials.iter().map(|(d, _)| *d).max()?;
    // x (the geometric base) and 1 + x.
    let x = if x_parts.is_empty() {
        arena.one
    } else {
        let xx = mul_all(arena, &x_parts);
        eval::eval(arena, xx)
    };
    let x_is_minus_one = as_rat(arena, x) == Some(-Q::one());
    // Constant factors q^n are absorbed into x^j·(1+x)^{n−j} as (xq)^j·((1+x)q)^{n−j}.
    let (q, rest) = split_pow_n(arena, &consts, n);
    if x_is_minus_one && q != arena.one {
        return None;
    }
    let mut consts = vec![rest];
    let one = arena.one;
    let one_plus_x = arena.add(&[one, x]);
    let one_plus_x = scale_and_tidy(arena, one_plus_x, q);
    let x = scale_and_tidy(arena, x, q);
    // Falling-factorial coefficients s_j = Σ_m c_m S(m, j).
    let mut s: Vec<Vec<ExprId>> = vec![Vec::new(); deg + 1];
    for (m, c) in &monomials {
        let row = stirling_second_row(*m);
        for (j, st) in row.iter().enumerate() {
            if st.is_zero() {
                continue;
            }
            let se = rat_expr(arena, st.clone());
            s[j].push(arena.mul(&[se, *c]));
        }
    }
    if x_is_minus_one {
        return Some(FiniteClosed::everywhere(binomial_alternating_cases(
            arena, &s, n, consts[0],
        )));
    }
    let mut terms = Vec::new();
    let mut falling = arena.one; // n^(j)
    for (j, parts) in s.iter().enumerate() {
        if j > 0 {
            let shift = arena.int(-(j as i64 - 1));
            let factor = arena.add(&[n, shift]);
            falling = arena.mul(&[falling, factor]);
        }
        if parts.is_empty() {
            continue;
        }
        let sj = add_all(arena, parts);
        let xj = pow_rat(arena, x, &rat_i(j as i64));
        let nj = arena.int(-(j as i64));
        let n_minus_j = arena.add(&[n, nj]);
        let tail = arena.pow(one_plus_x, n_minus_j);
        terms.push(arena.mul(&[sj, falling, xj, tail]));
    }
    let total = add_all(arena, &terms);
    consts.push(total);
    let result = mul_all(arena, &consts);
    let zero = arena.zero;
    let value = eval::eval(arena, result);
    Some(FiniteClosed::upper(value, Holds::at_least(zero)))
}

/// `Σ_{k=0}^{n} P(k)·C(n,k)·(−1)^k` for `P(k) = Σ_j s_j·k^(j)` (falling
/// factorials): `k^(j)·C(n,k) = n^(j)·C(n−j, k−j)` and `Σ_k C(m,k)(−1)^k =
/// [m = 0]` make it `(−1)^j·j!·s_j` at `n = j ≤ deg P` and `0` for every
/// larger `n` — a `Piecewise` on `n`, without the cases the declared
/// assumptions of `n` exclude.  `Σ_{k=0}^{n} (−1)^k (k + 2) C(n, k)` was
/// refused; SymPy 1.14 gives `0`, wrong at `n = 0` (`2`) and `n = 1` (`−1`).
/// It holds at a negative `n` too, where the sum from 0 is 0.
fn binomial_alternating_cases(
    arena: &mut Arena,
    s: &[Vec<ExprId>],
    n: ExprId,
    c: ExprId,
) -> ExprId {
    let mut branches: Vec<(ExprId, ExprId)> = Vec::new();
    let mut j_fact = Q::one();
    for (j, parts) in s.iter().enumerate() {
        if j > 0 {
            j_fact *= rat_i(j as i64);
        }
        if parts.is_empty() {
            continue;
        }
        let je = arena.int(j as i64);
        if equality_unreachable(arena, n, je) {
            continue;
        }
        let sj = add_all(arena, parts);
        let sign = if j % 2 == 0 {
            j_fact.clone()
        } else {
            -j_fact.clone()
        };
        let se = rat_expr(arena, sign);
        let v = arena.mul(&[c, se, sj]);
        let v = eval::eval(arena, v);
        if arena.is_zero_structural(v) {
            continue;
        }
        let cond = arena.eq_(n, je);
        branches.push((v, cond));
    }
    let zero = arena.zero;
    if branches.is_empty() {
        return zero;
    }
    let otherwise = arena.bool_true;
    branches.push((zero, otherwise));
    arena.piecewise(&branches)
}

/// Most terms [`binomial_sum`] adds or removes to move an integer lower
/// limit to `0`.
const MAX_BINOMIAL_LOWER_SHIFT: i64 = 32;

/// `Σ_{k=lo}^{n}` of a term with a factor `C(n, k)`: the identities are for
/// `lo = 0`; an integer `lo ≠ 0` is moved there with its first terms,
/// `Σ_{k=lo}^{n} = Σ_{k=0}^{n} − Σ_{k=0}^{lo−1}` (`lo > 0`) or
/// `+ Σ_{k=lo}^{−1}` (`lo < 0`, terms with `C(n, k<0) = 0`).  Both hold for
/// every integer `n` (Karr's convention), so the result holds where the
/// identity from 0 does: for `n ≥ 0` ([`binomial_sum_from_zero`]).
/// `Σ_{k=1}^{n} C(n,k)` was refused; SymPy gives `2ⁿ − 1`.
fn binomial_sum(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    let start = as_i64(arena, lo)?;
    if start == 0 {
        return binomial_sum_from_zero(arena, body, var, lo, hi);
    }
    if start.abs() > MAX_BINOMIAL_LOWER_SHIFT {
        return None;
    }
    // Only terms whose binomial is C(hi, k): the correction terms vanish
    // beyond the top.
    let top_binomial = mul_factors(arena, body).into_iter().find_map(|f| {
        let (b, _) = arena.as_base_exp(f);
        matches!(arena.node(b), ExprNode::Binomial(t, kk) if *kk == var && *t == hi).then_some(b)
    })?;
    let zero = arena.zero;
    let full = binomial_sum_from_zero(arena, body, var, zero, hi)?;
    let (from, to, sign) = if start > 0 {
        (0, start - 1, -1)
    } else {
        (start, -1, 1)
    };
    let mut parts = vec![full.value];
    for j in from..=to {
        // C(n, j) as the polynomial n(n−1)⋯(n−j+1)/j! (0 for j < 0):
        // `eval` keeps C(n, 0), C(n, −1) of a symbolic n as they are.
        let value = if j < 0 {
            arena.zero
        } else {
            let mut fs = vec![rat_expr(
                arena,
                Q::one() / Q::from_integer(factorial(j as u64)),
            )];
            for i in 0..j {
                fs.push(add_rat(arena, hi, &rat_i(-i)));
            }
            arena.mul(&fs)
        };
        let t = subs::subs(arena, body, top_binomial, value);
        let kk = arena.int(j);
        let t = subs::subs(arena, t, var, kk);
        let t = eval::eval(arena, t);
        if !is_finite_value(arena, t) {
            return None;
        }
        let s = arena.int(sign);
        parts.push(arena.mul(&[s, t]));
    }
    let total = add_all(arena, &parts);
    let value = eval::eval(arena, total);
    Some(FiniteClosed::upper(value, full.holds))
}

/// Is `e` free of `zoo`, `nan` and infinities (a usable term value)?
fn is_finite_value(arena: &Arena, e: ExprId) -> bool {
    let mut stack = vec![e];
    let mut seen = rustc_hash::FxHashSet::default();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        let node = arena.node(n);
        if matches!(
            node,
            ExprNode::ComplexInfinity | ExprNode::Infinity | ExprNode::NegInfinity | ExprNode::NaN
        ) {
            return false;
        }
        node.for_each_child(|c| stack.push(c));
    }
    true
}

/// `Σ_{k=0}^{n}` of `C(n, k)` times a geometric term and a power of `k` or
/// `1/(k + 1)` (or of `C(n, k)²`): the classical identities, which hold for
/// `n ≥ 0`.  At a negative `n` the sum is 0 (empty at `n = −1`, otherwise a
/// reversed range of terms with `C(n, k < 0) = 0`): `C(2n, n)` and the
/// alternating cases (`[n = 0]`, `−[n = 1]`) are 0 there too and hold for
/// every `n`; `2ⁿ` is `1/2` at `n = −1`.
fn binomial_sum_from_zero(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    if let Some(r) = binomial_poly_sum(arena, body, var, lo, hi) {
        return Some(r);
    }
    let shape = term_shape(arena, body, var, TermRange::From(lo))?;
    if shape.binomials.len() != 1 || !shape.facts.is_empty() {
        return None;
    }
    let (n, e) = shape.binomials[0];
    // Require lo = 0 and hi = n.
    if as_i64(arena, lo) != Some(0) {
        return None;
    }
    let diff = arena.sub(hi, n);
    let diff = eval::eval(arena, diff);
    if !arena.is_zero_structural(diff) {
        return None;
    }
    let one = arena.one;
    let two = arena.int(2);
    let n_m1 = arena.sub(n, one);
    let n_p1 = arena.add(&[n, one]);
    let x = shape.geometric_base(arena); // includes sign alternation
    // Constant factors q^n (e.g. the q^{n} of Σ C(n,k) p^k q^{n−k}) are folded
    // into the closed form's base where the geometric identities allow it.
    let const_factors = mul_factors(arena, shape.constant);
    let (q, constant) = split_pow_n(arena, &const_factors, n);
    let has_q = q != one;
    let mut folded_q = false;
    // (The identity holds at a negative `n` too.)
    let mut everywhere = false;
    let result = match (e, shape.lin_pows.as_slice(), x) {
        // Σ C(n,k) = 2^n
        (1, [], None) => arena.pow(two, n),
        // Σ k C(n,k) = n 2^(n−1)
        (1, [(b, p)], None) if b.is_zero() && p.is_one() => {
            let t = arena.pow(two, n_m1);
            arena.mul(&[n, t])
        }
        // Σ k² C(n,k) = n(n+1) 2^(n−2)
        (1, [(b, p)], None) if b.is_zero() && *p == rat_i(2) => {
            let n_m2 = arena.int(-2);
            let n_m2 = arena.add(&[n, n_m2]);
            let t = arena.pow(two, n_m2);
            arena.mul(&[n, n_p1, t])
        }
        // Σ C(n,k)/(k+1) = (2^(n+1) − 1)/(n+1)
        (1, [(b, p)], None) if b.is_one() && *p == -Q::one() => {
            let t = arena.pow(two, n_p1);
            let num = arena.sub(t, one);
            arena.div(num, n_p1)
        }
        // Σ C(n,k) x^k/(k+1) = ((1+x)^(n+1) − 1)/((n+1)·x)   (x = −1: 1/(n+1))
        (1, [(b, p)], Some(x)) if b.is_one() && *p == -Q::one() => {
            if as_rat(arena, x) == Some(-Q::one()) {
                arena.div(one, n_p1)
            } else {
                let s = arena.add(&[one, x]);
                let t = arena.pow(s, n_p1);
                let num = arena.sub(t, one);
                let den = arena.mul(&[n_p1, x]);
                arena.div(num, den)
            }
        }
        // Σ C(n,k)² = C(2n, n)
        (2, [], None) => {
            everywhere = true;
            let two_n = arena.mul(&[two, n]);
            arena.binomial(two_n, n)
        }
        // Σ C(n,k) x^k = (1+x)^n      (x = −1 gives 0 for n ≥ 1, 1 for n = 0)
        (1, [], Some(x)) => {
            if as_rat(arena, x) == Some(-Q::one()) {
                everywhere = true;
                let zero = arena.zero;
                if equality_unreachable(arena, n, zero) {
                    zero
                } else {
                    let cond = arena.eq_(n, zero);
                    let ncond = arena.ne_(n, zero);
                    arena.piecewise(&[(one, cond), (zero, ncond)])
                }
            } else {
                // (1+x)^n·q^n = ((1+x)q)^n
                folded_q = true;
                let s = arena.add(&[one, x]);
                let base = scale_and_tidy(arena, s, q);
                arena.pow(base, n)
            }
        }
        // Σ k C(n,k) x^k = n x (1+x)^(n−1)   (·q^n = n·(xq)·((1+x)q)^(n−1))
        (1, [(b, p)], Some(x)) if b.is_zero() && p.is_one() => {
            folded_q = true;
            let s = arena.add(&[one, x]);
            let base = scale_and_tidy(arena, s, q);
            let xq = scale_and_tidy(arena, x, q);
            if as_rat(arena, base).is_some_and(|r| r.is_zero()) {
                // x = −1: n·x·0^(n−1) is 0·zoo = nan at n = 0, where the
                // sum is 0 (Σ_{k=0}^{n} k·C(n,k)·(−1)^k = −[n = 1]).
                everywhere = true;
                let zero = arena.zero;
                if equality_unreachable(arena, n, one) {
                    zero
                } else {
                    let cond = arena.eq_(n, one);
                    let ncond = arena.ne_(n, one);
                    arena.piecewise(&[(xq, cond), (zero, ncond)])
                }
            } else {
                let t = arena.pow(base, n_m1);
                arena.mul(&[n, xq, t])
            }
        }
        _ => return None,
    };
    let mut factors = vec![constant, result];
    if has_q && !folded_q {
        factors.push(arena.pow(q, n));
    }
    let total = arena.mul(&factors);
    let value = eval::eval(arena, total);
    Some(if everywhere {
        FiniteClosed::everywhere(value)
    } else {
        let zero = arena.zero;
        FiniteClosed::upper(value, Holds::at_least(zero))
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// Geometric / arithmetico-geometric sums
// ═══════════════════════════════════════════════════════════════════════════

/// `(P as monomial list, Y, const_factor)` — see [`geometric_split`].
type GeometricSplit = (Vec<(usize, ExprId)>, ExprId, ExprId);

/// `body = rest·ratio^k·constant`: see [`geometric_factors`].
struct GeometricFactors {
    /// Product of the `k`-dependent factors that are not exponential in `k`.
    rest: ExprId,
    /// `Y`, the product of every exponential factor's ratio.
    ratio: ExprId,
    /// The `k`-free factors (and the exponentials' offsets), unmultiplied.
    constant_parts: Vec<ExprId>,
}

/// Split `body = P(k)·Y^k·const` where `Y` collects every exponential factor.
/// Returns `(P as monomial list, Y, const_factor)`; `P` may have symbolic
/// coefficients.
fn geometric_split(arena: &mut Arena, body: ExprId, var: ExprId) -> Option<GeometricSplit> {
    let g = geometric_factors(arena, body, var)?;
    let poly = sym_poly_in(arena, g.rest, var)?;
    if poly.is_empty() {
        return None;
    }
    let c = mul_all(arena, &g.constant_parts);
    Some((poly, g.ratio, c))
}

/// `(b^u)^m` (`exp(u)^m`) for an integer `m`, a `var`-free `b` and a `u`
/// in `var`, as `b^(m·u)` (`exp(m·u)`), the same value for an integer `m`;
/// any other factor unchanged.  `1/2ᵏ` is `(2ᵏ)^(−1)`, which the geometric,
/// binomial and negative-binomial rules read as a polynomial factor: up to
/// 0.54 `Σ_{k≥0} C(k + c, c)/2ᵏ` stayed a `Sum` while `Σ C(k + c, c)·(1/2)ᵏ`
/// closed.
fn flatten_exponential(arena: &mut Arena, f: ExprId, var: ExprId) -> ExprId {
    let ExprNode::Pow(inner, m) = *arena.node(f) else {
        return f;
    };
    if as_i64(arena, m).is_none() {
        return f;
    }
    match *arena.node(inner) {
        ExprNode::Pow(b, u) if !depends_on(arena, b, var) && depends_on(arena, u, var) => {
            let mu = arena.mul(&[m, u]);
            let mu = eval::eval(arena, mu);
            arena.pow(b, mu)
        }
        ExprNode::Exp(u) if depends_on(arena, u, var) => {
            let mu = arena.mul(&[m, u]);
            let mu = eval::eval(arena, mu);
            arena.exp(mu)
        }
        _ => f,
    }
}

/// Split `body = rest·Y^k·const` where `Y` collects every exponential
/// factor `b^(a·k + c)` / `exp(a·k + c)` (also to an integer power,
/// [`flatten_exponential`]); `None` without one.
fn geometric_factors(arena: &mut Arena, body: ExprId, var: ExprId) -> Option<GeometricFactors> {
    let factors = mul_factors(arena, body);
    let mut y_parts = Vec::new();
    let mut c_parts = Vec::new();
    let mut p_parts = Vec::new();
    for f in factors {
        let f = flatten_exponential(arena, f, var);
        if !depends_on(arena, f, var) {
            c_parts.push(f);
            continue;
        }
        match arena.node(f).clone() {
            ExprNode::Pow(base, exp)
                if depends_on(arena, exp, var) && !depends_on(arena, base, var) =>
            {
                // b^(a·k + c) = (b^a)^k·b^c for integer k, also for a
                // symbolic slope a (principal powers: (e^{a·Log b})^k).
                let (a, b) = linear_in_any(arena, exp, var)?;
                y_parts.push(pow_const(arena, base, a));
                if !arena.is_zero_structural(b) {
                    c_parts.push(pow_const(arena, base, b));
                }
            }
            ExprNode::Exp(arg) => {
                // exp(x·k) is the geometric term (e^x)^k (it was refused).
                let (a, b) = linear_in_any(arena, arg, var)?;
                let e = arena.e_const;
                let ya = pow_const(arena, e, a);
                y_parts.push(eval::eval(arena, ya));
                if !arena.is_zero_structural(b) {
                    c_parts.push(pow_const(arena, e, b));
                }
            }
            _ => p_parts.push(f),
        }
    }
    if y_parts.is_empty() {
        return None;
    }
    let y = mul_all(arena, &y_parts);
    let ratio = eval::eval(arena, y);
    // `0^(k − 1)` is no `0^k·0^(−1)` ([`few_terms_sum`]).
    if arena.is_zero_structural(ratio) {
        return None;
    }
    let rest = mul_all(arena, &p_parts);
    Some(GeometricFactors {
        rest,
        ratio,
        constant_parts: c_parts,
    })
}

/// Apply `Σ_j p_j (r·d/dr)^j` to `s0(r)` and substitute `r = y`.
fn apply_euler_operator(
    arena: &mut Arena,
    poly: &[(usize, ExprId)],
    s0: ExprId,
    r: ExprId,
    y: ExprId,
) -> ExprId {
    let max_p = poly.iter().map(|(p, _)| *p).max().unwrap_or(0);
    let mut derivs = Vec::with_capacity(max_p + 1);
    derivs.push(s0);
    for _ in 0..max_p {
        let prev = *derivs.last().unwrap_or(&s0);
        let d = crate::transforms::diff::diff(arena, prev, r);
        let rd = arena.mul(&[r, d]);
        let rd = eval::eval(arena, rd);
        derivs.push(rd);
    }
    let mut terms = Vec::new();
    for &(p, c) in poly {
        terms.push(arena.mul(&[c, derivs[p]]));
    }
    let total = add_all(arena, &terms);
    let at_y = subs::subs(arena, total, r, y);
    let at_y = eval::eval(arena, at_y);
    let together = arena.together_expr(at_y);
    eval::eval(arena, together)
}

/// Highest degree of `P` for which `Σ P(k)·y^k` is built with the Euler
/// operator `P(y·d/dy)`; above it [`geometric_antidifference`] is used.
const MAX_EULER_OPERATOR_DEGREE: usize = 3;

/// `G(k) = y^k·Q(k)` with `G(k + 1) − G(k) = P(k)·y^k` for `y ≠ 1`: the
/// polynomial `Q` solves `y·Q(k + 1) − Q(k) = P(k)`, coefficient by
/// coefficient from the top (`(y − 1)·q_j + y·Σ_{i>j} C(i, j)·q_i = p_j`).
/// For `P = k^m`, `q_j = N_j(y)/(y − 1)^{m+1−j}` with `N_j ∈ ℚ[y]`, computed
/// exactly in `ℚ[y]` (`M_j = N_j·(y − 1)^j`, `M_m = (y − 1)^m`,
/// `M_j = −y·Σ_{i>j} C(i, j)·M_i/(y − 1)`, an exact division).
///
/// O(m²) operations: the Euler operator `P(y·d/dy)` with a `together` after
/// each derivative took over a minute for `Σ_{k=0}^{n} k²⁰·x^k` (before
/// 0.44; `k¹⁰·x^k` came out at 231,000 characters).
fn geometric_antidifference(
    arena: &mut Arena,
    poly: &[(usize, ExprId)],
    y: ExprId,
    var: ExprId,
) -> ExprId {
    let d = Poly::from_coeffs(vec![-Q::one(), Q::one()]); // y − 1
    let r = Poly::from_coeffs(vec![Q::zero(), Q::one()]); // y
    let one = arena.one;
    let ym1 = arena.sub(y, one);
    let ym1 = eval::eval(arena, ym1);
    let mut terms = Vec::new();
    for &(m, c) in poly {
        // M_m = (y − 1)^m, then downwards.
        let mut ms: Vec<Poly> = vec![Poly::zero(); m + 1];
        let mut dm = Poly::from_int(1);
        for _ in 0..m {
            dm = &dm * &d;
        }
        ms[m] = dm;
        for j in (0..m).rev() {
            let mut acc = Poly::zero();
            for (i, mi) in ms.iter().enumerate().skip(j + 1) {
                let bin = Q::from_integer(binomial(i as u64, j as u64));
                acc = &acc + &mi.scale(&bin);
            }
            let acc = &acc * &r;
            ms[j] = acc.div(&d).scale(&(-Q::one()));
        }
        let mut dj = Poly::from_int(1);
        let mut inner = Vec::with_capacity(m + 1);
        for (j, mj) in ms.iter().enumerate() {
            if j > 0 {
                dj = &dj * &d;
            }
            let nj = mj.div(&dj);
            if nj.is_zero() {
                continue;
            }
            let ne = poly_at(arena, &nj, y);
            let den = pow_rat(arena, ym1, &rat_i(-((m + 1 - j) as i64)));
            let kj = pow_rat(arena, var, &rat_i(j as i64));
            inner.push(arena.mul(&[ne, den, kj]));
        }
        let q = add_all(arena, &inner);
        terms.push(arena.mul(&[c, q]));
    }
    let q = add_all(arena, &terms);
    let yk = arena.pow(y, var);
    arena.mul(&[yk, q])
}

/// `Σ_{k=lo}^{hi} P(k)·Yᵏ`: the antidifference `Q(k)·Yᵏ` (`Y ≠ 1`; a
/// `Piecewise` on `Y = 1` for a symbolic ratio), which holds at every
/// integer limit.
fn geometric_poly_finite(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    let (poly, y, c) = geometric_split(arena, body, var)?;
    if as_rat(arena, y) == Some(Q::one()) {
        return None; // degenerate; polynomial path applies
    }
    // Numeric ratio with rational coefficients → Gosper gives the tidiest form.
    if as_rat(arena, y).is_some()
        && let Some(g) = gosper_closed(arena, body, var, lo, hi)
    {
        return Some(g);
    }
    geometric_poly_formula(arena, &poly, y, c, var, lo, hi).map(FiniteClosed::everywhere)
}

/// The closed form of [`geometric_poly_finite`] by the Euler operator or
/// the antidifference.
fn geometric_poly_formula(
    arena: &mut Arena,
    poly: &[(usize, ExprId)],
    y: ExprId,
    c: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let one = arena.one;
    let hi1 = arena.add(&[hi, one]);
    let degree = poly.iter().map(|(p, _)| *p).max().unwrap_or(0);
    let formula = if degree > MAX_EULER_OPERATOR_DEGREE {
        let g = geometric_antidifference(arena, poly, y, var);
        let g_hi = subs::subs(arena, g, var, hi1);
        let g_lo = subs::subs(arena, g, var, lo);
        let diff = arena.sub(g_hi, g_lo);
        eval::eval(arena, diff)
    } else {
        let r = arena.symbol("_r");
        let r_lo = arena.pow(r, lo);
        let r_hi1 = arena.pow(r, hi1);
        let num = arena.sub(r_lo, r_hi1);
        let den = arena.sub(one, r);
        let s0 = arena.div(num, den);
        apply_euler_operator(arena, poly, s0, r, y)
    };
    let formula = arena.mul(&[c, formula]);
    if as_rat(arena, y).is_some() || const_value(arena, y).is_some() {
        return Some(formula);
    }
    // A real constant ratio away from 1 (`e²`, `e⁻¹`) needs no case split
    // (`y ≠ 1` certified: a 16-digit value beyond the margin).
    if walk::free_symbols(arena, y).is_empty()
        && crate::transforms::evalf::eval_const_f64(arena, y)
            .is_some_and(|f| (f - 1.0).abs() > 1e-9)
    {
        return Some(formula);
    }
    // A ratio that cannot be 1 under the declared assumptions (`−a`, `a + 1`
    // for a positive `a`) needs no case split.
    if equality_unreachable(arena, y, one) {
        return Some(formula);
    }
    // Symbolic ratio: Piecewise on y = 1.  Both conditions are explicit so
    // that `eval` only selects a branch once `y` is known.
    let poly_sum = faulhaber_sym(arena, poly, lo, hi);
    let poly_sum = arena.mul(&[c, poly_sum]);
    let cond = arena.eq_(y, one);
    let ncond = arena.ne_(y, one);
    Some(arena.piecewise(&[(poly_sum, cond), (formula, ncond)]))
}

fn geometric_poly_infinite(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let (poly, y, c) = geometric_split(arena, body, var)?;
    // `Σ P(k)·yᵏ` (`P ≠ 0`) converges exactly where `|y| < 1`.
    let mut region = None;
    match abs_less_than_one(arena, y) {
        Truth::True => {}
        Truth::Unknown if symbolic_ratio(arena, y) => region = Some(open_unit_disc(arena, y)),
        Truth::False => {
            // Divergent: direction known only for positive ratio & rational sign.
            let y_pos = const_sign(arena, y) == SignSet::POSITIVE;
            let lead = poly.last().map(|(_, c)| *c);
            let sign = match lead {
                Some(l) if y_pos => {
                    let lc = arena.mul(&[c, l]);
                    const_sign(arena, lc)
                }
                _ => SignSet::UNKNOWN,
            };
            return Some(SumOutcome::Divergent(infinity_of_sign(arena, sign)));
        }
        Truth::Unknown => return Some(SumOutcome::Unevaluated),
    }
    let degree = poly.iter().map(|(p, _)| *p).max().unwrap_or(0);
    let formula = if degree > MAX_EULER_OPERATOR_DEGREE {
        // Σ_{k≥lo} = lim G(N + 1) − G(lo) = −G(lo) for |y| < 1
        let g = geometric_antidifference(arena, &poly, y, var);
        let g_lo = subs::subs(arena, g, var, lo);
        arena.neg(g_lo)
    } else {
        let r = arena.symbol("_r");
        let one = arena.one;
        let r_lo = arena.pow(r, lo);
        let den = arena.sub(one, r);
        let s0 = arena.div(r_lo, den);
        apply_euler_operator(arena, &poly, s0, r, y)
    };
    let total = arena.mul(&[c, formula]);
    let mut total = eval::eval(arena, total);
    if degree <= MAX_EULER_OPERATOR_DEGREE
        && let Some(shorter) = from_zero_form(arena, body, var, &poly, y, c, lo)
        && arena.count_ops(shorter) < arena.count_ops(total)
        && arena.display(shorter).to_string().len() < arena.display(total).to_string().len()
    {
        total = shorter;
    }
    Some(closed_or_conditional(total, region))
}

/// Most terms [`from_zero_form`] adds or removes at the lower limit.
const MAX_SHIFT_TERMS: i64 = 8;

/// `Σ_{k≥lo} P(k)·c·yᵏ` as the sum from 0 (`P(y·d/dy)` of `1/(1 − y)`) less
/// the terms `k = 0, …, lo − 1` (plus `k = lo, …, −1` for `lo < 0`), for an
/// integer `lo ≠ 0` with `|lo| ≤` [`MAX_SHIFT_TERMS`].  The caller keeps
/// this form when it is shorter (fewer operations and fewer characters)
/// than the one from `y^lo/(1 − y)`, which over one denominator can be
/// much longer: in 0.55 `Σ_{k≥2} k·xᵏ/3ᵏ` printed `x*(-27*x^2 + 6*x*(9*x -
/// 27))/(-81*x^2 + 486*x - 729)` (0.54: `1/3*x*(-1/3*x + 1)^(-2) - 1/3*x`;
/// now `3*x*(-x + 3)^(-2) - 1/3*x`).
fn from_zero_form(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    poly: &[(usize, ExprId)],
    y: ExprId,
    c: ExprId,
    lo: ExprId,
) -> Option<ExprId> {
    let lo_i = as_i64(arena, lo)?;
    if lo_i == 0 || lo_i.unsigned_abs() > MAX_SHIFT_TERMS.unsigned_abs() {
        return None;
    }
    let r = arena.symbol("_r");
    let one = arena.one;
    let den = arena.sub(one, r);
    let s0 = arena.div(one, den);
    let from_zero = apply_euler_operator(arena, poly, s0, r, y);
    let mut parts = vec![arena.mul(&[c, from_zero])];
    let (range, sign) = if lo_i > 0 {
        (0..lo_i, true)
    } else {
        (lo_i..0, false)
    };
    for k in range {
        let ke = arena.int(k);
        let t = subs::subs(arena, body, var, ke);
        let t = eval::eval(arena, t);
        if !is_finite_value(arena, t) {
            return None;
        }
        parts.push(if sign { arena.neg(t) } else { t });
    }
    let total = arena.add(&parts);
    Some(eval::eval(arena, total))
}

/// Is the symbol-free, non-rational `y` exactly on the unit circle
/// (`y·conj(y) = 1` exactly) and certainly not `1`?
fn on_unit_circle_not_one(arena: &mut Arena, y: ExprId) -> bool {
    if !walk::free_symbols(arena, y).is_empty() || walk::has_unevaluated(arena, y) {
        return false;
    }
    let c = arena.conjugate(y);
    let n = arena.mul(&[y, c]);
    let n = arena.expand_expr(n);
    if eval_rat(arena, n) != Some(Q::one()) {
        return false;
    }
    let one = arena.one;
    let d = arena.sub(y, one);
    let d = eval::eval(arena, d);
    const_nonzero(arena, d)
}

/// `−ln(1 − x)`, as `ln(q/p)` when `1 − x = p/q` is a positive rational.
fn neg_ln_one_minus(arena: &mut Arena, x: ExprId) -> ExprId {
    let one = arena.one;
    let omx = arena.sub(one, x);
    let omx = eval::eval(arena, omx);
    if let Some(r) = as_rat(arena, omx)
        && r.is_positive()
    {
        let inv = rat_expr(arena, Q::one() / r);
        return arena.ln(inv);
    }
    let l = arena.ln(omx);
    arena.neg(l)
}

/// `Li_m(y)` for an integer order `m ≥ 1` (`Li_1(y) = −ln(1 − y)`).
fn polylog_of_order(arena: &mut Arena, m: i64, y: ExprId) -> ExprId {
    if m == 1 {
        return neg_ln_one_minus(arena, y);
    }
    let order = arena.int(m);
    arena.lib_apply(LibFn::PolyLog, &[order, y])
}

/// `Σ_{j≥j0, j ≡ j0 (mod step)} w^j/j^m` for `step = 1` with `j0 ≥ 1`, or
/// `step = 2` with an odd `j0`: the series `Li_m(w)`, or its odd part
/// `(Li_m(w) − Li_m(−w))/2` (`atanh(w)` for `m = 1`), less the terms
/// below `j0` (plus those from a negative `j0` up to `−1`).
///
/// `at_one` (for `w = 1`, `m = 1`, whose series diverge) takes the
/// regularised values `Li_1 → 0` and `atanh → ln 2`: the divergent parts
/// `−ln(1 − y)` of `Li_1(y)` and of `2·atanh(√y) = −ln(1 − y) + 2 ln 2 + o(1)`
/// cancel in a sum whose `1/(k + β)` coefficients add up to 0.
fn polylog_tail(arena: &mut Arena, m: i64, w: ExprId, j0: i64, step: i64, at_one: bool) -> ExprId {
    let series = if at_one && m == 1 {
        if step == 1 {
            arena.zero
        } else {
            let two = arena.int(2);
            arena.ln(two)
        }
    } else if step == 1 {
        polylog_of_order(arena, m, w)
    } else if m == 1 {
        arena.atanh(w)
    } else {
        let plus = polylog_of_order(arena, m, w);
        let nw = arena.neg(w);
        let nw = eval::eval(arena, nw);
        let minus = polylog_of_order(arena, m, nw);
        let d = arena.sub(plus, minus);
        let half = arena.rational(1, 2);
        arena.mul(&[half, d])
    };
    let mut terms = vec![series];
    let (mut j, end, sign) = if j0 >= 1 { (1, j0, -1) } else { (j0, 0, 1) };
    while j < end {
        let wj = pow_rat(arena, w, &rat_i(j));
        let jm = rat_expr(arena, rat_pow_i(&rat_i(j), -m) * rat_i(sign));
        terms.push(arena.mul(&[jm, wj]));
        j += step;
    }
    add_all(arena, &terms)
}

/// Largest denominator degree of `R` in [`geometric_rational_infinite`].
const MAX_POLYLOG_DENOMINATOR_DEGREE: usize = 16;

/// `Σ_{k≥lo} R(k)·Y^k` for a rational function `R` (rational coefficients,
/// non-constant denominator) whose poles are integers or half-integers
/// below `lo`: with the partial fractions `R = P + Σ c/(k + β)^m`,
///
/// ```text
/// Σ_{k≥lo} Y^k/(k + β)^m = Y^(−β)·(Li_m(Y) − Σ_{j=1}^{lo+β−1} Y^j/j^m)
/// ```
///
/// (`Li_1(Y) = −ln(1 − Y)`); for `β = h/2` with an odd `h` the index
/// `j = 2k + h` is odd and, with `w² = Y` (either root: the result is even
/// in `w`), the sum is `2^m·w^(−h)` times the odd part
/// `(Li_m(w) − Li_m(−w))/2` less its terms `j < 2·lo + h`.  The
/// polynomial part `Σ P(k)·Y^k` is summed by
/// [`geometric_poly_infinite`].  The series converges for `|Y| < 1`; for
/// `deg R < 0` also at `Y = −1` (Leibniz) and at an exactly unimodular
/// `Y ≠ 1` (Dirichlet; the value by Abel's theorem); for `deg R ≤ −2` at
/// `Y = 1` (a body without geometric factor, or `(−1)^(2k)`), where the
/// divergent `Li_1(1)` parts cancel and are dropped.  A symbolic `Y` closes
/// only when the declared assumptions bound it inside the unit disc, as
/// `Σ Y^k` does (see the module docs).  Divergent and undecided cases are
/// left to the later strategies (`None`).
///
/// Before 0.48 `Σ_{k≥1} (1/2)^k/k²`, `Σ (1/2)^k/k³` and
/// `Σ (1/2)^k/(k²(k + 1))` stayed unevaluated (SymPy 1.14: `π²/12 −
/// ln²2/2`, `polylog(3, 1/2)`, `−1 − ln²2/2 + ln 2 + π²/12`).
fn geometric_rational_infinite(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let lo_i = as_i64(arena, lo)?;
    // A rational body is the ratio 1: `Σ_{k≥1} (1 − 3k)/((2k − 3)²(k + 1)(k + 3))`
    // with poles at integers and half-integers was refused (SymPy 1.14:
    // `nan`).
    let g = geometric_factors(arena, body, var).unwrap_or_else(|| GeometricFactors {
        rest: body,
        ratio: arena.one,
        constant_parts: Vec::new(),
    });
    let y = g.ratio;
    let (num, den) = polybridge::as_numer_denom(arena, g.rest);
    let num_degree = polybridge::expr_to_poly(arena, num, var)?.degree()?;
    let den_degree = polybridge::expr_to_poly(arena, den, var)?.degree()?;
    if den_degree == 0 || den_degree > MAX_POLYLOG_DENOMINATOR_DEGREE {
        return None;
    }
    let at_one = as_rat(arena, y).is_some_and(|q| q.is_one());
    // A symbolic ratio whose modulus the assumptions do not decide: the
    // closed form under the exact convergence condition (D2), filled in
    // below once the poles are known.
    let mut undecided = false;
    match as_rat(arena, y) {
        Some(q) if q.is_zero() => return None,
        Some(q) if q.abs() < Q::one() => {}
        // Alternating with terms decreasing to zero.
        Some(q) if q == -Q::one() && num_degree < den_degree => {}
        // A trivial ratio (`(−1)^(2k)`): absolutely convergent.
        Some(_) if at_one && num_degree + 2 <= den_degree => {}
        Some(_) => return None,
        None => match abs_less_than_one(arena, y) {
            Truth::True if const_nonzero(arena, y) => {}
            // Dirichlet's test on the unit circle (`Σ i^k/k²`), and Abel's
            // theorem for the value.
            Truth::Unknown if num_degree < den_degree && on_unit_circle_not_one(arena, y) => {}
            Truth::Unknown if symbolic_ratio(arena, y) => undecided = true,
            _ => return None,
        },
    }
    let (poly_part, poles) = rational_decompose(arena, g.rest, var)?;
    // `Σ R(k)·yᵏ` converges for `|y| < 1`; for `deg R < 0` also on the rest
    // of the unit circle (Dirichlet; the value by Abel's theorem, the
    // polylogarithms being continuous there), and for `deg R ≤ −2` at
    // `y = 1` too, where the closed form has a finite value only when no
    // `Li₁ = −ln(1 − y)` occurs (the divergent parts cancel otherwise: that
    // point is left to the `Sum`, which closes at `y = 1`).
    let region = if undecided {
        let logs = poles.iter().any(|p| p.m == 1);
        Some(if num_degree >= den_degree {
            open_unit_disc(arena, y)
        } else if num_degree + 2 <= den_degree && !logs {
            closed_unit_disc(arena, y)
        } else {
            closed_unit_disc_except_one(arena, y)
        })
    } else {
        None
    };
    let mut terms = Vec::new();
    for p in &poles {
        let two_beta = &p.beta * rat_i(2);
        if !two_beta.is_integer() {
            return None;
        }
        let h = two_beta.to_integer().to_i64()?;
        let m = i64::from(p.m);
        let c = rat_expr(arena, p.c.clone());
        if h % 2 == 0 {
            // j = k + β from j0 = lo + β; j ≤ 0 would be a pole in range.
            let beta = h / 2;
            let j0 = lo_i.checked_add(beta)?;
            if j0 < 1 || j0 - 1 > MAX_TELESCOPE_SHIFT {
                return None;
            }
            let tail = polylog_tail(arena, m, y, j0, 1, at_one);
            let shift = pow_rat(arena, y, &rat_i(-beta));
            terms.push(arena.mul(&[c, shift, tail]));
        } else {
            // j = 2k + h (odd) from j0 = 2·lo + h, Y^k = w^(j − h).
            let j0 = lo_i.checked_mul(2)?.checked_add(h)?;
            if j0.abs() > 2 * MAX_TELESCOPE_SHIFT + 1 || m > 62 {
                return None;
            }
            let w = pow_rat(arena, y, &Q::new(BigInt::one(), BigInt::from(2)));
            let w = eval::eval(arena, w);
            let tail = polylog_tail(arena, m, w, j0, 2, at_one);
            let shift = pow_rat(arena, w, &rat_i(-h));
            let scale = arena.int(1i64 << m);
            terms.push(arena.mul(&[c, scale, shift, tail]));
        }
    }
    if !poly_part.is_zero() {
        let p = poly_at(arena, &poly_part, var);
        let yk = arena.pow(y, var);
        let p_body = arena.mul(&[p, yk]);
        match geometric_poly_infinite(arena, p_body, var, lo)? {
            SumOutcome::Closed(v) => terms.push(v),
            // `|y| < 1`, the region already chosen for a polynomial part.
            SumOutcome::Conditional { value, .. } if undecided => terms.push(value),
            _ => return None,
        }
    }
    tracing::debug!("summation: polylogarithm series");
    let total = add_all(arena, &terms);
    let c = mul_all(arena, &g.constant_parts);
    let total = arena.mul(&[c, total]);
    let total = eval::eval(arena, total);
    Some(closed_or_conditional(total, region))
}

// ═══════════════════════════════════════════════════════════════════════════
// Infinite sums
// ═══════════════════════════════════════════════════════════════════════════

fn infinite_sum(arena: &mut Arena, body: ExprId, var: ExprId, lo: ExprId) -> SumOutcome {
    // 0. Constant body.
    if !depends_on(arena, body, var) {
        let v = eval::eval(arena, body);
        if arena.is_zero_structural(v) {
            return SumOutcome::Closed(v);
        }
        if !const_nonzero(arena, v) {
            return SumOutcome::Unevaluated;
        }
        let sign = const_sign(arena, v);
        return SumOutcome::Divergent(infinity_of_sign(arena, sign));
    }
    // 0b. A term that is 0 but at finitely many integers.
    if let Some(found) = few_terms_sum(arena, body, var, lo, None) {
        let Some(found) = found else {
            return SumOutcome::Unevaluated;
        };
        let Some(open) = found.lower.open_conditions(arena, lo, None) else {
            return SumOutcome::Unevaluated;
        };
        let region = (!open.is_empty()).then(|| arena.and(&open));
        let value = eval::eval(arena, found.value);
        return closed_or_conditional(value, region);
    }
    let node = arena.node(body).clone();

    // 1. Rational functions (handles cancellation between divergent pieces).
    if let Some(r) = rational_sum_infinite(arena, body, var, lo) {
        return r;
    }
    // 1b. Even rational functions with non-rational poles (and their
    //     alternating versions) by the residue theorem.
    if let Some(r) = residue_sum_infinite(arena, body, var, lo) {
        return r;
    }
    // 1c. Alternating rational functions, pole by pole.
    if let Some(r) = alternating_rational_infinite(arena, body, var, lo) {
        return r;
    }

    // 2. Sums.
    if let ExprNode::Add(ref terms) = node {
        let terms: Vec<ExprId> = terms.to_vec();
        if let Some(r) = telescoping_infinite(arena, &terms, var, lo) {
            return r;
        }
        let mut closed = Vec::new();
        let mut divergent: Vec<Option<ExprId>> = Vec::new();
        let mut regions = Vec::new();
        let mut unknown = 0usize;
        for &t in &terms {
            match infinite_sum(arena, t, var, lo) {
                SumOutcome::Closed(v) => closed.push(v),
                SumOutcome::Conditional { value, region } => {
                    closed.push(value);
                    regions.push(region);
                }
                SumOutcome::Divergent(d) => divergent.push(d),
                SumOutcome::Unevaluated => unknown += 1,
            }
        }
        if unknown == 0 && divergent.is_empty() {
            let s = add_all(arena, &closed);
            let s = eval::eval(arena, s);
            // Every part converges where all the conditions hold.
            let region = match regions.len() {
                0 => None,
                1 => Some(regions[0]),
                _ => Some(arena.and(&regions)),
            };
            return closed_or_conditional(s, region);
        }
        // A divergent part next to a conditional one: undecided outside
        // the condition.
        if !regions.is_empty() {
            return SumOutcome::Unevaluated;
        }
        if unknown == 0 && divergent.len() == 1 {
            return SumOutcome::Divergent(divergent[0]);
        }
        if unknown == 0 && !divergent.is_empty() {
            // Several divergent pieces: decisive only if they all point the same way.
            let first = divergent[0];
            if first.is_some() && divergent.iter().all(|d| *d == first) {
                return SumOutcome::Divergent(first);
            }
        }
        return SumOutcome::Unevaluated;
    }

    // 3. Constant-factor extraction.
    if let ExprNode::Mul(ref factors) = node {
        let factors: Vec<ExprId> = factors.to_vec();
        let (consts, varf): (Vec<ExprId>, Vec<ExprId>) = factors
            .iter()
            .copied()
            .partition(|&f| !depends_on(arena, f, var));
        if !consts.is_empty() && !varf.is_empty() {
            let c = mul_all(arena, &consts);
            let c = eval::eval(arena, c);
            if arena.is_zero_structural(c) {
                return SumOutcome::Closed(c);
            }
            let inner = mul_all(arena, &varf);
            return match infinite_sum(arena, inner, var, lo) {
                outcome @ (SumOutcome::Closed(_) | SumOutcome::Conditional { .. }) => {
                    scale_outcome(arena, c, outcome)
                }
                // `Σ x/k` converges at `x = 0`: no divergence claim for a
                // factor that may vanish (an unassumed `x` was "divergent").
                SumOutcome::Divergent(_) if !const_nonzero(arena, c) => SumOutcome::Unevaluated,
                SumOutcome::Divergent(Some(inf)) => match const_sign(arena, c) {
                    SignSet::POSITIVE => SumOutcome::Divergent(Some(inf)),
                    SignSet::NEGATIVE => {
                        let flipped = if inf == arena.infinity {
                            arena.neg_infinity
                        } else {
                            arena.infinity
                        };
                        SumOutcome::Divergent(Some(flipped))
                    }
                    _ => SumOutcome::Divergent(None),
                },
                other => other,
            };
        }
    }

    // 4. Shape-based recognisers: p-series, then geometric / arithmetico-
    //    geometric (symbolic polynomial multipliers), then the power-series table.
    let shape = term_shape(arena, body, var, TermRange::From(lo));
    if let Some(shape) = &shape
        && let Some(r) = p_series_infinite(arena, shape, lo)
    {
        return r;
    }
    if let Some(r) = geometric_poly_infinite(arena, body, var, lo) {
        return r;
    }
    if let Some(shape) = &shape
        && let Some(r) = power_series_infinite(arena, shape, var, lo)
    {
        return r;
    }
    // 4b. Factorials (αk + β)! with β/α a common non-zero integer offset
    //     s: the table's (αk)! after k = j − s (Σ_{k≥0} 1/(k + 2)! = e − 2
    //     was refused).
    if let Some(shape) = &shape
        && let Some(r) = shifted_power_series(arena, shape, body, var, lo)
    {
        return r;
    }

    // 5. Negative-binomial series Σ P(k)·C(k+c, k)·xᵏ.
    if let Some(r) = negative_binomial_series(arena, body, var, lo) {
        return r;
    }

    // 6. Gosper antidifference with an exactly computable tail limit.
    if let Some(r) = gosper_infinite(arena, body, var, lo) {
        return r;
    }

    // 6b. Rational function times a geometric term: polylogarithms.
    if let Some(r) = geometric_rational_infinite(arena, body, var, lo) {
        return r;
    }

    // 7. Convergence tests can still prove divergence.
    if Truth::from(crate::calculus::convergence::is_convergent(
        arena, body, var,
    ))
    .is_false()
    {
        let sign = eventual_sign(arena, body, var);
        return SumOutcome::Divergent(infinity_of_sign(arena, sign));
    }

    SumOutcome::Unevaluated
}

/// [`power_series_infinite`] after the index shift `k = j − s` that turns
/// the factorials `(αk + β)!` (all with `β/α` an integer, `s` the
/// smallest) into `(αj + β − αs)!`.
fn shifted_power_series(
    arena: &mut Arena,
    shape: &TermShape,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let lo_i = as_i64(arena, lo)?;
    let mut shift: Option<Q> = None;
    for (al, be, _) in &shape.facts {
        if al.is_zero() {
            return None;
        }
        let s = be / al;
        if !s.is_integer() {
            return None;
        }
        shift = Some(match shift {
            Some(t) if t <= s => t,
            _ => s,
        });
    }
    // No factorial: a single power `(k + β)^p` with an integer `β ≠ 0`
    // becomes the table's `k^p` (`Σ_{k≥0} x^k/(k + 1) = −ln(1 − x)/x` was
    // refused; SymPy 1.14: `summation((1/2)**k/(k + 1), (k, 0, oo))` →
    // `2·log(2)`).
    if shape.facts.is_empty()
        && let [(beta, _)] = shape.lin_pows.as_slice()
        && beta.is_integer()
        && !beta.is_zero()
    {
        shift = Some(beta.clone());
    }
    let s = shift?.to_integer().to_i64()?;
    if s == 0 || s.abs() > MAX_TELESCOPE_SHIFT {
        return None;
    }
    let ms = arena.int(-s);
    let j = arena.add(&[var, ms]);
    let shifted = subs::subs(arena, body, var, j);
    let shifted = eval::eval(arena, shifted);
    let lo2 = arena.int(lo_i.checked_add(s)?);
    let shape2 = term_shape(arena, shifted, var, TermRange::From(lo2))?;
    power_series_infinite(arena, &shape2, var, lo2)
}

/// Largest denominator degree [`residue_sum_infinite`] handles.
const MAX_RESIDUE_DEGREE: usize = 8;

/// Is `N/D` an even function of its variable (all monomials of `N` and `D`
/// of one parity, the same for both, or opposite parities for an odd
/// over odd quotient)?
fn is_even_rational(n: &Poly, d: &Poly) -> bool {
    let parity = |p: &Poly| -> Option<usize> {
        let mut par: Option<usize> = None;
        for (i, c) in p.coeffs().iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            match par {
                None => par = Some(i % 2),
                Some(q) if q != i % 2 => return None,
                _ => {}
            }
        }
        par
    };
    matches!((parity(n), parity(d)), (Some(a), Some(b)) if a == b)
}

/// `Σ_{k=lo}^{∞} (±1)^k·N(k)/D(k)` for an even rational function (after an
/// integer shift of `k`) with `deg D − deg N ≥ 2`, a square-free `D`
/// without integer roots and all roots `α` in closed form, by the residue
/// theorem (SymPy's `eval_sum_residue`, BSD):
///
/// `Σ_{k∈ℤ} f(k) = −π·Σ_α cot(πα)·N(α)/D′(α)` (`csc` for `(−1)^k f(k)`),
/// `Σ_{k≥0} f(k) = (Σ_{k∈ℤ} f(k) + f(0))/2` for even `f`, and the first
/// terms added or removed for another `lo`.  `Σ_{k≥0} 1/(k² + 1) =
/// 1/2 + π·coth(π)/2` was refused.
fn residue_sum_infinite(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let lo_i = as_i64(arena, lo)?;
    // (−1)^(±k + c) factors.
    let mut alternating = false;
    let mut negate = false;
    let mut rest = Vec::new();
    for f in mul_factors(arena, body) {
        if let ExprNode::Pow(b, e) = arena.node(f).clone()
            && as_rat(arena, b) == Some(-Q::one())
            && depends_on(arena, e, var)
        {
            let (a, c) = linear_in(arena, e, var)?;
            if !(a.is_one() || a == -Q::one()) || !c.is_integer() {
                return None;
            }
            alternating = !alternating;
            if num_integer::Integer::is_odd(&c.to_integer()) {
                negate = !negate;
            }
            continue;
        }
        rest.push(f);
    }
    let r = mul_all(arena, &rest);
    let r = combine_fractions(arena, r);
    let (n_e, d_e) = polybridge::as_numer_denom(arena, r);
    let mut np = polybridge::expr_to_poly(arena, n_e, var)?;
    let mut dp = polybridge::expr_to_poly(arena, d_e, var)?;
    let (dn, dd) = (np.degree()?, dp.degree()?);
    if np.is_zero() || dd < dn + 2 || dd > MAX_RESIDUE_DEGREE {
        return None;
    }
    let mut start = lo_i;
    if !is_even_rational(&np, &dp) {
        // k = j + s centres the poles: s = −b/(a·deg) for D = a·k^deg + b·k^(deg−1) + …
        let s = -dp.coeff(dd - 1) / (dp.coeff(dd) * rat_i(dd as i64));
        if !s.is_integer() {
            return None;
        }
        let s = s.to_integer().to_i64()?;
        np = gosper::poly_shift(&np, s);
        dp = gosper::poly_shift(&dp, s);
        if !is_even_rational(&np, &dp) {
            return None;
        }
        start = start.checked_sub(s)?;
        if alternating && s % 2 != 0 {
            negate = !negate;
        }
    }
    if !Poly::gcd(&dp, &dp.derivative()).is_constant() || start.abs() > MAX_TELESCOPE_SHIFT {
        return None;
    }
    let d_expr = poly_expr(arena, &dp, var);
    let roots = match crate::transforms::solve::solve_classified_real(arena, d_expr, var)
        .points_if_complete()
    {
        Some(roots) if roots.len() == dd => roots,
        _ => return None,
    };
    let n_expr = poly_expr(arena, &np, var);
    let dd_expr = poly_expr(arena, &dp.derivative(), var);
    let pi = arena.pi;
    // f even: the residues at α and −α are equal (cot and N/D′ are both
    // odd), so each pair counts twice through one representative, the one
    // with a positive leading coefficient (`2i`, not `−2i`: eval keeps
    // `cosh(−2π)`).
    let all: Vec<ExprId> = roots.iter().map(|&r| eval::eval(arena, r)).collect();
    let mut chosen: Vec<(ExprId, i64)> = Vec::with_capacity(dd);
    let mut used = vec![false; all.len()];
    for i in 0..all.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let neg = arena.neg(all[i]);
        let neg = eval::eval(arena, neg);
        let partner = (0..all.len()).find(|&j| !used[j] && all[j] == neg);
        match partner {
            Some(j) => {
                used[j] = true;
                let (ci, _) = arena.as_coeff_term(all[i]);
                let rep = if ci.is_negative() { all[j] } else { all[i] };
                chosen.push((rep, 2));
            }
            None => chosen.push((all[i], 1)),
        }
    }
    let mut residues = Vec::with_capacity(dd);
    for (alpha, mult) in chosen {
        if as_rat(arena, alpha).is_some_and(|q| q.is_integer())
            || walk::post_order_ids(arena, alpha)
                .into_iter()
                .any(|id| matches!(arena.node(id), ExprNode::RootOf(..)))
        {
            return None;
        }
        let pa = arena.mul(&[pi, alpha]);
        let pa = eval::eval(arena, pa);
        let s = arena.sin(pa);
        let weight = if alternating {
            let m1 = arena.int(-1);
            arena.pow(s, m1)
        } else {
            let c = arena.cos(pa);
            arena.div(c, s)
        };
        let nv = subs::subs(arena, n_expr, var, alpha);
        let dv = subs::subs(arena, dd_expr, var, alpha);
        let q = arena.div(nv, dv);
        let m = arena.int(mult);
        residues.push(arena.mul(&[m, weight, q]));
    }
    let res_sum = add_all(arena, &residues);
    let m_pi = arena.neg(pi);
    let full = arena.mul(&[m_pi, res_sum]);
    // h(j) = (±1)^j·N(j)/D(j) at an integer j.
    let h = |arena: &mut Arena, j: i64| -> ExprId {
        let jq = rat_i(j);
        let v = np.eval(&jq) / dp.eval(&jq);
        let v = if alternating && j % 2 != 0 { -v } else { v };
        rat_expr(arena, v)
    };
    let h0 = h(arena, 0);
    let half = rat_expr(arena, Q::new(BigInt::one(), BigInt::from(2)));
    let from_zero = arena.add(&[full, h0]);
    let mut parts = vec![arena.mul(&[half, from_zero])];
    if start > 0 {
        for j in 0..start {
            let v = h(arena, j);
            parts.push(arena.neg(v));
        }
    } else {
        for j in start..0 {
            parts.push(h(arena, j));
        }
    }
    let mut total = add_all(arena, &parts);
    if negate {
        total = arena.neg(total);
    }
    Some(SumOutcome::Closed(eval::eval(arena, total)))
}

/// `Σ_{k=lo}^{∞} (−1)^k·R(k)` for a rational function `R` with rational
/// coefficients and at least two poles: by partial fractions, each pole
/// term `c·(−1)^k/(k + β)^m` is a convergent alternating p-series with a
/// closed form for integer and half-integer `β` ([`p_series_infinite`]),
/// so the sum is the sum of theirs.  A nonzero polynomial part makes the
/// terms oscillate without tending to `0`.  `Σ_{k≥0} (−1)^k/((k+1)(k+2))`
/// was refused (SymPy 1.14: `2·log(2) − 1`).
fn alternating_rational_infinite(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let mut sign: Option<Q> = None;
    let mut rest = Vec::new();
    for f in mul_factors(arena, body) {
        if let ExprNode::Pow(b, e) = *arena.node(f)
            && as_rat(arena, b) == Some(-Q::one())
            && depends_on(arena, e, var)
        {
            let (a, c) = linear_in(arena, e, var)?;
            if sign.is_some() || !(a.is_one() || a == -Q::one()) || !c.is_integer() {
                return None;
            }
            let odd = num_integer::Integer::is_odd(&c.to_integer());
            sign = Some(if odd { -Q::one() } else { Q::one() });
            continue;
        }
        rest.push(f);
    }
    let sign = sign?;
    let r = mul_all(arena, &rest);
    let (poly_part, poles) = rational_decompose(arena, r, var)?;
    if !poly_part.is_zero() {
        return Some(SumOutcome::Divergent(None));
    }
    if poles.len() < 2 {
        return None;
    }
    let alt = {
        let m1 = arena.neg_one;
        arena.pow(m1, var)
    };
    let mut parts = Vec::with_capacity(poles.len());
    for p in &poles {
        let kb = add_rat(arena, var, &p.beta);
        let t = pow_rat(arena, kb, &rat_i(-i64::from(p.m)));
        let ce = rat_expr(arena, &p.c * &sign);
        let term = arena.mul(&[ce, alt, t]);
        match infinite_sum(arena, term, var, lo) {
            SumOutcome::Closed(v) if !walk::has_unevaluated(arena, v) => parts.push(v),
            _ => return None,
        }
    }
    let total = add_all(arena, &parts);
    Some(SumOutcome::Closed(eval::eval(arena, total)))
}

/// Eventual sign of `body(k)` for large `k`, when structurally obvious:
/// a hypergeometric monomial with a non-alternating sign and positive
/// geometric base has the sign of its constant (`UNKNOWN` otherwise).
fn eventual_sign(arena: &mut Arena, body: ExprId, var: ExprId) -> SignSet {
    let Some(shape) = term_shape(arena, body, var, TermRange::Eventual) else {
        return SignSet::UNKNOWN;
    };
    if shape.alternating || shape.numeric_base.is_negative() {
        return SignSet::UNKNOWN;
    }
    for (b, a) in &shape.bases {
        let even = if a.is_integer() {
            a.to_integer().to_i64().map(|n| n % 2 == 0)
        } else {
            Some(false)
        };
        match even {
            Some(true) => continue,
            None => return SignSet::UNKNOWN,
            Some(false) => {}
        }
        if const_sign(arena, *b) != SignSet::POSITIVE {
            return SignSet::UNKNOWN;
        }
    }
    const_sign(arena, shape.constant)
}

/// Gosper for infinite sums: `Σ_{k=lo}^{∞} t(k) = lim_{N→∞} g(N+1) − g(lo)`
/// when the tail limit is exactly computable (rational tail, or a
/// `P(N)·r^N` tail with `|r| < 1`).
fn gosper_infinite(arena: &mut Arena, body: ExprId, var: ExprId, lo: ExprId) -> Option<SumOutcome> {
    let n = arena.symbol("_N");
    // (Checked at the lower limit: `Σ_{k≥−1} C(k + 2, k)/2ᵏ` was `nan`.)
    let found = gosper_to_bound(arena, body, var, lo, n, false)?;
    let g = eval::eval(arena, found.value);
    let limit = limit_at_infinity(arena, g, n)?;
    if !is_finite_value(arena, limit) {
        // Divergence does not depend on the lower limit.
        return Some(SumOutcome::Closed(limit));
    }
    // The condition on a symbolic `lo`, as for a finite sum.
    let open = found.lower.open_conditions(arena, lo, None)?;
    let region = (!open.is_empty()).then(|| arena.and(&open));
    Some(closed_or_conditional(limit, region))
}

// ── p-series ────────────────────────────────────────────────────────────────

/// `Σ_{k=lo}^{∞} c·(±1)^k·(k+β)^(−p)`.
fn p_series_infinite(arena: &mut Arena, shape: &TermShape, lo: ExprId) -> Option<SumOutcome> {
    if !shape.is_pure_lin_pows() || shape.lin_pows.len() != 1 {
        return None;
    }
    let (beta, exp) = shape.lin_pows[0].clone();
    let c = shape.constant;
    if exp >= -Q::one() {
        // Terms do not decay fast enough (or grow).
        if shape.alternating {
            if exp >= Q::zero() {
                return Some(SumOutcome::Divergent(None));
            }
            // Alternating with (k+β)^(−p), 0 < p ≤ 1: conditionally convergent.
            // Closed forms only for p = 1 (handled below); otherwise leave.
        } else {
            let sign = const_sign(arena, c);
            return Some(SumOutcome::Divergent(infinity_of_sign(arena, sign)));
        }
    }
    if !exp.is_integer() {
        return None;
    }
    let p = usize::try_from(-exp.to_integer()).ok()?;
    let lo_r = const_value(arena, lo)?;
    let q = &lo_r + &beta; // first argument k+β
    let value = if !shape.alternating {
        // Integer or half-integer offsets have Hurwitz-zeta closed forms.
        if beta.is_integer() || (&beta * rat_i(2)).is_integer() {
            hurwitz_zeta_closed(arena, p, &q)?
        } else {
            return None;
        }
    } else if beta.is_integer() {
        // Σ_{k=lo}^{∞} (−1)^k (k+β)^(−p) = (−1)^β [−η(p) − Σ_{j=1}^{q−1} (−1)^j j^(−p)]
        if !q.is_positive() {
            return None;
        }
        let qi = q.to_integer().to_i64()?;
        if qi > MAX_TELESCOPE_SHIFT {
            return None;
        }
        let eta = eta_value(arena, p)?;
        let mut acc = Q::zero();
        for j in 1..qi {
            let s = if j % 2 == 0 { Q::one() } else { -Q::one() };
            acc += s * rat_pow_i(&rat_i(j), -(p as i64));
        }
        let neg_eta = arena.neg(eta);
        let ce = rat_expr(arena, -acc);
        let inner = arena.add(&[neg_eta, ce]);
        let sign_beta = if beta.to_integer().to_i64()?.rem_euclid(2) == 0 {
            arena.one
        } else {
            arena.neg_one
        };
        let v = arena.mul(&[sign_beta, inner]);
        eval::eval(arena, v)
    } else if (&beta * rat_i(2)).is_integer() {
        // β = n + 1/2:  (k + β)^(−p) = 2^p (2(k+n) + 1)^(−p).  With j = k + n,
        // Σ_{k=lo}^{∞} (−1)^k (k+β)^(−p) = 2^p (−1)^n [β(p) − Σ_{j=0}^{s−1} (−1)^j (2j+1)^(−p)],
        // where s = lo + n is the first index of the tail.
        let half = Q::new(BigInt::one(), BigInt::from(2));
        let n = &beta - &half;
        let s = &q - &half;
        if !s.is_integer() || s.is_negative() {
            return None;
        }
        let si = s.to_integer().to_i64()?;
        if si > MAX_TELESCOPE_SHIFT {
            return None;
        }
        let ni = n.to_integer().to_i64()?;
        let beta_p = dirichlet_beta_value(arena, p)?;
        let mut acc = Q::zero();
        for j in 0..si {
            let sg = if j % 2 == 0 { Q::one() } else { -Q::one() };
            acc += sg * rat_pow_i(&rat_i(2 * j + 1), -(p as i64));
        }
        let ce = rat_expr(arena, -acc);
        let inner = arena.add(&[beta_p, ce]);
        let scale = rat_pow_i(&rat_i(2), p as i64)
            * if ni.rem_euclid(2) == 0 {
                Q::one()
            } else {
                -Q::one()
            };
        let se = rat_expr(arena, scale);
        let v = arena.mul(&[se, inner]);
        eval::eval(arena, v)
    } else {
        return None;
    };
    let total = arena.mul(&[c, value]);
    Some(SumOutcome::Closed(eval::eval(arena, total)))
}

// ── negative-binomial series ────────────────────────────────────────────────────

/// `Σ_{k=lo}^{∞} P(k)·C(k+c, k)·xᵏ`, where the binomial coefficient may also
/// be spelled `C(k+c, c)` and `c` is any `k`-free expression (numeric or
/// symbolic — `r − 1` for the NegativeBinomial pmf `C(k+r−1, k) pʳ (1−p)ᵏ`).
///
/// The base identity is the generalised binomial series, valid for every
/// `c` when `|x| < 1`:
///
/// ```text
/// Σ_{k≥0} C(k+c, k) xᵏ = (1 − x)^{−(c+1)}          (SymPy: (1 - x)**(-c - 1))
/// ```
///
/// A polynomial multiplier `P(k)` (symbolic coefficients allowed) is applied
/// through the Euler operator `P(x·d/dx)` exactly as for arithmetico-
/// geometric sums, so `Σ k·C(k+c,k) xᵏ = (c+1)·x·(1−x)^{−(c+2)}`; a lower
/// bound `lo > 0` subtracts the skipped leading terms, a lower bound `lo <
/// 0` adds the terms at `k = lo, …, −1` (each evaluated: `C(k + c, k) = 0`
/// there, Graham–Knuth–Patashnik; up to 0.55 `Σ_{k≥−1} C(k + 2, k)/2ᵏ`
/// stayed a `Sum`, it is 8).
///
/// Convergence follows this module's geometric-series convention: a
/// symbolic ratio whose modulus the assumptions do not bound gives the
/// closed form under `|x| < 1` ([`SumOutcome::Conditional`]; sufficient:
/// on the unit circle convergence depends on `c`).  `|x| ≥ 1` with a
/// numeric `c ≥ 0` is reported as divergent.  The shape `C(k + c, c)` has
/// the value of `C(k + c, k)` unless `c` is a negative integer
/// ([`negative_integer_shift`]).
fn negative_binomial_series(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    let lo_i = as_i64(arena, lo)?;
    if !(-MAX_ENUMERATION_TERMS..=MAX_ENUMERATION_TERMS).contains(&lo_i) {
        return None;
    }
    let mut consts = Vec::new();
    let mut poly_factors = Vec::new();
    let mut x_parts = Vec::new();
    let mut shift: Option<BinomialShift> = None;
    for f in mul_factors(arena, body) {
        let f = flatten_exponential(arena, f, var);
        if !depends_on(arena, f, var) {
            consts.push(f);
            continue;
        }
        match arena.node(f).clone() {
            ExprNode::Binomial(n, m) => {
                if shift.is_some() {
                    return None;
                }
                shift = Some(binomial_shift(arena, n, m, var)?);
            }
            ExprNode::Pow(base, exp)
                if !depends_on(arena, base, var) && depends_on(arena, exp, var) =>
            {
                let (a, b) = linear_in_sym(arena, exp, var)?;
                x_parts.push(pow_rat(arena, base, &a));
                if !arena.is_zero_structural(b) {
                    consts.push(pow_const(arena, base, b));
                }
            }
            ExprNode::Exp(arg) => {
                let (a, b) = linear_in_sym(arena, arg, var)?;
                let e = arena.e_const;
                x_parts.push(pow_rat(arena, e, &a));
                if !arena.is_zero_structural(b) {
                    consts.push(pow_const(arena, e, b));
                }
            }
            _ => {
                sym_poly_in(arena, f, var)?;
                poly_factors.push(f);
            }
        }
    }
    let (c, guard) = match shift? {
        BinomialShift::Lower(c) => (c, ShiftSign::NeverNegativeInteger),
        BinomialShift::Upper(c) => (c, negative_integer_shift(arena, c)),
    };
    if x_parts.is_empty() {
        return None;
    }
    // `C(k + c, c) = 0` for every `k` when `c` is a negative integer.
    if guard == ShiftSign::NegativeInteger {
        return Some(SumOutcome::Closed(arena.zero));
    }
    let x = mul_all(arena, &x_parts);
    let x = eval::eval(arena, x);
    // A symbolic ratio: the closed form for `|x| < 1` (sufficient; on the
    // unit circle convergence depends on `c`).
    let mut region = None;
    match abs_less_than_one(arena, x) {
        Truth::True => {}
        Truth::Unknown if symbolic_ratio(arena, x) => region = Some(open_unit_disc(arena, x)),
        Truth::False => {
            // |C(k+c, k)| ≥ 1 for a numeric c ≥ 0, so the terms cannot tend
            // to zero; for other `c` the question is left open.
            let c_val = const_value(arena, c)?;
            if c_val.is_negative() {
                return None;
            }
            let sign = if const_sign(arena, x) == SignSet::POSITIVE {
                // Leading coefficient of P (1 when there is no polynomial).
                let lead = if poly_factors.is_empty() {
                    arena.one
                } else {
                    let p_expr = mul_all(arena, &poly_factors);
                    let poly = sym_poly_in(arena, p_expr, var)?;
                    poly.last().map(|(_, c)| *c)?
                };
                let mut all = consts.clone();
                all.push(lead);
                let lc = mul_all(arena, &all);
                const_sign(arena, lc)
            } else {
                SignSet::UNKNOWN
            };
            return Some(SumOutcome::Divergent(infinity_of_sign(arena, sign)));
        }
        Truth::Unknown => return Some(SumOutcome::Unevaluated),
    }
    // (1 − r)^{−(c+1)} in a placeholder r, then P(r d/dr) and r → x.
    let r = arena.symbol("_r");
    let one = arena.one;
    let omr = arena.sub(one, r);
    let c1 = arena.add(&[c, one]);
    let neg_c1 = arena.neg(c1);
    let neg_c1 = eval::eval(arena, neg_c1);
    let s0 = arena.pow(omr, neg_c1);
    let f = if poly_factors.is_empty() {
        let at_x = subs::subs(arena, s0, r, x);
        eval::eval(arena, at_x)
    } else {
        let p_expr = mul_all(arena, &poly_factors);
        let poly = sym_poly_in(arena, p_expr, var)?;
        apply_euler_operator(arena, &poly, s0, r, x)
    };
    tracing::debug!("summation: negative-binomial series");
    consts.push(f);
    let mut total = mul_all(arena, &consts);
    if lo_i > 0 {
        let mut skipped =
            Vec::with_capacity(crate::base::cast::bounded_len(lo_i, MAX_ENUMERATION_TERMS)?);
        for k in 0..lo_i {
            let ke = arena.int(k);
            let t = subs::subs(arena, body, var, ke);
            skipped.push(eval::eval(arena, t));
        }
        let s = add_all(arena, &skipped);
        total = arena.sub(total, s);
    } else if lo_i < 0 {
        let mut below = Vec::with_capacity(
            crate::base::cast::bounded_len(lo_i.unsigned_abs(), MAX_ENUMERATION_TERMS)? + 1,
        );
        below.push(total);
        for k in lo_i..0 {
            let ke = arena.int(k);
            let t = subs::subs(arena, body, var, ke);
            let t = eval::eval(arena, t);
            if !is_finite_value(arena, t) {
                return None;
            }
            below.push(t);
        }
        total = arena.add(&below);
    }
    let mut total = eval::eval(arena, total);
    if guard == ShiftSign::Undecided {
        // An integer `c` of undecided sign: the identity for `c ≥ 0`, every
        // term 0 for `c < 0`.
        let zero = arena.zero;
        let nonnegative = arena.ge(c, zero);
        let otherwise = arena.bool_true;
        total = arena.piecewise(&[(total, nonnegative), (zero, otherwise)]);
    }
    Some(closed_or_conditional(total, region))
}

/// A binomial coefficient with the index `k` in its upper argument and a
/// `k`-free shift `c` ([`binomial_shift`]).
#[derive(Clone, Copy, Debug)]
enum BinomialShift {
    /// `C(k + c, k) = (c + 1)ₖ/k!`, for every `c`.
    Lower(ExprId),
    /// `C(k + c, c)`: `C(k + c, k)` by the symmetry `C(n, k) = C(n, n − k)`,
    /// which holds unless `c` is a negative integer, where every term is 0
    /// (a negative integer lower index, GKP).
    Upper(ExprId),
}

/// Whether the shift `c` of `C(k + c, c)` is a negative integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShiftSign {
    /// Not a negative integer: a non-negative integer, a constant that is
    /// not an integer, or a parameter not declared integer (for which the
    /// negative integers are a set of measure zero: the generic reading).
    NeverNegativeInteger,
    /// A negative integer (a literal, or declared integer and negative).
    NegativeInteger,
    /// An integer whose sign the assumptions do not decide.
    Undecided,
}

/// [`ShiftSign`] of `c`.  Up to 0.53 `Σ_{k≥0} C(k + c, c)/2ᵏ` for an
/// integer `c` was `(1/2)^(−c−1)`, `1/4` at `c = −3`, where every term
/// is 0.
fn negative_integer_shift(arena: &mut Arena, c: ExprId) -> ShiftSign {
    use crate::base::assumptions::{AssumptionCache, Props};
    if let Some(r) = const_value(arena, c) {
        return if r.is_integer() && r.is_negative() {
            ShiftSign::NegativeInteger
        } else {
            ShiftSign::NeverNegativeInteger
        };
    }
    let mut cache = AssumptionCache::new();
    if !Truth::from(cache.query(arena, c, Props::INTEGER)).is_true()
        || Truth::from(cache.query(arena, c, Props::NONNEGATIVE)).is_true()
    {
        return ShiftSign::NeverNegativeInteger;
    }
    // An integer above −1 (`n − 1` for a positive integer `n`).
    let one = arena.one;
    let c1 = arena.add(&[c, one]);
    let c1 = eval::eval(arena, c1);
    if Truth::from(cache.query(arena, c1, Props::POSITIVE)).is_true() {
        return ShiftSign::NeverNegativeInteger;
    }
    if Truth::from(cache.query(arena, c, Props::NEGATIVE)).is_true() {
        return ShiftSign::NegativeInteger;
    }
    ShiftSign::Undecided
}

/// The `k`-free shift `c` of a binomial coefficient written as `C(k + c, k)`
/// or `C(k + c, c)`; `None` for any other shape.
fn binomial_shift(arena: &mut Arena, n: ExprId, m: ExprId, var: ExprId) -> Option<BinomialShift> {
    if m == var {
        let c = arena.sub(n, var);
        let c = eval::eval(arena, c);
        return (!depends_on(arena, c, var)).then_some(BinomialShift::Lower(c));
    }
    if depends_on(arena, m, var) {
        return None;
    }
    // C(n, m) with n − m = k.
    let d = arena.sub(n, m);
    let d = arena.sub(d, var);
    is_zero_expr(arena, d).then_some(BinomialShift::Upper(m))
}

// ── power-series table ────────────────────────────────────────────────────────────

/// Convergence domain of a power series in `x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Domain {
    /// Converges for every `x`.
    Everywhere,
    /// `|x| < 1`.
    OpenUnit,
    /// `|x| ≤ 1`.
    ClosedUnit,
    /// `|x| < 1` or `x = −1`.
    OpenUnitOrMinusOne,
    /// `|x| ≤ 1` and `x ≠ 1`.
    ClosedUnitExceptOne,
}

/// One entry of the classical power-series table: the canonical term
///
/// ```text
/// u(k) = table_const · (−1)^k[alt] · base_const^k · x^(A·k + B) · Π (k+β)^p · Π ((αk+β)!)^e
/// ```
///
/// with `Σ_{k=k0}^{∞} u(k) = F(x)`.
struct SeriesEntry {
    name: &'static str,
    alternating: bool,
    base_const: Q,
    lin_pows: &'static [(i64, i64, i64)], // (β numer, β denom, p)
    facts: &'static [(i64, i64, i64)],    // (α, β, e)
    a: i64,
    b: i64,
    k0: i64,
    table_const: Q,
    domain: Domain,
    build: fn(&mut Arena, ExprId) -> ExprId,
}

fn series_table() -> Vec<SeriesEntry> {
    let one = Q::one;
    let half = || Q::new(BigInt::one(), BigInt::from(2));
    vec![
        SeriesEntry {
            name: "exp",
            alternating: false,
            base_const: one(),
            lin_pows: &[],
            facts: &[(1, 0, -1)],
            a: 1,
            b: 0,
            k0: 0,
            table_const: one(),
            domain: Domain::Everywhere,
            build: |a, x| a.exp(x),
        },
        SeriesEntry {
            name: "sin",
            alternating: true,
            base_const: one(),
            lin_pows: &[],
            facts: &[(2, 1, -1)],
            a: 2,
            b: 1,
            k0: 0,
            table_const: one(),
            domain: Domain::Everywhere,
            build: |a, x| a.sin(x),
        },
        SeriesEntry {
            name: "cos",
            alternating: true,
            base_const: one(),
            lin_pows: &[],
            facts: &[(2, 0, -1)],
            a: 2,
            b: 0,
            k0: 0,
            table_const: one(),
            domain: Domain::Everywhere,
            build: |a, x| a.cos(x),
        },
        SeriesEntry {
            name: "sinh",
            alternating: false,
            base_const: one(),
            lin_pows: &[],
            facts: &[(2, 1, -1)],
            a: 2,
            b: 1,
            k0: 0,
            table_const: one(),
            domain: Domain::Everywhere,
            build: |a, x| a.sinh(x),
        },
        SeriesEntry {
            name: "cosh",
            alternating: false,
            base_const: one(),
            lin_pows: &[],
            facts: &[(2, 0, -1)],
            a: 2,
            b: 0,
            k0: 0,
            table_const: one(),
            domain: Domain::Everywhere,
            build: |a, x| a.cosh(x),
        },
        SeriesEntry {
            name: "-ln(1-x)",
            alternating: false,
            base_const: one(),
            lin_pows: &[(0, 1, -1)],
            facts: &[],
            a: 1,
            b: 0,
            k0: 1,
            table_const: one(),
            domain: Domain::ClosedUnitExceptOne,
            build: neg_ln_one_minus,
        },
        SeriesEntry {
            name: "atan",
            alternating: true,
            base_const: one(),
            lin_pows: &[(1, 2, -1)],
            facts: &[],
            a: 2,
            b: 1,
            k0: 0,
            table_const: half(),
            domain: Domain::ClosedUnit,
            build: |a, x| a.atan(x),
        },
        SeriesEntry {
            name: "atanh",
            alternating: false,
            base_const: one(),
            lin_pows: &[(1, 2, -1)],
            facts: &[],
            a: 2,
            b: 1,
            k0: 0,
            table_const: half(),
            domain: Domain::OpenUnit,
            build: |a, x| a.atanh(x),
        },
        SeriesEntry {
            name: "1/(1-x)",
            alternating: false,
            base_const: one(),
            lin_pows: &[],
            facts: &[],
            a: 1,
            b: 0,
            k0: 0,
            table_const: one(),
            domain: Domain::OpenUnit,
            build: |a, x| {
                let one = a.one;
                let omx = a.sub(one, x);
                a.div(one, omx)
            },
        },
        // asin x = Σ (2k)!/(4^k (k!)² (2k+1)) x^(2k+1)
        SeriesEntry {
            name: "asin",
            alternating: false,
            base_const: Q::new(BigInt::one(), BigInt::from(4)),
            lin_pows: &[(1, 2, -1)],
            facts: &[(1, 0, -2), (2, 0, 1)],
            a: 2,
            b: 1,
            k0: 0,
            table_const: half(),
            domain: Domain::ClosedUnit,
            build: |a, x| a.asin(x),
        },
        SeriesEntry {
            name: "asinh",
            alternating: true,
            base_const: Q::new(BigInt::one(), BigInt::from(4)),
            lin_pows: &[(1, 2, -1)],
            facts: &[(1, 0, -2), (2, 0, 1)],
            a: 2,
            b: 1,
            k0: 0,
            table_const: half(),
            domain: Domain::ClosedUnit,
            build: |a, x| a.asinh(x),
        },
        // erf x = (2/√π) Σ (−1)^k x^(2k+1)/(k! (2k+1))
        SeriesEntry {
            name: "erf",
            alternating: true,
            base_const: one(),
            lin_pows: &[(1, 2, -1)],
            facts: &[(1, 0, -1)],
            a: 2,
            b: 1,
            k0: 0,
            table_const: half(),
            domain: Domain::Everywhere,
            build: |a, x| {
                let e = a.erf(x);
                let pi = a.pi;
                let sp = a.sqrt(pi);
                let two = a.int(2);
                let half_sqrt_pi = a.div(sp, two);
                a.mul(&[half_sqrt_pi, e])
            },
        },
        // 1/√(1 − x) = Σ C(2k, k) x^k/4^k (|x| < 1, and x = −1 where the
        // terms ~ (−1)^k/√(πk) converge).  `Σ C(2k, k)/8^k` was refused
        // (SymPy 1.14: `sqrt(2)`).
        SeriesEntry {
            name: "central binomial",
            alternating: false,
            base_const: Q::new(BigInt::one(), BigInt::from(4)),
            lin_pows: &[],
            facts: &[(1, 0, -2), (2, 0, 1)],
            a: 1,
            b: 0,
            k0: 0,
            table_const: one(),
            domain: Domain::OpenUnitOrMinusOne,
            build: |a, x| {
                let one = a.one;
                let omx = a.sub(one, x);
                let omx = eval::eval(a, omx);
                let s = a.sqrt(omx);
                let m1 = a.neg_one;
                a.pow(s, m1)
            },
        },
        // J₀(x) = Σ (−1)^k x^(2k)/(4^k (k!)²),  I₀(x) = Σ x^(2k)/(4^k (k!)²)
        SeriesEntry {
            name: "besselj0",
            alternating: true,
            base_const: Q::new(BigInt::one(), BigInt::from(4)),
            lin_pows: &[],
            facts: &[(1, 0, -2)],
            a: 2,
            b: 0,
            k0: 0,
            table_const: one(),
            domain: Domain::Everywhere,
            build: |a, x| {
                let z = a.zero;
                a.besselj(z, x)
            },
        },
        SeriesEntry {
            name: "besseli0",
            alternating: false,
            base_const: Q::new(BigInt::one(), BigInt::from(4)),
            lin_pows: &[],
            facts: &[(1, 0, -2)],
            a: 2,
            b: 0,
            k0: 0,
            table_const: one(),
            domain: Domain::Everywhere,
            build: |a, x| {
                let z = a.zero;
                a.besseli(z, x)
            },
        },
    ]
}

fn entry_lin_pows(e: &SeriesEntry) -> Vec<(Q, Q)> {
    e.lin_pows
        .iter()
        .map(|&(bn, bd, p)| (Q::new(BigInt::from(bn), BigInt::from(bd)), rat_i(p)))
        .collect()
}

fn entry_facts(e: &SeriesEntry) -> Vec<(Q, Q, i64)> {
    let mut v: Vec<(Q, Q, i64)> = e
        .facts
        .iter()
        .map(|&(a, b, ee)| (rat_i(a), rat_i(b), ee))
        .collect();
    v.sort_by_key(|a| (a.0.clone(), a.1.clone()));
    v
}

/// Does `x` lie in the entry's convergence domain?  `Unknown` = undecidable.
fn in_domain(arena: &mut Arena, x: ExprId, domain: Domain) -> Truth {
    if domain == Domain::Everywhere {
        return Truth::True;
    }
    if let Some(r) = const_value(arena, x) {
        let a = r.abs();
        let one = Q::one();
        return Truth::from_bool(match domain {
            Domain::Everywhere => true,
            Domain::OpenUnit => a < one,
            Domain::ClosedUnit => a <= one,
            Domain::OpenUnitOrMinusOne | Domain::ClosedUnitExceptOne => a < one || r == -one,
        });
    }
    // Non-rational constant: decide strictly inside / outside the unit disc;
    // on the circle only `−ln(1 − x)` is decided, for an `x` whose modulus
    // is exactly 1 (`Σ i^k/k = −ln(1 − i)` by Dirichlet's test was refused).
    let inside = abs_less_than_one(arena, x);
    if !inside.is_known()
        && domain == Domain::ClosedUnitExceptOne
        && on_unit_circle_not_one(arena, x)
    {
        return Truth::True;
    }
    inside
}

/// Recognise `Σ_{k=lo}^{∞} t(k)` against the classical power-series table.
fn power_series_infinite(
    arena: &mut Arena,
    shape: &TermShape,
    var: ExprId,
    lo: ExprId,
) -> Option<SumOutcome> {
    if !shape.binomials.is_empty() {
        return None;
    }
    let lo_i = as_i64(arena, lo)?;
    // A negative numeric base is an alternation: `(−2)^k = (−1)^k·2^k`, so
    // `Σ (−2)^k/(2k)! = cos(√2)` (it was refused: `cos` has `A = 2`, which
    // cannot absorb the sign into `x`; SymPy 1.14 gives `cos(sqrt(2))`).
    let (shape_alternating, numeric_base) = if shape.numeric_base.is_negative() {
        (!shape.alternating, -shape.numeric_base.clone())
    } else {
        (shape.alternating, shape.numeric_base.clone())
    };
    // Extra k^p factor → Euler operator ((x d/dx − B)/A)^p on F.
    let mut extra_power: i64 = 0;
    let mut lin = shape.lin_pows.clone();
    if let Some(pos) = lin
        .iter()
        .position(|(b, p)| b.is_zero() && p.is_integer() && p.is_positive())
    {
        let (_, p) = lin.remove(pos);
        extra_power = p.to_integer().to_i64()?;
        if extra_power > 6 {
            return None;
        }
    }
    let _ = var;
    for entry in series_table() {
        // Structural match of algebraic / factorial parts.
        if entry_lin_pows(&entry) != lin || entry_facts(&entry) != shape.facts {
            continue;
        }
        // Alternation: identical, or absorbed into x → −x when A is odd.
        let mut flip_x = false;
        if entry.alternating != shape_alternating {
            if entry.a % 2 == 1 {
                flip_x = true;
            } else {
                continue;
            }
        }
        // Geometric part: numeric_base · Π base^a = base_const · x^A  ⇒  x = (numeric_base/base_const · Π base^a)^(1/A)
        let ratio = &numeric_base / &entry.base_const;
        let a_rat = rat_i(entry.a);
        let mut x_factors = Vec::new();
        if !ratio.is_one() {
            if ratio.is_negative() && entry.a % 2 == 0 {
                continue;
            }
            let re = rat_expr(arena, ratio.clone());
            let inv_a = Q::one() / &a_rat;
            x_factors.push(pow_rat(arena, re, &inv_a));
        }
        let mut ok = true;
        for (base, a) in &shape.bases {
            let q = a / &a_rat;
            if !q.is_integer() {
                ok = false;
                break;
            }
            x_factors.push(pow_rat(arena, *base, &q));
        }
        if !ok {
            continue;
        }
        let x = mul_all(arena, &x_factors);
        let x = eval::eval(arena, x);
        let x = if flip_x {
            let nx = arena.neg(x);
            eval::eval(arena, nx)
        } else {
            x
        };
        // Constant adjustment: t(k) = C_body · u(k) / (table_const · x^B · (−1)^B[if flipped])
        let xb = pow_rat(arena, x, &rat_i(entry.b));
        let tc = rat_expr(arena, entry.table_const.clone());
        let mut denom_factors = vec![tc, xb];
        if flip_x && entry.b % 2 == 1 {
            denom_factors.push(arena.neg_one);
        }
        let denom = arena.mul(&denom_factors);
        let coeff = arena.div(shape.constant, denom);
        let coeff = eval::eval(arena, coeff);
        // Domain.
        let mut region = None;
        match in_domain(arena, x, entry.domain) {
            Truth::True => {}
            Truth::Unknown if symbolic_ratio(arena, x) => {
                region = Some(domain_condition(arena, x, &entry, extra_power))
            }
            Truth::False => {
                let sign = if !shape_alternating && const_sign(arena, x) == SignSet::POSITIVE {
                    const_sign(arena, coeff)
                } else {
                    SignSet::UNKNOWN
                };
                return Some(SumOutcome::Divergent(infinity_of_sign(arena, sign)));
            }
            Truth::Unknown => return Some(SumOutcome::Unevaluated),
        }
        if lo_i < entry.k0 {
            return None;
        }
        tracing::debug!("summation: power-series table hit `{}`", entry.name);
        let f = if extra_power > 0 {
            // Apply ((x d/dx − B)/A)^extra_power on a symbolic placeholder,
            // then substitute the actual argument.
            let xs = arena.symbol("_x");
            let mut g = (entry.build)(arena, xs);
            for _ in 0..extra_power {
                let d = crate::transforms::diff::diff(arena, g, xs);
                let xd = arena.mul(&[xs, d]);
                let be = arena.int(entry.b);
                let bg = arena.mul(&[be, g]);
                let num = arena.sub(xd, bg);
                let ae = arena.int(entry.a);
                g = arena.div(num, ae);
                g = eval::eval(arena, g);
            }
            let at_x = subs::subs(arena, g, xs, x);
            eval::eval(arena, at_x)
        } else {
            (entry.build)(arena, x)
        };
        // Subtract the skipped leading terms u(k0..lo−1) — build them from
        // the canonical term via the entry's structure: u(k) = t(k)/coeff.
        let mut skipped = Vec::new();
        for k in entry.k0..lo_i {
            let ke = arena.int(k);
            // u(k) = table_const · (−1)^k · base_const^k · x^(Ak+B) · Π(k+β)^p · Π((αk+β)!)^e · k^extra
            let mut fs = vec![tc];
            if entry.alternating && k % 2 != 0 {
                fs.push(arena.neg_one);
            }
            if !entry.base_const.is_one() {
                fs.push(rat_expr(arena, rat_pow_i(&entry.base_const, k)));
            }
            fs.push(pow_rat(arena, x, &rat_i(entry.a * k + entry.b)));
            for (beta, p) in entry_lin_pows(&entry) {
                let kb = rat_i(k) + beta;
                if kb.is_zero() && p.is_negative() {
                    return None;
                }
                fs.push(rat_expr(arena, rat_pow_i(&kb, p.to_integer().to_i64()?)));
            }
            for (al, be, e) in entry_facts(&entry) {
                let arg = (al * rat_i(k) + be).to_integer().to_i64()?;
                if arg < 0 {
                    return None;
                }
                let fv = Q::from_integer(factorial(arg as u64));
                fs.push(rat_expr(arena, rat_pow_i(&fv, e)));
            }
            if extra_power > 0 {
                fs.push(pow_rat(arena, ke, &rat_i(extra_power)));
            }
            skipped.push(arena.mul(&fs));
        }
        let mut total_terms = vec![f];
        for s in skipped {
            total_terms.push(arena.neg(s));
        }
        let inner = add_all(arena, &total_terms);
        let total = arena.mul(&[coeff, inner]);
        let total = eval::eval(arena, total);
        return Some(closed_or_conditional(total, region));
    }
    None
}

/// The convergence region of a table series in `x` as a condition: the
/// entry's [`Domain`] (`atan`'s closed disc without its poles `x = ±i`);
/// the open disc once an extra factor `kᵖ` has been applied, which can
/// break convergence on the circle.
fn domain_condition(arena: &mut Arena, x: ExprId, entry: &SeriesEntry, extra_power: i64) -> ExprId {
    if extra_power > 0 {
        return open_unit_disc(arena, x);
    }
    match entry.domain {
        Domain::Everywhere => arena.bool_true,
        Domain::OpenUnit => open_unit_disc(arena, x),
        Domain::ClosedUnit if entry.name == "atan" => {
            let disc = closed_unit_disc(arena, x);
            let two = arena.int(2);
            let x2 = arena.pow(x, two);
            let m1 = arena.neg_one;
            let off_poles = arena.ne_(x2, m1);
            arena.and(&[disc, off_poles])
        }
        Domain::ClosedUnit => closed_unit_disc(arena, x),
        Domain::OpenUnitOrMinusOne => {
            let disc = open_unit_disc(arena, x);
            let m1 = arena.neg_one;
            let at_minus_one = arena.eq_(x, m1);
            arena.or(&[disc, at_minus_one])
        }
        Domain::ClosedUnitExceptOne => closed_unit_disc_except_one(arena, x),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Products
// ═══════════════════════════════════════════════════════════════════════════

/// Evaluate `Π_{var=lower}^{upper} body` symbolically.
pub(crate) fn product(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
) -> SumOutcome {
    if !matches!(arena.node(var), ExprNode::Symbol(_)) {
        return SumOutcome::Unevaluated;
    }
    match (classify_bound(arena, lower), classify_bound(arena, upper)) {
        (Extended::Finite(lo), Extended::Finite(hi)) => finite_product(arena, body, var, lo, hi),
        (Extended::Finite(lo), Extended::PosInf) => infinite_product(arena, body, var, lo),
        _ => SumOutcome::Unevaluated,
    }
}

/// `Π_{k=lo}^{hi} body` for finite limits.  Concrete limits are multiplied
/// out (Karr's convention for `hi < lo − 1`: the reciprocal of the product
/// over `[hi + 1, lo − 1]`, D13); otherwise [`product_closed`], whose
/// closed form is returned where it holds for every `hi` the assumptions
/// allow, and under the condition `hi ≥ h₀` where they do not decide it
/// ([`closed_where_holds`]).
fn finite_product(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> SumOutcome {
    if let (Some(a), Some(b)) = (as_i64(arena, lo), as_i64(arena, hi)) {
        if b < a {
            // `b + 1` and `a − 1` stay in range: `b < a`.
            if b + 1 == a {
                return SumOutcome::Closed(arena.one);
            }
            let lo2 = arena.int(b + 1);
            let hi2 = arena.int(a - 1);
            return match finite_product(arena, body, var, lo2, hi2) {
                SumOutcome::Closed(v) => {
                    let m1 = arena.neg_one;
                    let r = arena.pow(v, m1);
                    SumOutcome::Closed(eval::eval(arena, r))
                }
                _ => SumOutcome::Unevaluated,
            };
        }
        if let Some(v) = enumerate_product(arena, body, var, a, b) {
            return SumOutcome::Closed(v);
        }
    }
    let Some(found) = product_closed(arena, body, var, lo, hi, true) else {
        return SumOutcome::Unevaluated;
    };
    let n = gamma_ratio_normalize(arena, found.value);
    let n = gamma_to_factorial(arena, n);
    let n = flatten_nested_pows(arena, n);
    let value = eval::eval(arena, n);
    let holds = defined_above(arena, body, var, lo, found.holds);
    let found = FiniteClosed {
        value,
        holds,
        lower: found.lower,
    };
    closed_where_holds(arena, found, lo, hi)
}

/// `holds` without the thresholds `hi ≥ h` that only exclude upper limits
/// where the product is undefined: a factor `f(k₀) = 0` or undefined at an
/// integer `k₀ < lo` is in Karr's reciprocal range `[hi + 1, lo − 1]` for
/// every `hi < k₀`, so a threshold `h ≤ k₀` excludes nothing that has a
/// value (`Π_{k=1}^{n} (−k·√(k + 5/2))` holds for every `n` where it is
/// defined: the factor at `k = 0` is 0).
fn defined_above(arena: &mut Arena, body: ExprId, var: ExprId, lo: ExprId, holds: Holds) -> Holds {
    let Holds::From(list) = holds else {
        return holds;
    };
    let (Some(lo_i), Some(least)) = (
        as_i64(arena, lo),
        list.iter().filter_map(|&h| as_i64(arena, h)).min(),
    ) else {
        return Holds::From(list);
    };
    let mut cut = None;
    let mut k = lo_i;
    while k > least {
        k -= 1;
        let ke = arena.int(k);
        let v = subs::subs(arena, body, var, ke);
        let v = eval::eval(arena, v);
        if !is_finite_value(arena, v) || as_rat(arena, v).is_some_and(|r| r.is_zero()) {
            cut = Some(k);
            break;
        }
    }
    let Some(cut) = cut else {
        return Holds::From(list);
    };
    let kept: Vec<ExprId> = list
        .into_iter()
        .filter(|&h| !as_i64(arena, h).is_some_and(|h| h <= cut))
        .collect();
    if kept.is_empty() {
        Holds::Everywhere
    } else {
        Holds::From(kept)
    }
}

fn arena_neg_one(arena: &Arena) -> ExprId {
    arena.neg_one
}

/// Rewrite `(b^p)^q` factors as `b^(pq)` where that is the same number, so
/// that same-base powers (e.g. `√π · (√π)⁻¹`) cancel in the canonical `Mul`.
fn flatten_nested_pows(arena: &mut Arena, expr: ExprId) -> ExprId {
    let factors = mul_factors(arena, expr);
    let mut out: Vec<ExprId> = Vec::with_capacity(factors.len());
    // Numeric-base powers with symbolic exponents, grouped by base: (base, [exps]).
    let mut numeric_pows: Vec<(ExprId, Vec<ExprId>)> = Vec::new();
    let mut changed = false;
    for f in factors {
        if let ExprNode::Pow(base, exp) = arena.node(f).clone() {
            // (b^p)^q → b^(pq) when q is an integer (always valid), for a
            // rational p in (−1, 1] and for a rational p and b ≥ 0.
            if let ExprNode::Pow(b2, e2) = arena.node(base).clone()
                && let Some(q) = as_rat(arena, exp)
                && (q.is_integer()
                    || as_rat(arena, e2).is_some_and(|p| {
                        (p > -Q::one() && p <= Q::one()) || const_nonnegative(arena, b2)
                    }))
            {
                let qe = rat_expr(arena, q);
                let pq = arena.mul(&[e2, qe]);
                let pq = eval::eval(arena, pq);
                let flat = arena.pow(b2, pq);
                // Re-classify the flattened factor (it may now be a numeric-base power).
                if let ExprNode::Pow(nb, ne) = arena.node(flat).clone()
                    && arena.as_num(nb).is_some()
                    && arena.as_num(ne).is_none()
                {
                    let (nb, ne) = unit_fraction_base(arena, nb, ne);
                    if let Some(slot) = numeric_pows.iter_mut().find(|(b, _)| *b == nb) {
                        slot.1.push(ne);
                    } else {
                        numeric_pows.push((nb, vec![ne]));
                    }
                } else {
                    out.push(flat);
                }
                changed = true;
                continue;
            }
            if arena.as_num(base).is_some() && arena.as_num(exp).is_none() {
                let (nb, ne) = unit_fraction_base(arena, base, exp);
                changed |= nb != base;
                if let Some(slot) = numeric_pows.iter_mut().find(|(b, _)| *b == nb) {
                    slot.1.push(ne);
                    changed = true;
                } else {
                    numeric_pows.push((nb, vec![ne]));
                }
                continue;
            }
        }
        out.push(f);
    }
    for (base, exps) in numeric_pows {
        let e = add_all(arena, &exps);
        let e = eval::eval(arena, e);
        out.push(arena.pow(base, e));
    }
    if changed {
        let r = mul_all(arena, &out);
        eval::eval(arena, r)
    } else {
        expr
    }
}

/// `(1/q)^e` as `q^(−e)` for an integer `q ≥ 2` (an identity of principal
/// powers of a positive base), so that it meets the other powers of `q`
/// (`(1/2)ⁿ·2ⁿ` was left in `Π (2k − 1)/(2k)`); other bases unchanged.
fn unit_fraction_base(arena: &mut Arena, base: ExprId, exp: ExprId) -> (ExprId, ExprId) {
    match as_rat(arena, base) {
        Some(r) if r.numer().is_one() && *r.denom() > BigInt::one() => {
            let q = rat_expr(arena, Q::from_integer(r.denom().clone()));
            let neg = arena.neg(exp);
            (q, eval::eval(arena, neg))
        }
        _ => (base, exp),
    }
}

/// The closed form of `Σ_{k=lo}^{hi} f(k)` in the exponent of `Π b^{f(k)}`,
/// with the limits where it holds; `None` for a sum without one (or an
/// infinite sum with a condition).
fn exponent_sum(
    arena: &mut Arena,
    f: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Option<FiniteClosed> {
    let found = match summation(arena, f, var, lo, hi) {
        SumOutcome::Closed(s) => FiniteClosed::everywhere(s),
        // (The conditions are kept apart: they join those of other factors.)
        SumOutcome::Conditional { value, .. }
            if matches!(classify_bound(arena, hi), Extended::Finite(_)) =>
        {
            let f = with_integer_index(arena, f, var);
            let found = finite_closed(arena, f, var, lo, hi)?;
            FiniteClosed { value, ..found }
        }
        _ => return None,
    };
    (!walk::has_unevaluated(arena, found.value)).then_some(found)
}

/// `finite`: the product is the finite one up to a symbolic `hi` (not the
/// partial product of an infinite one, whose limit needs the Gamma form);
/// a linear factor that vanishes at an integer `k₀ ≥ lo` is then the
/// rising factorial `(lo + β/α)_{count}` (see [`rational_product`]).
///
/// With the upper limits where the closed form holds, a reversed range read
/// with Karr's convention (D13): the Gamma ratios, rising factorials and
/// `b^{Σ f(k)}` hold everywhere (`Γ(x + 1) = x·Γ(x)` and `(x)₋ₘ =
/// 1/((x − 1)⋯(x − m))` are Karr's reciprocals); a non-integer power
/// holds as far below `lo` as its factors keep the sign the principal
/// powers need ([`sign_run_below`]).
fn product_closed(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
    finite: bool,
) -> Option<FiniteClosed> {
    if !depends_on(arena, body, var) {
        let n = range_count(arena, lo, hi);
        return Some(FiniteClosed::everywhere(arena.pow(body, n)));
    }
    match arena.node(body).clone() {
        ExprNode::Mul(ref factors) => {
            let factors: Vec<ExprId> = factors.to_vec();
            let mut parts = Vec::new();
            let mut holds = Holds::Everywhere;
            let mut lower = Lower::default();
            let mut several = false;
            for f in factors {
                let found = product_closed(arena, f, var, lo, hi, finite)?;
                parts.push(found.value);
                holds = holds.and(found.holds, arena);
                several |= lower.from.is_some() && found.lower.from.is_some();
                lower = lower.and(found.lower);
            }
            // The factors of a rational function are looked at together: in
            // `(k + 1)/k` the `Γ` cancel.
            if several {
                if let Some(whole) = rational_product(arena, body, var, lo, hi, finite) {
                    lower = whole.lower;
                } else if let Some(f) = &mut lower.from {
                    f.keep = true;
                }
            }
            Some(FiniteClosed {
                value: arena.mul(&parts),
                holds,
                lower,
            })
        }
        ExprNode::Neg(inner) => {
            let m1 = arena.neg_one;
            let n = range_count(arena, lo, hi);
            let s = arena.pow(m1, n);
            let p = product_closed(arena, inner, var, lo, hi, finite)?;
            Some(FiniteClosed {
                value: arena.mul(&[s, p.value]),
                holds: p.holds,
                lower: p.lower,
            })
        }
        ExprNode::Pow(base, exp) if !depends_on(arena, exp, var) => {
            // `Π f(k)^e = (Π f(k))^e` for an integer `e`; for another `e` only
            // when the principal powers multiply, as they do for positive
            // `f(k)` (nonnegative for `e > 0`).  `Π_{k=1}^{n} √(k − 3)` came
            // out `√(rising_factorial(−2, n))`, `√2` at `n = 2` where the
            // product is `√(−2)·√(−1) = −√2` (SymPy 1.14 has the same flaw).
            let integer_exp = as_rat(arena, exp).is_some_and(|q| q.is_integer());
            if !integer_exp {
                let allow_zero = as_rat(arena, exp).is_some_and(|q| q.is_positive());
                if !positive_on_range(arena, base, var, lo, allow_zero) {
                    // A negative `f(k)`: `f^e = (−1)^e·(−f)^e` (principal
                    // powers), so `Π √(−k) = i^n·√(n!)` (SymPy 1.14 gives
                    // `sqrt((-1)**n*factorial(n))`, which is √2 at n = 2; the
                    // product is −√2).
                    let neg = arena.neg(base);
                    let neg = eval::eval(arena, neg);
                    if !positive_on_range(arena, neg, var, lo, false) {
                        return None;
                    }
                    let p = product_closed(arena, neg, var, lo, hi, finite)?;
                    let m1 = arena.neg_one;
                    let unit = arena.pow(m1, exp);
                    let unit = eval::eval(arena, unit);
                    let count = range_count(arena, lo, hi);
                    let phase = arena.pow(unit, count);
                    let pe = arena.pow(p.value, exp);
                    let below = sign_run_below(arena, neg, var, lo, finite);
                    return Some(FiniteClosed {
                        value: arena.mul(&[phase, pe]),
                        holds: p.holds.and(below, arena),
                        lower: p.lower,
                    });
                }
                let p = product_closed(arena, base, var, lo, hi, finite)?;
                let value = gamma_ratio_normalize(arena, p.value);
                let below = sign_run_below(arena, base, var, lo, finite);
                return Some(FiniteClosed {
                    value: arena.pow(value, exp),
                    holds: p.holds.and(below, arena),
                    lower: p.lower,
                });
            }
            let p = product_closed(arena, base, var, lo, hi, finite)?;
            // The Gamma ratios cancel inside the power too (the final
            // normalisation sees only the top-level factors).
            let value = gamma_ratio_normalize(arena, p.value);
            Some(FiniteClosed {
                value: arena.pow(value, exp),
                holds: p.holds,
                lower: p.lower,
            })
        }
        // `Π b^{f(k)} = b^{Σ f(k)}` and `Π e^{f(k)} = e^{Σ f(k)}` for every
        // integer `hi` where the sum's closed form holds (`b^x·b^y = b^{x+y}`
        // for principal powers of a fixed base), and the sum's closed form
        // holds for every `hi` the assumptions allow.
        ExprNode::Pow(base, exp) if !depends_on(arena, base, var) => {
            let mut found = exponent_sum(arena, exp, var, lo, hi)?;
            found.value = arena.pow(base, found.value);
            Some(found)
        }
        ExprNode::Exp(arg) => {
            let mut found = exponent_sum(arena, arg, var, lo, hi)?;
            found.value = arena.exp(found.value);
            Some(found)
        }
        _ => rational_product(arena, body, var, lo, hi, finite)
            .or_else(|| linear_symbolic_product(arena, body, var, lo, hi, finite)),
    }
}

/// Most integers below the lower limit at which [`sign_run_below`] reads
/// the sign of a factor.
const MAX_SIGN_SCAN: i64 = 64;

/// Where `(Π_{k=lo}^{hi} f(k))^e = Π_{k=lo}^{hi} f(k)^e` holds below the
/// lower limit, for a non-integer `e` and an `f` positive on `k ≥ lo` (the
/// principal powers multiply there).  Karr's reversed product `1/Π_{k=hi+1}^{lo−1}`
/// keeps the identity while the factors `f(hi + 1), …, f(lo − 1)` stay
/// positive; at the first `k₀ < lo` where `f(k₀) < 0` the two sides differ
/// by `e^{±2πie} ≠ 1` (`hi = k₀ − 1`), so the identity holds for `hi ≥
/// k₀`.  A factor 0 or undefined at `k₀` makes the reversed product
/// undefined for every `hi < k₀`: it holds wherever the product is
/// defined.  `f(k)` is read exactly at `k = lo − 1, lo − 2, …`; below the
/// real zeros and poles of a rational `f` its sign no longer changes.  A
/// sign the scan cannot decide (a parameter) gives the sufficient `hi ≥ k₀`.
/// (`Π_{k=1}^{n} √(k + 5/2)` holds for `n ≥ −3`: at `n = −4` the factor
/// `√(−1/2)` makes the two sides differ by their sign.)
fn sign_run_below(arena: &mut Arena, f: ExprId, var: ExprId, lo: ExprId, finite: bool) -> Holds {
    if !finite {
        return Holds::Everywhere;
    }
    let one = arena.one;
    let Some(lo_i) = as_i64(arena, lo) else {
        let lo_m1 = arena.sub(lo, one);
        return Holds::at_least(eval::eval(arena, lo_m1));
    };
    // Below `−B` (`B` a root bound of a rational `f`) the sign is constant.
    let floor = rational_root_bound(arena, f, var).and_then(|b| b.checked_neg());
    for step in 1..=MAX_SIGN_SCAN {
        let Some(k) = lo_i.checked_sub(step) else {
            break;
        };
        let ke = arena.int(k);
        let v = subs::subs(arena, f, var, ke);
        let v = eval::eval(arena, v);
        if !is_finite_value(arena, v) || as_rat(arena, v).is_some_and(|r| r.is_zero()) {
            return Holds::Everywhere;
        }
        if const_sign(arena, v) != SignSet::POSITIVE {
            return Holds::at_least(ke);
        }
        if floor.is_some_and(|b| k < b) {
            return Holds::Everywhere;
        }
    }
    let last = lo_i.saturating_sub(MAX_SIGN_SCAN + 1);
    Holds::at_least(arena.int(last))
}

/// A bound `B` with every real zero and pole of the rational function `f`
/// (rational coefficients) in `(−B, B)` (Cauchy's bound), or `None`.
fn rational_root_bound(arena: &mut Arena, f: ExprId, var: ExprId) -> Option<i64> {
    let combined = combine_fractions(arena, f);
    let (n, d) = polybridge::as_numer_denom(arena, combined);
    let mut bound = 1i64;
    for p in [n, d] {
        let p = polybridge::expr_to_poly(arena, p, var)?;
        let deg = p.degree()?;
        if deg == 0 {
            continue;
        }
        let lc = p.leading_coeff()?;
        let b = p.coeffs()[..deg]
            .iter()
            .map(|c| (c / lc).abs())
            .fold(Q::zero(), |m, r| if r > m { r } else { m })
            + Q::one();
        bound = bound.max(b.ceil().to_integer().to_i64()?.checked_add(1)?);
    }
    Some(bound)
}

/// Is `f(k)` positive (nonnegative with `allow_zero`) for every integer
/// `k ≥ lo`?  `false` when not certain.
///
/// A rational function with rational coefficients and a rational `lo` is
/// decided exactly (no real zero or pole of numerator and denominator in
/// `(lo, ∞)`, positive at `lo`, or just after it with `allow_zero`);
/// anything else by the assumption system on `f(lo + j)` for a fresh
/// nonnegative integer `j`.
fn positive_on_range(
    arena: &mut Arena,
    f: ExprId,
    var: ExprId,
    lo: ExprId,
    allow_zero: bool,
) -> bool {
    use crate::base::assumptions::{AssumptionCache, Props};
    if let Some(lo_q) = as_rat(arena, lo) {
        let combined = combine_fractions(arena, f);
        let (n, d) = polybridge::as_numer_denom(arena, combined);
        if let (Some(np), Some(dp)) = (
            polybridge::expr_to_poly(arena, n, var),
            polybridge::expr_to_poly(arena, d, var),
        ) {
            return rational_positive_from(&np, &dp, &lo_q, allow_zero);
        }
    }
    let j = range_offset_symbol(arena, &[f, lo]);
    let k = arena.add(&[lo, j]);
    let shifted = subs::subs(arena, f, var, k);
    let shifted = eval::eval(arena, shifted);
    let shifted = combine_fractions(arena, shifted);
    let prop = if allow_zero {
        Props::NONNEGATIVE
    } else {
        Props::POSITIVE
    };
    Truth::from(AssumptionCache::new().query(arena, shifted, prop)).is_true()
}

/// `N(x)/D(x) > 0` (`≥ 0` with `allow_zero`) for every real `x ≥ lo`:
/// neither has a real root in `(lo, ∞)`, `D(lo) ≠ 0`, and the quotient is
/// positive at `lo` (with `allow_zero`: `N(lo) = 0` allowed, the sign then
/// read at `lo + 1`).
fn rational_positive_from(np: &Poly, dp: &Poly, lo: &Q, allow_zero: bool) -> bool {
    use crate::poly::sturm::SturmChain;
    let no_root_after = |p: &Poly| -> bool {
        let Some(deg) = p.degree() else {
            return false;
        };
        if deg == 0 {
            return true;
        }
        let Some(lc) = p.leading_coeff() else {
            return false;
        };
        // Cauchy bound: every root has modulus below 1 + max|aᵢ/aₙ|.
        let bound = p.coeffs()[..deg]
            .iter()
            .map(|c| (c / lc).abs())
            .fold(Q::zero(), |m, r| if r > m { r } else { m })
            + rat_i(2);
        bound <= *lo || SturmChain::new(p).count_roots_in(lo, &bound) == 0
    };
    if np.is_zero() || dp.eval(lo).is_zero() || !no_root_after(np) || !no_root_after(dp) {
        return false;
    }
    let at_lo = np.eval(lo) / dp.eval(lo);
    if at_lo.is_positive() {
        return true;
    }
    if allow_zero && at_lo.is_zero() {
        let next = lo + Q::one();
        let d_next = dp.eval(&next);
        return !d_next.is_zero() && (np.eval(&next) / d_next).is_positive();
    }
    false
}

/// A fresh symbol `_j`, `_j_1`, … declared a nonnegative integer (the
/// offset `k = lo + j` of a summation index); one with other assumptions,
/// or occurring in `avoid`, is skipped.
fn range_offset_symbol(arena: &mut Arena, avoid: &[ExprId]) -> ExprId {
    use crate::base::assumptions::{Assumption, Assumptions};
    let mut declared = Assumptions::default()
        .with(Assumption::Integer)
        .with(Assumption::NonNegative);
    declared.normalize_declared();
    let mut i = 0usize;
    loop {
        let name = if i == 0 {
            "_j".to_owned()
        } else {
            format!("_j_{i}")
        };
        i += 1;
        match arena.symbols.get(&name) {
            None => {
                let s = arena.symbol(&name);
                if let ExprNode::Symbol(sid) = *arena.node(s) {
                    arena.set_symbol_assumptions(sid, declared);
                }
                return s;
            }
            Some(sid) if arena.symbol_assumptions(sid) == declared => {
                let s = arena.intern(ExprNode::Symbol(sid));
                if !avoid.iter().any(|&e| walk::contains(arena, e, s)) {
                    return s;
                }
            }
            Some(_) => {}
        }
    }
}

/// `Π_{k=lo}^{hi} (k + s)` as `Γ(hi + 1 + s)/Γ(lo + s)`, or — for a finite
/// product whose first factor `lo + s` is an integer `≤ 0` — as the rising
/// factorial `(lo + s)_{count}`.  The Gamma ratio has a pole in its
/// denominator there and folded to `0` for every `hi`: before 0.31
/// `Π_{k=0}^{n} (k − 2)` was `0`, where it is `−2` at `n = 0` and `2` at
/// `n = 1` (SymPy: `RisingFactorial(-2, n + 1)`), and `Π_{k=1}^{n}(1 − 1/k²)`
/// was `0` at the empty `n = 0`.  The rising factorial is `0` exactly when
/// the range reaches the zero (a pole, `zoo`, for a denominator factor).
fn shifted_factorial_ratio(
    arena: &mut Arena,
    lo: ExprId,
    hi: ExprId,
    shift: ExprId,
    e: &Q,
    finite: bool,
) -> Vec<ExprId> {
    let bot_arg = arena.add(&[lo, shift]);
    let bot_arg = eval::eval(arena, bot_arg);
    // A non-positive bottom argument: the rising factorial (SymPy's form).
    // For an integer one Γ has a pole there; for a non-integer one
    // Γ(hi + 1 + shift) became factorials with removable poles in range
    // (`Π_{k=−1}^{n} (k − 1/2)` was `nan` at `n = −1`, where it is `−3/2`).
    if finite
        && let Some(b) = as_rat(arena, bot_arg)
        && !b.is_positive()
    {
        let count = range_count(arena, lo, hi);
        let rf = arena.rising_factorial(bot_arg, count);
        return vec![pow_rat(arena, rf, e)];
    }
    let one = arena.one;
    let hi1 = arena.add(&[hi, one]);
    let top_arg = arena.add(&[hi1, shift]);
    let top = arena.gamma(top_arg);
    let bot = arena.gamma(bot_arg);
    vec![pow_rat(arena, top, e), pow_rat(arena, bot, &(-e.clone()))]
}

/// `Π_{k=lo}^{hi} (αk + β)` with rational `α ≠ 0` and a `k`-free (possibly
/// symbolic) `β`: `α^count · Γ(hi + 1 + β/α) / Γ(lo + β/α)`.
fn linear_symbolic_product(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
    finite: bool,
) -> Option<FiniteClosed> {
    let terms = sym_poly_in(arena, body, var)?;
    let alpha_e = terms.iter().find(|(p, _)| *p == 1).map(|(_, c)| *c)?;
    if terms.iter().any(|(p, _)| *p > 1) {
        return None;
    }
    let alpha = as_rat(arena, alpha_e)?;
    if alpha.is_zero() {
        return None;
    }
    let beta = terms
        .iter()
        .find(|(p, _)| *p == 0)
        .map(|(_, c)| *c)
        .unwrap_or(arena.zero);
    let count = range_count(arena, lo, hi);
    let mut factors = Vec::new();
    if !alpha.is_one() {
        factors.push(arena.pow(alpha_e, count));
    }
    let inv_alpha = rat_expr(arena, Q::one() / &alpha);
    let shift = arena.mul(&[beta, inv_alpha]);
    factors.extend(shifted_factorial_ratio(
        arena,
        lo,
        hi,
        shift,
        &Q::one(),
        finite,
    ));
    Some(FiniteClosed {
        value: arena.mul(&factors),
        holds: Holds::Everywhere,
        lower: if as_rat(arena, lo).is_some() && as_rat(arena, shift).is_some()
            || cancels_to_a_polynomial(arena, lo, hi)
        {
            Lower::default()
        } else {
            shifted_lower(arena, lo, hi, shift)
        },
    })
}

/// Is `hi − lo` a number `d ≥ 0` for which `Γ(hi + 1 + s)/Γ(lo + s)` is written
/// as the product of its `d + 1` factors ([`gamma_ratio_normalize`]), which is
/// right for every value of the symbols?
fn cancels_to_a_polynomial(arena: &mut Arena, lo: ExprId, hi: ExprId) -> bool {
    let d = arena.sub(hi, lo);
    eval_rat(arena, d).is_some_and(|d| {
        d.is_integer() && !d.is_negative() && d < Q::from_integer(MAX_GAMMA_SHIFT.into())
    })
}

/// `Π_{k=lo}^{hi} N(k)/D(k)` for rational functions whose numerator and
/// denominator factor into linear factors over ℚ.
fn rational_product(
    arena: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
    finite: bool,
) -> Option<FiniteClosed> {
    let body = combine_fractions(arena, body);
    let (n, d) = polybridge::as_numer_denom(arena, body);
    let np = polybridge::expr_to_poly(arena, n, var)?;
    let dp = polybridge::expr_to_poly(arena, d, var)?;
    if np.is_zero() || dp.is_zero() {
        return None;
    }
    let count = range_count(arena, lo, hi);
    let mut factors = Vec::new();
    // The contents and leading coefficients make one rational base, so that
    // `Π (k − 1/2)` (content 1/2, factor `2k − 1`) has no `(1/2)ⁿ·2ⁿ`.
    let mut scale = Q::one();
    let mut shifts: Vec<(i64, i64)> = Vec::new();
    for (poly, sign) in [(np, 1i64), (dp, -1i64)] {
        let (content, irreducibles) = poly.factor_over_z();
        if content.is_zero() {
            return None;
        }
        scale *= rat_pow_i(&content, sign);
        for (fac, mult) in irreducibles {
            if fac.degree() != Some(1) {
                return None;
            }
            let alpha = fac.coeff(1);
            let beta = fac.coeff(0);
            let m = sign.checked_mul(i64::from(mult))?;
            let e = rat_i(m);
            // Π (αk+β) = α^count · Γ(hi + 1 + β/α) / Γ(lo + β/α)
            scale *= rat_pow_i(&alpha, m);
            let offset = &beta / &alpha;
            if offset.is_integer() {
                let b = offset.to_integer().to_i64()?;
                if !is_limit_point(b) {
                    return None;
                }
                shifts.push((b, m));
            }
            let shift = rat_expr(arena, offset);
            factors.extend(shifted_factorial_ratio(arena, lo, hi, shift, &e, finite));
        }
    }
    if !scale.is_one() {
        let se = rat_expr(arena, scale);
        factors.push(arena.pow(se, count));
    }
    Some(FiniteClosed {
        value: arena.mul(&factors),
        holds: Holds::Everywhere,
        // (A numeric `lo` at or below a root gives a rising factorial, right
        // for every `hi`: [`shifted_factorial_ratio`].)
        lower: if as_rat(arena, lo).is_some() {
            Lower::default()
        } else {
            product_lower(&shifts)?
        },
    })
}

/// Where `Π (k + β_i)^{e_i} = Π (Γ(hi + 1 + β_i)/Γ(lo + β_i))^{e_i}` (integers
/// `β_i`, as `(β_i, e_i)`) holds for a symbolic lower limit.  At `lo ≤ −β_i`
/// and `hi < −β_i` both `Γ` are at a pole although the product is a number
/// (`Π_{k=m}^{n} k = n!/Γ(m)` was 0 at `m = n = −6`, where it is −6, and
/// `zoo` or `nan` elsewhere); a range that reaches from below `−β_i` to `−β_i`
/// or above has the factor 0 (or `1/0`), as the form has.  With `Σ e_i = 0`
/// the `Γ` cancel to a rational function of `lo`, with zeros and poles in `1 −
/// β_max ..= −β_min` only.
fn product_lower(shifts: &[(i64, i64)]) -> Option<Lower> {
    let least = shifts.iter().map(|&(b, _)| b).min();
    let most = shifts.iter().map(|&(b, _)| b).max();
    let (Some(least), Some(most)) = (least, most) else {
        return Some(Lower::default());
    };
    let mut total = 0i64;
    for &(_, e) in shifts {
        total = total.checked_add(e)?;
    }
    if total == 0 && most - least <= MAX_GAMMA_SHIFT {
        return Some(Lower {
            outside: (most > least).then_some((1 - most, -least)),
            ..Lower::default()
        });
    }
    let mut lower = Lower::from(1 - least, true);
    if let Some(f) = &mut lower.from {
        f.keep = most > least;
    }
    Some(lower)
}

/// Cancel integer-shifted Gamma functions in a product:
/// `Γ(X + d) = Γ(X)·X(X+1)…(X+d−1)`, grouping arguments that differ by an
/// integer.  Anything that is not a Gamma factor is left untouched.
pub(crate) fn gamma_ratio_normalize(arena: &mut Arena, expr: ExprId) -> ExprId {
    let expr = eval::eval(arena, expr);
    let factors = mul_factors(arena, expr);
    // (arg, exponent) for Gamma factors; others pass through.
    let mut gammas: Vec<(ExprId, Q)> = Vec::new();
    let mut others: Vec<ExprId> = Vec::new();
    for f in factors {
        match arena.node(f).clone() {
            ExprNode::Gamma(arg) => gammas.push((arg, Q::one())),
            ExprNode::Pow(base, exp) => {
                if let (ExprNode::Gamma(arg), Some(e)) =
                    (arena.node(base).clone(), as_rat(arena, exp))
                {
                    gammas.push((arg, e));
                } else {
                    others.push(f);
                }
            }
            _ => others.push(f),
        }
    }
    if gammas.len() < 2 {
        return expr;
    }
    // Group by integer difference of arguments.
    let mut groups: Vec<Vec<(ExprId, Q, i64)>> = Vec::new(); // (arg, exp, offset from group ref)
    'outer: for (arg, e) in gammas {
        for g in groups.iter_mut() {
            let (ref_arg, _, _) = g[0];
            let diff = arena.sub(arg, ref_arg);
            if let Some(d) = eval_rat(arena, diff)
                && d.is_integer()
                && let Some(di) = d.to_integer().to_i64()
                && di.abs() <= MAX_GAMMA_SHIFT
            {
                g.push((arg, e, di));
                continue 'outer;
            }
        }
        groups.push(vec![(arg, e, 0)]);
    }
    let mut out = others;
    for g in groups {
        if g.len() == 1 {
            let (arg, e, _) = g[0].clone();
            let ga = arena.gamma(arg);
            out.push(pow_rat(arena, ga, &e));
            continue;
        }
        let min_off = g.iter().map(|(_, _, d)| *d).min().unwrap_or(0);
        let (ref_arg, _, _) = g[0];
        // X = ref_arg + min_off
        let x = add_rat(arena, ref_arg, &rat_i(min_off));
        let x = eval::eval(arena, x);
        let mut total_e = Q::zero();
        for (_, e, d) in &g {
            total_e += e;
            let steps = d - min_off;
            for j in 0..steps {
                let lin = add_rat(arena, x, &rat_i(j));
                out.push(pow_rat(arena, lin, e));
            }
        }
        if !total_e.is_zero() {
            let gx = arena.gamma(x);
            out.push(pow_rat(arena, gx, &total_e));
        }
    }
    let r = mul_all(arena, &out);
    eval::eval(arena, r)
}

/// Rewrite `Γ(n + c)` with a positive integer constant part `c` as `(n + c − 1)!`.
fn gamma_to_factorial(arena: &mut Arena, expr: ExprId) -> ExprId {
    let factors = mul_factors(arena, expr);
    let mut out = Vec::with_capacity(factors.len());
    let mut changed = false;
    for f in factors {
        let (base, exp) = arena.as_base_exp(f);
        if let ExprNode::Gamma(arg) = arena.node(base).clone()
            && let Some(fa) = gamma_arg_to_factorial(arena, arg)
        {
            changed = true;
            let p = if exp == arena.one {
                fa
            } else {
                arena.pow(fa, exp)
            };
            out.push(p);
        } else {
            out.push(f);
        }
    }
    if changed {
        let r = mul_all(arena, &out);
        eval::eval(arena, r)
    } else {
        expr
    }
}

fn gamma_arg_to_factorial(arena: &mut Arena, arg: ExprId) -> Option<ExprId> {
    if let Some(r) = as_rat(arena, arg) {
        if r.is_integer() && r.is_positive() {
            let m1 = rat_expr(arena, r - Q::one());
            return Some(arena.factorial(m1));
        }
        return None;
    }
    let terms = add_terms(arena, arg);
    let mut const_part = Q::zero();
    let mut rest = Vec::new();
    for t in terms {
        if let Some(r) = as_rat(arena, t) {
            const_part += r;
        } else {
            rest.push(t);
        }
    }
    if rest.is_empty() {
        return None;
    }
    let inner = add_all(arena, &rest);
    if const_part.is_integer() && const_part.is_positive() {
        let shifted = add_rat(arena, inner, &(const_part - Q::one()));
        return Some(arena.factorial(shifted));
    }
    // Legendre duplication: Γ(m + 1/2) = (2m)! √π / (4^m m!)  for m = inner + (c − 1/2),
    // an identity of the values only for `m ≥ 0`: at a negative integer `m`
    // the right side is `zoo/zoo` (`Π_{k=1}^{n} (2k − 1)` came out
    // `(2n)!/(2ⁿ·n!)`, `nan` at `n = −1` where Karr's product is `−1`), so
    // it is used only where the assumptions give `m ≥ 0`.
    let half = Q::new(BigInt::one(), BigInt::from(2));
    let m_shift = &const_part - &half;
    if m_shift.is_integer() && !m_shift.is_negative() {
        let m = add_rat(arena, inner, &m_shift);
        let zero = arena.zero;
        if !upper_at_least(arena, m, zero).is_true() {
            return None;
        }
        let two = arena.int(2);
        let two_m = arena.mul(&[two, m]);
        let num = arena.factorial(two_m);
        let pi = arena.pi;
        let sp = arena.sqrt(pi);
        // Write 4^m as 2^(2m) so it merges with other powers of two.
        let two_m_e = arena.mul(&[two, m]);
        let four_m = arena.pow(two, two_m_e);
        let mf = arena.factorial(m);
        let inv_four_m = arena.pow(four_m, arena_neg_one(arena));
        let inv_mf = arena.pow(mf, arena_neg_one(arena));
        return Some(arena.mul(&[num, inv_four_m, inv_mf, sp]));
    }
    None
}

fn infinite_product(arena: &mut Arena, body: ExprId, var: ExprId, lo: ExprId) -> SumOutcome {
    if !depends_on(arena, body, var) {
        let v = eval::eval(arena, body);
        if let Some(r) = as_rat(arena, v) {
            if r.is_one() {
                return SumOutcome::Closed(v);
            }
            if r.is_zero() || r.abs() < Q::one() {
                return SumOutcome::Closed(arena.zero);
            }
            if r > Q::one() {
                return SumOutcome::Divergent(Some(arena.infinity));
            }
            return SumOutcome::Divergent(None);
        }
        return SumOutcome::Unevaluated;
    }
    // Π b^{f(k)} = b^{Σ f(k)}, Π e^{f(k)} = e^{Σ f(k)} for a convergent Σ f:
    // the partial products b^{s_N} tend to b^{s} (principal powers are
    // continuous in the exponent).  `Π_{k≥1} (1/4)^{(1/2)^k} = 1/4` was
    // refused (SymPy 1.14 gives `1/4`).
    let exponent = match *arena.node(body) {
        ExprNode::Pow(b, e) if !depends_on(arena, b, var) && !arena.is_zero_structural(b) => {
            Some((Some(b), e))
        }
        ExprNode::Exp(e) => Some((None, e)),
        _ => None,
    };
    let inf = arena.infinity;
    if let Some((base, e)) = exponent
        && let SumOutcome::Closed(s) = summation(arena, e, var, lo, inf)
        && !walk::has_unevaluated(arena, s)
    {
        let v = match base {
            Some(b) => arena.pow(b, s),
            None => arena.exp(s),
        };
        return SumOutcome::Closed(eval::eval(arena, v));
    }
    let n = arena.symbol("_N");
    let Some(pn) = product_closed(arena, body, var, lo, n, false) else {
        return SumOutcome::Unevaluated;
    };
    let pn = gamma_ratio_normalize(arena, pn.value);
    // Exact limits only: rational functions of N.
    match rational_limit_at_infinity(arena, pn, n) {
        Some(Some(r)) => SumOutcome::Closed(rat_expr(arena, r)),
        Some(None) => {
            let sign = eventual_sign(arena, pn, n);
            SumOutcome::Divergent(infinity_of_sign(arena, sign))
        }
        None => {
            // P(N)·r^N with |r|<1 → 0
            if let Some(l) = limit_at_infinity(arena, pn, n) {
                return SumOutcome::Closed(l);
            }
            SumOutcome::Unevaluated
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn closed(o: SumOutcome) -> ExprId {
        match o {
            SumOutcome::Closed(id) => id,
            other => panic!("expected closed form, got {other:?}"),
        }
    }

    fn eval_at(arena: &mut Arena, e: ExprId, n: ExprId, v: i64) -> Q {
        let ve = arena.int(v);
        let s = subs::subs(arena, e, n, ve);
        let s = eval::eval(arena, s);
        as_rat(arena, s).unwrap_or_else(|| panic!("not rational: {}", arena.display(s)))
    }

    fn brute(arena: &mut Arena, body: ExprId, k: ExprId, lo: i64, hi: i64) -> Q {
        let mut acc = Q::zero();
        for i in lo..=hi {
            let ie = arena.int(i);
            let t = subs::subs(arena, body, k, ie);
            let t = eval::eval(arena, t);
            acc += as_rat(arena, t)
                .unwrap_or_else(|| panic!("term not rational: {}", arena.display(t)));
        }
        acc
    }

    #[test]
    fn faulhaber_matches_enumeration_p_0_to_8() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let one = arena.one;
        for p in 0..=8usize {
            let body = if p == 0 {
                arena.one
            } else if p == 1 {
                k
            } else {
                let pe = arena.int(p as i64);
                arena.pow(k, pe)
            };
            let s = closed(summation(&mut arena, body, k, one, n));
            for nv in [0i64, 1, 2, 5, 10, 17] {
                let expected = brute(&mut arena, body, k, 1, nv);
                let got = eval_at(&mut arena, s, n, nv);
                assert_eq!(got, expected, "p={p}, n={nv}");
            }
        }
    }

    #[test]
    fn faulhaber_general_lower_bound() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let three = arena.int(3);
        let e = arena.int(3);
        let body = arena.pow(k, e);
        let s = closed(summation(&mut arena, body, k, three, n));
        for nv in [3i64, 4, 9, 20] {
            let expected = brute(&mut arena, body, k, 3, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected);
        }
    }

    #[test]
    fn faulhaber_b1_sign_convention() {
        // Σ_{k=1}^{n} k = n²/2 + n/2  ⇒ coefficient of n is +1/2.
        let p = faulhaber_coefficients(1);
        assert_eq!(p.coeff(1), Q::new(BigInt::from(1), BigInt::from(2)));
        assert_eq!(p.coeff(2), Q::new(BigInt::from(1), BigInt::from(2)));
    }

    #[test]
    fn telescoping_rational() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let one = arena.one;
        let k1 = arena.add(&[k, one]);
        let den = arena.mul(&[k, k1]);
        let body = arena.div(one, den);
        let s = closed(summation(&mut arena, body, k, one, n));
        for nv in [1i64, 2, 7, 30] {
            let expected = brute(&mut arena, body, k, 1, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected, "n={nv}");
        }
        // Infinite: 1
        let inf = arena.infinity;
        let s = closed(summation(&mut arena, body, k, one, inf));
        assert_eq!(as_rat(&arena, s), Some(Q::one()));
    }

    #[test]
    fn telescoping_shift_two() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let one = arena.one;
        let two = arena.int(2);
        let k2 = arena.add(&[k, two]);
        let den = arena.mul(&[k, k2]);
        let body = arena.div(one, den);
        let s = closed(summation(&mut arena, body, k, one, n));
        for nv in [1i64, 2, 5, 12] {
            let expected = brute(&mut arena, body, k, 1, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected, "n={nv}");
        }
        let inf = arena.infinity;
        let s = closed(summation(&mut arena, body, k, one, inf));
        assert_eq!(
            as_rat(&arena, s),
            Some(Q::new(BigInt::from(3), BigInt::from(4)))
        );
    }

    #[test]
    fn odd_reciprocals_product() {
        // Σ 1/((2k−1)(2k+1)) from 1 to n = n/(2n+1)
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let one = arena.one;
        let two = arena.int(2);
        let m1 = arena.neg_one;
        let twok = arena.mul(&[two, k]);
        let a = arena.add(&[twok, m1]);
        let b = arena.add(&[twok, one]);
        let den = arena.mul(&[a, b]);
        let body = arena.div(one, den);
        let s = closed(summation(&mut arena, body, k, one, n));
        for nv in [1i64, 3, 8] {
            let expected = brute(&mut arena, body, k, 1, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected, "n={nv}");
        }
        let inf = arena.infinity;
        let s = closed(summation(&mut arena, body, k, one, inf));
        assert_eq!(
            as_rat(&arena, s),
            Some(Q::new(BigInt::from(1), BigInt::from(2)))
        );
    }

    #[test]
    fn harmonic_finite() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let one = arena.one;
        let body = arena.div(one, k);
        let s = closed(summation(&mut arena, body, k, one, n));
        assert_eq!(arena.display(s).to_string(), "harmonic(n)");
        assert_eq!(
            eval_at(&mut arena, s, n, 4),
            Q::new(BigInt::from(25), BigInt::from(12))
        );
    }

    #[test]
    fn harmonic_infinite_diverges() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let one = arena.one;
        let inf = arena.infinity;
        let body = arena.div(one, k);
        assert_eq!(
            summation(&mut arena, body, k, one, inf),
            SumOutcome::Divergent(Some(arena.infinity))
        );
    }

    #[test]
    fn basel_and_friends() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let one = arena.one;
        let inf = arena.infinity;
        let pi = arena.pi;
        // ζ(2) = π²/6
        let m2 = arena.int(-2);
        let body = arena.pow(k, m2);
        let s = closed(summation(&mut arena, body, k, one, inf));
        let two = arena.int(2);
        let pi2 = arena.pow(pi, two);
        let six = arena.int(6);
        let expected = arena.div(pi2, six);
        assert_eq!(s, expected, "got {}", arena.display(s));
        // ζ(4) = π⁴/90
        let m4 = arena.int(-4);
        let body = arena.pow(k, m4);
        let s = closed(summation(&mut arena, body, k, one, inf));
        let four = arena.int(4);
        let pi4 = arena.pow(pi, four);
        let ninety = arena.int(90);
        let expected = arena.div(pi4, ninety);
        assert_eq!(s, expected, "got {}", arena.display(s));
        // ζ(3) → Zeta(3) node (Apéry's constant has no elementary form)
        let m3 = arena.int(-3);
        let body = arena.pow(k, m3);
        let s = closed(summation(&mut arena, body, k, one, inf));
        assert_eq!(arena.display(s).to_string(), "zeta(3)");
        // Σ (−1)^k/(2k+1)² = Catalan
        let two = arena.int(2);
        let two_k = arena.mul(&[two, k]);
        let odd = arena.add(&[two_k, one]);
        let m2 = arena.int(-2);
        let inv_sq = arena.pow(odd, m2);
        let neg_one = arena.neg_one;
        let alt = arena.pow(neg_one, k);
        let body = arena.mul(&[alt, inv_sq]);
        let zero = arena.zero;
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert_eq!(s, arena.catalan);
    }

    #[test]
    fn zeta_even_rationals() {
        assert_eq!(
            zeta_even_rational(1),
            Q::new(BigInt::from(1), BigInt::from(6))
        );
        assert_eq!(
            zeta_even_rational(2),
            Q::new(BigInt::from(1), BigInt::from(90))
        );
        assert_eq!(
            zeta_even_rational(3),
            Q::new(BigInt::from(1), BigInt::from(945))
        );
        assert_eq!(
            zeta_even_rational(4),
            Q::new(BigInt::from(1), BigInt::from(9450))
        );
    }

    #[test]
    fn euler_numbers() {
        assert_eq!(euler_number(0), BigInt::from(1));
        assert_eq!(euler_number(1), BigInt::from(-1));
        assert_eq!(euler_number(2), BigInt::from(5));
        assert_eq!(euler_number(3), BigInt::from(-61));
        assert_eq!(euler_number(4), BigInt::from(1385));
    }

    #[test]
    fn alternating_constants() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let one = arena.one;
        let zero = arena.zero;
        let inf = arena.infinity;
        let m1 = arena.neg_one;
        // Σ (−1)^(k+1)/k = ln 2
        let k1 = arena.add(&[k, one]);
        let sgn = arena.pow(m1, k1);
        let body = arena.div(sgn, k);
        let s = closed(summation(&mut arena, body, k, one, inf));
        assert_eq!(arena.display(s).to_string(), "ln(2)");
        // Σ (−1)^k/(2k+1) = π/4
        let two = arena.int(2);
        let twok1 = arena.mul(&[two, k]);
        let twok1 = arena.add(&[twok1, one]);
        let sgn = arena.pow(m1, k);
        let body = arena.div(sgn, twok1);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        let pi = arena.pi;
        let four = arena.int(4);
        let expected = arena.div(pi, four);
        assert_eq!(s, expected, "got {}", arena.display(s));
        // Σ (−1)^(k+1)/k² = π²/12
        let k1 = arena.add(&[k, one]);
        let sgn = arena.pow(m1, k1);
        let m2 = arena.int(-2);
        let k2 = arena.pow(k, m2);
        let body = arena.mul(&[sgn, k2]);
        let s = closed(summation(&mut arena, body, k, one, inf));
        let pi2 = arena.pow(pi, two);
        let twelve = arena.int(12);
        let expected = arena.div(pi2, twelve);
        assert_eq!(s, expected, "got {}", arena.display(s));
        // Σ_{k≥0} 1/(2k+1)² = π²/8
        let m2 = arena.int(-2);
        let body = arena.pow(twok1, m2);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        let eight = arena.int(8);
        let expected = arena.div(pi2, eight);
        assert_eq!(s, expected, "got {}", arena.display(s));
    }

    #[test]
    fn geometric_finite_and_infinite() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let zero = arena.zero;
        let inf = arena.infinity;
        let half = arena.rational(1, 2);
        let body = arena.pow(half, k);
        let s = closed(summation(&mut arena, body, k, zero, n));
        for nv in [0i64, 1, 5, 9] {
            let expected = brute(&mut arena, body, k, 0, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected);
        }
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert_eq!(as_rat(&arena, s), Some(rat_i(2)));
        // Σ k/2^k = 2
        let body2 = arena.mul(&[k, body]);
        let s = closed(summation(&mut arena, body2, k, zero, inf));
        assert_eq!(
            as_rat(&arena, s),
            Some(rat_i(2)),
            "got {}",
            arena.display(s)
        );
        // Σ k²/2^k = 6
        let two = arena.int(2);
        let k2 = arena.pow(k, two);
        let body3 = arena.mul(&[k2, body]);
        let s = closed(summation(&mut arena, body3, k, zero, inf));
        assert_eq!(
            as_rat(&arena, s),
            Some(rat_i(6)),
            "got {}",
            arena.display(s)
        );
        // Σ 2^k diverges
        let body4 = arena.pow(two, k);
        assert_eq!(
            summation(&mut arena, body4, k, zero, inf),
            SumOutcome::Divergent(Some(arena.infinity))
        );
    }

    #[test]
    fn arithmetico_geometric_symbolic_ratio() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let r = arena.symbol("r");
        let zero = arena.zero;
        let rk = arena.pow(r, k);
        let body = arena.mul(&[k, rk]);
        let s = closed(summation(&mut arena, body, k, zero, n));
        assert!(
            matches!(arena.node(s), ExprNode::Piecewise(_)),
            "{}",
            arena.display(s)
        );
        // Evaluate at r = 3, n = 4: Σ k 3^k = 3 + 18 + 81 + 324 = 426
        let three = arena.int(3);
        let four = arena.int(4);
        let v = subs::subs(&mut arena, s, r, three);
        let v = subs::subs(&mut arena, v, n, four);
        let v = eval::eval(&mut arena, v);
        assert_eq!(
            as_rat(&arena, v),
            Some(rat_i(426)),
            "got {}",
            arena.display(v)
        );
        // r = 1 branch: Σ k = 10
        let one = arena.one;
        let v = subs::subs(&mut arena, s, r, one);
        let v = subs::subs(&mut arena, v, n, four);
        let v = eval::eval(&mut arena, v);
        assert_eq!(
            as_rat(&arena, v),
            Some(rat_i(10)),
            "got {}",
            arena.display(v)
        );
    }

    /// A symbol declared a non-negative integer.
    fn natural(arena: &mut Arena, name: &str) -> ExprId {
        use crate::base::assumptions::{Assumption, Assumptions};
        let mut declared = Assumptions::default()
            .with(Assumption::Integer)
            .with(Assumption::NonNegative);
        declared.normalize_declared();
        let s = arena.symbol(name);
        if let ExprNode::Symbol(sid) = *arena.node(s) {
            arena.set_symbol_assumptions(sid, declared);
        }
        s
    }

    #[test]
    fn binomial_identities() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        // The identities hold for `n ≥ 0` (D12): for a plain `n` under that
        // condition, for an `n` declared non-negative as they are.
        let m = arena.symbol("m");
        let zero = arena.zero;
        let bin_m = arena.binomial(m, k);
        let SumOutcome::Conditional { region, .. } = summation(&mut arena, bin_m, k, zero, m)
        else {
            panic!("expected a conditional closed form");
        };
        assert_eq!(arena.display(region).to_string(), "m >= 0");
        let n = natural(&mut arena, "n");
        let bin = arena.binomial(n, k);
        let s = closed(summation(&mut arena, bin, k, zero, n));
        let two = arena.int(2);
        assert_eq!(s, arena.pow(two, n), "got {}", arena.display(s));
        let body = arena.mul(&[k, bin]);
        let s = closed(summation(&mut arena, body, k, zero, n));
        for nv in [1i64, 2, 5, 8] {
            let nve = arena.int(nv);
            let body_n = subs::subs(&mut arena, body, n, nve);
            let expected = brute(&mut arena, body_n, k, 0, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected);
        }
        let body = arena.pow(bin, two);
        let s = closed(summation(&mut arena, body, k, zero, n));
        for nv in [0i64, 1, 3, 6] {
            let nve = arena.int(nv);
            let body_n = subs::subs(&mut arena, body, n, nve);
            let expected = brute(&mut arena, body_n, k, 0, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected);
        }
        let x = arena.symbol("x");
        let xk = arena.pow(x, k);
        let body = arena.mul(&[bin, xk]);
        let s = closed(summation(&mut arena, body, k, zero, n));
        let one = arena.one;
        let opx = arena.add(&[one, x]);
        assert_eq!(s, arena.pow(opx, n), "got {}", arena.display(s));
        let m1 = arena.neg_one;
        let sgn = arena.pow(m1, k);
        let body = arena.mul(&[bin, sgn]);
        let s = closed(summation(&mut arena, body, k, zero, n));
        assert_eq!(eval_at(&mut arena, s, n, 0), Q::one());
        assert_eq!(eval_at(&mut arena, s, n, 5), Q::zero());
    }

    #[test]
    fn power_series_table() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let x = arena.symbol("x");
        let zero = arena.zero;
        let one = arena.one;
        let inf = arena.infinity;
        let kf = arena.factorial(k);
        let xk = arena.pow(x, k);
        let body = arena.div(xk, kf);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert_eq!(s, arena.exp(x), "got {}", arena.display(s));
        // sin
        let two = arena.int(2);
        let m1 = arena.neg_one;
        let twok1 = arena.mul(&[two, k]);
        let twok1 = arena.add(&[twok1, one]);
        let sgn = arena.pow(m1, k);
        let xp = arena.pow(x, twok1);
        let f = arena.factorial(twok1);
        let num = arena.mul(&[sgn, xp]);
        let body = arena.div(num, f);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert_eq!(s, arena.sin(x), "got {}", arena.display(s));
        // cosh
        let twok = arena.mul(&[two, k]);
        let xp = arena.pow(x, twok);
        let f = arena.factorial(twok);
        let body = arena.div(xp, f);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert_eq!(s, arena.cosh(x), "got {}", arena.display(s));
        // Σ (1/2)^k / k = ln 2
        let half = arena.rational(1, 2);
        let hk = arena.pow(half, k);
        let body = arena.div(hk, k);
        let s = closed(summation(&mut arena, body, k, one, inf));
        assert_eq!(arena.display(s).to_string(), "ln(2)");
        // Σ x^k/k with symbolic x: −ln(1 − x) where |x| ≤ 1, x ≠ 1 (D2).
        let body = arena.div(xk, k);
        let SumOutcome::Conditional { value, region } = summation(&mut arena, body, k, one, inf)
        else {
            panic!("expected a conditional closed form");
        };
        assert_eq!(arena.display(value).to_string(), "-ln(-x + 1)");
        assert_eq!(arena.display(region).to_string(), "1 >= abs(x) & x != 1");
        // Σ 1/k! = e
        let body = arena.div(one, kf);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert_eq!(s, arena.e_const, "got {}", arena.display(s));
        // Σ k x^k/k! = x e^x
        let body = arena.mul(&[k, xk]);
        let body = arena.div(body, kf);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        let ex = arena.exp(x);
        let expected = arena.mul(&[x, ex]);
        assert_eq!(s, expected, "got {}", arena.display(s));
        // Σ_{k≥1} x^k/k! = e^x − 1
        let body = arena.div(xk, kf);
        let s = closed(summation(&mut arena, body, k, one, inf));
        let expected = arena.sub(ex, one);
        assert_eq!(s, expected, "got {}", arena.display(s));
    }

    #[test]
    fn negative_binomial_series_and_binomial_theorem() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let c = arena.symbol("c");
        let zero = arena.zero;
        let inf = arena.infinity;
        let third = arena.rational(1, 3);
        let xk = arena.pow(third, k);
        // Σ C(k+3,k)(1/3)^k = 81/16, Σ k·C(k+3,k)(1/3)^k = 81/8 (SymPy).
        let three = arena.int(3);
        let k3 = arena.add(&[k, three]);
        let bin = arena.binomial(k3, k);
        let body = arena.mul(&[bin, xk]);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert_eq!(as_rat(&arena, s), Some(Q::new(81.into(), 16.into())));
        let body_k = arena.mul(&[k, bin, xk]);
        let s = closed(summation(&mut arena, body_k, k, zero, inf));
        assert_eq!(as_rat(&arena, s), Some(Q::new(81.into(), 8.into())));
        // Symbolic c with a numeric ratio closes to (2/3)^(-c-1); at c = 2 → 27/8.
        let kc = arena.add(&[k, c]);
        let binc = arena.binomial(kc, k);
        let body = arena.mul(&[binc, xk]);
        let s = closed(summation(&mut arena, body, k, zero, inf));
        assert!(!walk::has_unevaluated(&arena, s), "{}", arena.display(s));
        assert_eq!(eval_at(&mut arena, s, c, 2), Q::new(27.into(), 8.into()));
        // Symbolic ratio: no |x| < 1 assumption → the closed form under
        // |x| < 1 (D2).
        let x = arena.symbol("x");
        let xs = arena.pow(x, k);
        let body = arena.mul(&[bin, xs]);
        let SumOutcome::Conditional { region, .. } = summation(&mut arena, body, k, zero, inf)
        else {
            panic!("expected a conditional closed form");
        };
        assert_eq!(arena.display(region).to_string(), "1 > abs(x)");
        // Binomial theorem with a symbolic exponent offset: Σ C(n,k) p^k (1−p)^(n−k) = 1
        // (for `n ≥ 0`, D12).
        let n = natural(&mut arena, "n");
        let p = arena.symbol("p");
        let one = arena.one;
        let q = arena.sub(one, p);
        let nmk = arena.sub(n, k);
        let qnk = arena.pow(q, nmk);
        let pk = arena.pow(p, k);
        let bn = arena.binomial(n, k);
        let body = arena.mul(&[bn, pk, qnk]);
        let s = closed(summation(&mut arena, body, k, zero, n));
        assert_eq!(s, one, "got {}", arena.display(s));
        let body = arena.mul(&[k, bn, pk, qnk]);
        let s = closed(summation(&mut arena, body, k, zero, n));
        let np = arena.mul(&[n, p]);
        assert_eq!(s, np, "got {}", arena.display(s));
    }

    #[test]
    fn gosper_fallback_k_factorial() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let zero = arena.zero;
        let kf = arena.factorial(k);
        let body = arena.mul(&[k, kf]);
        let s = closed(summation(&mut arena, body, k, zero, n));
        for nv in [0i64, 1, 3, 5] {
            let expected = brute(&mut arena, body, k, 0, nv);
            assert_eq!(eval_at(&mut arena, s, n, nv), expected);
        }
    }

    #[test]
    fn linearity_partial_keeps_unevaluated_sum() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let one = arena.one;
        let sk = arena.sin(k);
        let body = arena.add(&[k, sk]);
        let s = closed(summation(&mut arena, body, k, one, n));
        assert!(walk::has_unevaluated(&arena, s));
        assert!(arena.display(s).to_string().contains("Sum"));
    }

    #[test]
    fn products_basic() {
        let mut arena = Arena::new();
        let k = arena.symbol("k");
        let n = arena.symbol("n");
        let one = arena.one;
        let two = arena.int(2);
        // Π k = n!
        let p = closed(product(&mut arena, k, k, one, n));
        assert_eq!(p, arena.factorial(n), "got {}", arena.display(p));
        // Π 2k = 2^n n!
        let body = arena.mul(&[two, k]);
        let p = closed(product(&mut arena, body, k, one, n));
        for nv in [1i64, 2, 4, 6] {
            let expected: Q = (1..=nv).map(|i| rat_i(2 * i)).product();
            assert_eq!(eval_at(&mut arena, p, n, nv), expected);
        }
        // Π (1 + 1/k) = n + 1
        let inv = arena.div(one, k);
        let body = arena.add(&[one, inv]);
        let p = closed(product(&mut arena, body, k, one, n));
        let expected = arena.add(&[n, one]);
        assert_eq!(p, expected, "got {}", arena.display(p));
        // Π_{k=2}^{n} (1 − 1/k²) = (n+1)/(2n)
        let m2 = arena.int(-2);
        let k2 = arena.pow(k, m2);
        let body = arena.sub(one, k2);
        let p = closed(product(&mut arena, body, k, two, n));
        for nv in [2i64, 3, 5, 9] {
            let expected = Q::new(BigInt::from(nv + 1), BigInt::from(2 * nv));
            assert_eq!(
                eval_at(&mut arena, p, n, nv),
                expected,
                "got {}",
                arena.display(p)
            );
        }
        let inf = arena.infinity;
        let p = closed(product(&mut arena, body, k, two, inf));
        assert_eq!(
            as_rat(&arena, p),
            Some(Q::new(BigInt::from(1), BigInt::from(2)))
        );
        // Π (2k−1) = (2n)!/(2^n n!)
        let m1 = arena.neg_one;
        let twok = arena.mul(&[two, k]);
        let body = arena.add(&[twok, m1]);
        let p = closed(product(&mut arena, body, k, one, n));
        for nv in [1i64, 2, 3, 5] {
            let expected: Q = (1..=nv).map(|i| rat_i(2 * i - 1)).product();
            assert_eq!(
                eval_at(&mut arena, p, n, nv),
                expected,
                "got {}",
                arena.display(p)
            );
        }
        // Π a^k = a^(n(n+1)/2)
        let a = arena.symbol("a");
        let body = arena.pow(a, k);
        let p = closed(product(&mut arena, body, k, one, n));
        let three = arena.int(3);
        let v = subs::subs(&mut arena, p, n, three);
        let v = eval::eval(&mut arena, v);
        let six = arena.int(6);
        assert_eq!(v, arena.pow(a, six), "got {}", arena.display(v));
    }
}
