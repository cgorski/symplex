//! Realness of constants: exact through the assumption system, else by
//! certified numerical evaluation.  In `transforms` (not `base`) because
//! the numerical half needs `evalf`.

use crate::base::arena::Arena;
use crate::base::assumptions::{Assumption, AssumptionCache, Assumptions, Props};
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::base::truth::Truth;
use crate::base::walk;

/// How [`constant_realness_with`] reads a symbol without declared
/// assumptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unassumed {
    /// As a real parameter (the limit engine's reading, see
    /// [`constant_realness`]).
    Real,
    /// As what the crate's model says it is: a complex number, so a
    /// constant built from it is real only when the assumption system
    /// proves so for every complex value (`|a|`, `re(a)`, `a·conj(a)`).
    Complex,
}

/// Is the constant `c` real, for real values of its parameters?
/// `Some(true)`: known real; `Some(false)`: known not real; `None`:
/// undecided.  A symbol without declared assumptions counts as a real
/// parameter here (the reading of the limit engine, `limit.rs`, whose
/// limits are taken along real values); a declared one keeps its
/// declaration.  The integrator and `apart` use
/// [`constant_realness_as_declared`] instead, where such a symbol is a
/// complex parameter (decision D4, 0.31).
///
/// First the assumption system: `a + b`, `√2`, `ln 3` are real, `i`,
/// `√(−2)` are not; `√a` and `√(−a)` are undecided, since a real `a` may
/// have either sign.  Then, for a constant without parameters,
/// numerically: a certified evaluation keeps an imaginary part only when
/// its error ball excludes 0 (`evalf`'s `settle`), so a value with one is
/// not real (`√(1/2 − √5/2)`), however small that part is next to the real
/// part.  Otherwise `im(c)` is evaluated on its own: `c` is real when that
/// is a certified exact 0 (`√(3 − √5)`, which the assumption system
/// leaves open), and not real when it is certified nonzero.  `evalf`
/// refuses a value it cannot certify (`PrecisionExhausted`), and then the
/// answer is `None`.  An `im(c)` that is only zero to the precision
/// reached is no proof: then `eval`'s exact realness tests decide
/// ([`constant_facts`](crate::transforms::eval::constant_facts): the exact
/// conjugation test over radicals and roots of unity, the minimal
/// polynomial), else `None`.  Up to 0.48 it counted as real:
/// `Γ(2 + i·d)` with `d = e^{10⁻¹⁵⁰} − 1 − 10⁻¹⁵⁰ ≈ 5·10⁻³⁰¹` (imaginary
/// part `2.1·10⁻³⁰¹`) was real, and `lim_{x→∞} (Γ(2 + i·d) − 1)·x` was
/// `0`.  Up to 0.54 a certified imaginary part below the digits (relative
/// to the real part, `is_real_to_digits`) was not read as one, and a
/// certified nonzero `im(c)` gave `None`: `ln(2 + i·e⁻⁸⁰)` (imaginary part
/// `9·10⁻³⁶`) was undecided at 30 digits, not "not real".
pub(crate) fn constant_realness(
    arena: &mut Arena,
    c: ExprId,
    digits: u32,
    reals: &mut AssumptionCache,
) -> Option<bool> {
    constant_realness_with(arena, c, digits, reals, Unassumed::Real)
}

/// Is the constant `c` real under the **declared** assumptions of its
/// parameters?  As [`constant_realness`], except that a symbol without
/// declared assumptions is a complex parameter, as everywhere in the
/// crate's model: `a + b`, `a·x₀`, `√a` are undecided (`None`) for such
/// symbols and real (or undecided, for `√a`) once `a` and `b` are
/// declared real; `|a|`, `re(a)` are real either way.
///
/// This is the rule behind decision D4 (0.31): the integrator writes
/// `ln|u|` (and the real forms built on conjugate pairs) only where `u` is
/// real for every real value of the variable under the declared
/// assumptions of every other symbol.  Up to 0.30 the integrator and
/// `apart` read an unassumed symbol as a real parameter, so
/// `∫ dx/(a·x + 1)` was `ln|a·x + 1|/a`, whose derivative is not
/// `1/(a·x + 1)` for a non-real `a`.  The caller must pass a cache that
/// was not primed by [`constant_realness`] (which declares the unassumed
/// symbols real in it).
pub(crate) fn constant_realness_as_declared(
    arena: &mut Arena,
    c: ExprId,
    digits: u32,
    reals: &mut AssumptionCache,
) -> Option<bool> {
    constant_realness_with(arena, c, digits, reals, Unassumed::Complex)
}

fn constant_realness_with(
    arena: &mut Arena,
    c: ExprId,
    digits: u32,
    reals: &mut AssumptionCache,
    unassumed: Unassumed,
) -> Option<bool> {
    match arena.node(c) {
        ExprNode::Num(_)
        | ExprNode::Pi
        | ExprNode::E
        | ExprNode::EulerGamma
        | ExprNode::Catalan
        | ExprNode::GoldenRatio => return Some(true),
        ExprNode::ImaginaryUnit => return Some(false),
        _ => {}
    }
    let params = walk::free_symbols(arena, c);
    if unassumed == Unassumed::Real {
        for &s in &params {
            if let ExprNode::Symbol(sid) = *arena.node(s)
                && arena.symbol_assumptions(sid) == Assumptions::default()
            {
                let mut real = Assumptions::default();
                real.known_true |= Props::REAL;
                reals.set_symbol_assumptions(s, real);
            }
        }
    }
    if let Some(known) = reals.query(arena, c, Props::REAL) {
        return Some(known);
    }
    if !params.is_empty() {
        return None;
    }
    // `evalf_complex` returns certified digits or a 0 that is only zero to
    // the precision reached: an imaginary part it keeps is certified
    // nonzero, however small next to the real part.
    let z = crate::transforms::evalf::evalf_complex(arena, c, digits).ok()?;
    if !z.1.is_zero() {
        return Some(false);
    }
    let im = arena.im(c);
    let im = crate::transforms::eval::eval(arena, im);
    if walk::has_unevaluated(arena, im) {
        return None;
    }
    let search = crate::transforms::evalf::ZeroSearch::Cap;
    let w = crate::transforms::evalf::evalf_verdict(arena, im, digits, search).ok()?;
    match w.proven() {
        Some(w) if w.0.is_zero() && w.1.is_zero() => Some(true),
        // `im(c)` certified nonzero.
        Some(w) if w.1.is_zero() => Some(false),
        Some(_) => None,
        None => {
            let facts = crate::transforms::eval::constant_facts(arena, c);
            (Truth::from(facts.query(Props::REAL)).is_true()).then_some(true)
        }
    }
}

/// The sign of `im c` for a symbol-free constant `c`, proved: `ZERO` for
/// a constant the assumption system proves real, otherwise the sign of
/// the imaginary part of its certified evaluation (`evalf` keeps a part
/// next to a much larger one only when its error ball excludes 0), or of
/// `im c` evaluated on its own (a certified exact 0 included).
/// [`SignSet::REAL`](crate::base::truth::SignSet::REAL) when undecided: an
/// imaginary part 0 to the precision reached, a constant with symbols or
/// one that does not evaluate.
///
/// Which side of the real axis a value lies on decides the side of a
/// branch cut; up to 0.52 the definite integrator read an `f64` imaginary
/// part below `10⁻¹²` of the value as 0 (on the axis), and the integrator
/// a crossing of `Ei`'s cut `2·10⁻¹⁴` left of its branch point as one off
/// the cut: `∫₀² e^{(1+i)x}/(x − 1 + 10⁻¹⁴i) dx` (`4.7265 + 2.6665i`) was
/// `−9.6453 + 11.8945i`, off by `2πi·e^{1+i}`.
pub(crate) fn imaginary_part_sign(arena: &mut Arena, c: ExprId) -> crate::base::truth::SignSet {
    use crate::base::truth::SignSet;
    if !walk::free_symbols(arena, c).is_empty() || walk::has_unevaluated(arena, c) {
        return SignSet::REAL;
    }
    let mut cache = AssumptionCache::new();
    if Truth::from(cache.query(arena, c, Props::REAL)).is_true() {
        return SignSet::ZERO;
    }
    let sign = |p: &astro_float::BigFloat| {
        if crate::base::bigfloat::is_strictly_positive(p) {
            SignSet::POSITIVE
        } else {
            SignSet::NEGATIVE
        }
    };
    use crate::transforms::evalf::{self, Settled, ZeroSearch};
    if let Ok((z, Settled::Certified)) = evalf::evalf_settled(arena, c, 16, ZeroSearch::Cap)
        && !z.1.is_zero()
    {
        return sign(&z.1);
    }
    let im = arena.im(c);
    let im = crate::transforms::eval::eval(arena, im);
    if arena.is_zero_structural(im) {
        return SignSet::ZERO;
    }
    if walk::has_unevaluated(arena, im) {
        return SignSet::REAL;
    }
    match evalf::evalf_verdict(arena, im, 16, ZeroSearch::Cap)
        .ok()
        .and_then(crate::base::truth::Verdict::proven)
    {
        Some(w) if w.0.is_zero() && w.1.is_zero() => SignSet::ZERO,
        Some(w) if w.1.is_zero() => sign(&w.0),
        _ => SignSet::REAL,
    }
}

/// Is the symbol `s` declared real (directly or through a declaration that
/// implies it, such as `positive` or `integer`)?  A symbol without
/// declared assumptions is not: it is a complex parameter in the crate's
/// model (decision D4, see [`constant_realness_as_declared`]).
pub(crate) fn symbol_declared_real(arena: &Arena, s: crate::base::node::SymbolId) -> bool {
    let mut declared = arena.symbol_assumptions(s);
    declared.normalize_declared();
    Truth::from(declared.query(Props::REAL)).is_true()
}

/// Largest degree of a radicand whose sign [`RealVariable`] decides.
const RADICAND_MAX_DEGREE: usize = 24;

/// Terms of a sum that [`RealVariable`] puts over a common denominator.
const QUOTIENT_MAX_TERMS: usize = 6;

/// A variable that runs through the real line, or through an interval of it,
/// and what can be proved about functions of it ([`Self::is_real`]).
///
/// This is the rule by which the integrator chooses between `ln|u|` and
/// `ln u`: `ln|u|` only for a `u` that is real at every real value of the
/// variable, under the declared assumptions of all symbols.  Up to 0.63 only
/// the constants in `u` were looked at, and `∫ dx/√(x² − 9)` was `ln|x + √(x² −
/// 9)|`, whose derivative on `(−3, 3)` is 0 for an integrand of `−i/√(9 − x²)`.
pub(crate) struct RealVariable {
    x: ExprId,
    /// The ends of the interval; `None` for the whole line.
    ends: Option<(ExprId, ExprId)>,
    reals: AssumptionCache,
}

/// What [`RealVariable::is_real`] has to show about a part of its argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Need {
    Real,
    NonNegative,
}

impl RealVariable {
    /// The symbol `x` on the whole real line, or on the part of it where its
    /// declaration (`positive`) puts it.
    pub(crate) fn on_the_line(arena: &Arena, x: ExprId) -> Self {
        let mut reals = AssumptionCache::new();
        if let ExprNode::Symbol(s) = *arena.node(x) {
            let mut declared = arena.symbol_assumptions(s);
            declared.known_true |= Props::REAL;
            declared.normalize_declared();
            if !declared.is_contradictory() {
                reals.set_symbol_assumptions(x, declared);
            }
        }
        RealVariable {
            x,
            ends: None,
            reals,
        }
    }

    /// The symbol `x` on `[lo, hi]` (an end may be infinite).
    pub(crate) fn between(arena: &Arena, x: ExprId, lo: ExprId, hi: ExprId) -> Self {
        RealVariable {
            ends: Some((lo, hi)),
            ..Self::on_the_line(arena, x)
        }
    }

    /// Is `e` proved real at every value of the variable where it is defined?
    /// Sums, products, integer powers and the functions that are real on the
    /// reals (`exp`, `sin`, `tan`, `atan`, `|·|`, …) of real parts; a root or
    /// a logarithm of a part proved non-negative; constants by
    /// [`constant_realness_as_declared`].  `false` is no proof of the contrary.
    pub(crate) fn is_real(&mut self, arena: &mut Arena, e: ExprId) -> bool {
        self.shows(arena, e, Need::Real)
    }

    /// Is `e` proved real and not negative, in the same sense?
    pub(crate) fn is_nonnegative(&mut self, arena: &mut Arena, e: ExprId) -> bool {
        self.shows(arena, e, Need::NonNegative)
    }

    /// Is `e` proved real and not positive, in the same sense?
    pub(crate) fn is_nonpositive(&mut self, arena: &mut Arena, e: ExprId) -> bool {
        if let ExprNode::Ln(a) = *arena.node(e) {
            // `ln a ≤ 0` for `0 ≤ a ≤ 1`.
            let one = arena.one();
            let below_one = arena.sub(one, a);
            return self.is_nonnegative(arena, a) && self.is_nonnegative(arena, below_one);
        }
        let minus_e = arena.neg(e);
        let minus_e = crate::transforms::expand::expand(arena, minus_e);
        self.is_nonnegative(arena, minus_e)
    }

    fn shows(&mut self, arena: &mut Arena, e: ExprId, need: Need) -> bool {
        let mut stack = vec![(e, need)];
        let mut seen = rustc_hash::FxHashSet::default();
        while let Some((id, need)) = stack.pop() {
            if !seen.insert((id, need)) {
                continue;
            }
            if !walk::contains(arena, id, self.x) {
                let known = match need {
                    Need::Real => Truth::from(constant_realness_as_declared(
                        arena,
                        id,
                        30,
                        &mut self.reals,
                    ))
                    .is_true(),
                    Need::NonNegative => self.constant_nonnegative(arena, id),
                };
                if !known {
                    return false;
                }
                continue;
            }
            let fact = match need {
                Need::Real => Props::REAL,
                Need::NonNegative => Props::NONNEGATIVE,
            };
            if Truth::from(self.reals.query(arena, id, fact)).is_true() {
                continue;
            }
            if need == Need::NonNegative
                && (self.polynomial_nonnegative(arena, id) || self.quotient_nonnegative(arena, id))
            {
                continue;
            }
            match (arena.node(id).clone(), need) {
                (ExprNode::Abs(_), _) => {}
                (ExprNode::Re(_) | ExprNode::Im(_) | ExprNode::Arg(_), Need::Real) => {}
                (ExprNode::Add(children) | ExprNode::Mul(children), _) => {
                    stack.extend(children.into_iter().map(|c| (c, need)));
                }
                (ExprNode::Min(children) | ExprNode::Max(children), Need::Real) => {
                    stack.extend(children.into_iter().map(|c| (c, need)));
                }
                (ExprNode::Pow(b, n), _) => match arena.as_num(n) {
                    Some(q) if q.is_integer() => {
                        let even = (q.trunc() % 2i32).is_zero();
                        stack.push((b, if even { Need::Real } else { need }));
                    }
                    Some(_) => stack.push((b, Need::NonNegative)),
                    None => stack.extend([(b, Need::NonNegative), (n, Need::Real)]),
                },
                (ExprNode::Exp(a) | ExprNode::Cosh(a), _) => stack.push((a, Need::Real)),
                (
                    ExprNode::Neg(a)
                    | ExprNode::Sin(a)
                    | ExprNode::Cos(a)
                    | ExprNode::Tan(a)
                    | ExprNode::Sinh(a)
                    | ExprNode::Tanh(a)
                    | ExprNode::Atan(a)
                    | ExprNode::Asinh(a)
                    | ExprNode::Erf(a)
                    | ExprNode::Erfc(a)
                    | ExprNode::Gamma(a)
                    | ExprNode::Si(a)
                    | ExprNode::Sign(a)
                    | ExprNode::Heaviside(a)
                    | ExprNode::Floor(a)
                    | ExprNode::Ceiling(a),
                    Need::Real,
                ) => stack.push((a, Need::Real)),
                (ExprNode::Ln(a), Need::Real) => stack.push((a, Need::NonNegative)),
                (ExprNode::Ln(a), Need::NonNegative) => {
                    // `ln a ≥ 0` for `a ≥ 1`.
                    let one = arena.one();
                    stack.push((arena.sub(a, one), Need::NonNegative));
                }
                _ => return false,
            }
        }
        true
    }

    /// (Also a polynomial in a declared symbol.)
    fn constant_nonnegative(&mut self, arena: &mut Arena, c: ExprId) -> bool {
        Truth::from(self.reals.query(arena, c, Props::NONNEGATIVE)).is_true()
            || (walk::free_symbols(arena, c).is_empty()
                && crate::poly::algebraic::sign_checked(arena, c).is_some_and(|s| s >= 0))
    }

    /// Is `q`, a polynomial in the variable, non-negative wherever the variable
    /// runs?  An interval becomes `t ≥ 0` (`x = lo + t`, `x = hi − t`, or `x =
    /// (lo + hi·t)/(1 + t)` times the power of `1 + t` that clears it).  Then the
    /// assumption system decides for rational coefficients (Sturm); otherwise
    /// coefficients in `t` that are all non-negative do (`x² − a²` on `[a, 2a]` is
    /// `2a²·t + 3a²·t²`), and on the whole line the discriminant of a quadratic.
    fn polynomial_nonnegative(&mut self, arena: &mut Arena, q: ExprId) -> bool {
        let Some(coeffs) = self.coefficients(arena, q, self.x) else {
            return false;
        };
        let finite = |arena: &Arena, e: ExprId| {
            (!matches!(arena.node(e), ExprNode::Infinity | ExprNode::NegInfinity)).then_some(e)
        };
        let (lo, hi) = match self.ends {
            None => (None, None),
            Some((lo, hi)) => (finite(arena, lo), finite(arena, hi)),
        };
        let line = lo.is_none() && hi.is_none();
        let declared = Assumptions::default().with(if line {
            Assumption::Real
        } else {
            Assumption::NonNegative
        });
        let mut avoid = vec![q];
        avoid.extend(lo.into_iter().chain(hi));
        let t = arena.fresh_internal_symbol("__rv", declared, &avoid);
        let one = arena.one();
        let (u, w) = match (lo, hi) {
            (None, None) => (t, one),
            (Some(lo), None) => (arena.add(&[lo, t]), one),
            (None, Some(hi)) => (arena.sub(hi, t), one),
            (Some(lo), Some(hi)) => {
                let far = arena.mul(&[hi, t]);
                (arena.add(&[lo, far]), arena.add(&[one, t]))
            }
        };
        let mut terms = Vec::with_capacity(coeffs.len());
        for (k, &c) in coeffs.iter().enumerate() {
            let (i, j) = (
                arena.int(k as i64),
                arena.int((coeffs.len() - 1 - k) as i64),
            );
            let (ui, wj) = (arena.pow(u, i), arena.pow(w, j));
            terms.push(arena.mul(&[c, ui, wj]));
        }
        let moved = arena.add(&terms);
        let moved = crate::transforms::expand::expand(arena, moved);
        let moved = crate::transforms::eval::eval(arena, moved);
        if self.constant_nonnegative(arena, moved) {
            return true;
        }
        let Some(coeffs) = self.coefficients(arena, moved, t) else {
            return false;
        };
        if !line {
            return coeffs
                .into_iter()
                .all(|c| self.constant_nonnegative(arena, c));
        }
        let [c, b, a] = coeffs[..] else {
            return false;
        };
        // 4ac − b² ≥ 0, a ≥ 0, c ≥ 0.
        let (four, two) = (arena.int(4), arena.int(2));
        let ac = arena.mul(&[four, a, c]);
        let b2 = arena.pow(b, two);
        let d = arena.sub(ac, b2);
        let d = crate::transforms::eval::eval(arena, d);
        [a, c, d]
            .into_iter()
            .all(|v| self.constant_nonnegative(arena, v))
    }

    /// Is `q = n/d` with polynomials `n`, `d` non-negative where it is defined:
    /// both of one sign (`4/x² − 1` is `(4 − x²)/x²`)?
    fn quotient_nonnegative(&mut self, arena: &mut Arena, q: ExprId) -> bool {
        let terms = match arena.node(q) {
            ExprNode::Add(children) if children.len() <= QUOTIENT_MAX_TERMS => children.to_vec(),
            ExprNode::Mul(_) => vec![q],
            _ => return false,
        };
        let (mut n, mut d) = (arena.zero(), arena.one());
        for t in terms {
            let (tn, td) = crate::poly::polybridge::as_numer_denom(arena, t);
            let (left, right) = (arena.mul(&[n, td]), arena.mul(&[tn, d]));
            n = arena.add(&[left, right]);
            d = arena.mul(&[d, td]);
        }
        if !walk::contains(arena, d, self.x) {
            return false;
        }
        [false, true].into_iter().any(|minus| {
            [n, d].into_iter().all(|e| {
                let e = if minus { arena.neg(e) } else { e };
                self.polynomial_nonnegative(arena, e)
            })
        })
    }

    fn coefficients(&self, arena: &mut Arena, q: ExprId, x: ExprId) -> Option<Vec<ExprId>> {
        // A polynomial as written: nothing is expanded for the others.
        let polynomial = walk::post_order_ids(arena, q).into_iter().all(|id| {
            !walk::contains(arena, id, x)
                || match arena.node(id) {
                    ExprNode::Symbol(_)
                    | ExprNode::Add(_)
                    | ExprNode::Mul(_)
                    | ExprNode::Neg(_) => true,
                    ExprNode::Pow(b, n) => {
                        walk::contains(arena, *b, x)
                            && arena.as_num(*n).is_some_and(|n| {
                                n.is_integer() && *n >= Q::one() && *n <= RADICAND_MAX_DEGREE
                            })
                    }
                    _ => false,
                }
        });
        if !polynomial {
            return None;
        }
        crate::transforms::solve::symbolic_poly_coeffs(arena, q, x)
            .filter(|c| !c.is_empty() && c.len() <= RADICAND_MAX_DEGREE + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which arguments of a logarithm are real for every real `x` (`None`), or
    /// for every `x` of an interval.  Oracle: the domains of the roots and
    /// logarithms, by hand.
    #[test]
    fn real_for_every_value_of_the_variable() {
        let ctx = crate::api::context::Context::new();
        ctx.symbol_with("a", &[Assumption::Positive]).unwrap();
        ctx.symbol_with("r", &[Assumption::Real]).unwrap();
        ctx.symbol_with("p", &[Assumption::Positive]).unwrap();
        let line = None;
        let cases = [
            ("x - 2", "x", line, true),
            ("(x^2 + 1)/(x - r)", "x", line, true),
            ("tan(x/2) + 1/cos(x)", "x", line, true),
            ("x + c", "x", line, false),
            ("x + sqrt(x^2 + 9)", "x", line, true),
            ("x + sqrt(x^2 - 9)", "x", line, false),
            ("x + sqrt(x^2 + x + 1)", "x", line, true),
            ("x + sqrt(x^2 - sqrt(2)*x + 1)", "x", line, true),
            ("x + sqrt(x^2 + r*x + r^2)", "x", line, true),
            ("x + sqrt(x^2 - r^2)", "x", line, false),
            ("sqrt(x) + 1", "x", line, false),
            ("ln(x)", "x", line, false),
            ("ln(abs(x))", "x", line, true),
            ("sqrt(exp(x) + 1) - 1", "x", line, true),
            ("asin(x)", "x", line, false),
            // `p` is declared positive.
            ("sqrt(p) - 1", "p", line, true),
            ("ln(p)", "p", line, true),
            ("p - sqrt(p - 1)", "p", line, false),
            ("x + sqrt(x^2 - 9)", "x", Some(("4", "5")), true),
            ("x + sqrt(x^2 - 9)", "x", Some(("-oo", "-3")), true),
            ("x + sqrt(x^2 - 9)", "x", Some(("2", "5")), false),
            ("x + sqrt(x^2 - 3)", "x", Some(("sqrt(3)", "6")), true),
            ("x + sqrt(x^2 - a^2)", "x", Some(("a", "2*a")), true),
            ("x + sqrt(x^2 - a^2)", "x", Some(("-2*a", "-a")), true),
            ("x + sqrt(x^2 - a^2)", "x", Some(("0", "2*a")), false),
            ("1/x + sqrt(a^2 - x^2)", "x", Some(("0", "a")), true),
            ("2/x + sqrt(4/x^2 - 1)", "x", Some(("-2", "-1")), true),
            (
                "2/x + sqrt(2/x^2 - 1)",
                "x",
                Some(("-sqrt(2)", "-1/2")),
                true,
            ),
            ("2/x + sqrt(4/x^2 - 1)", "x", Some(("-3", "-1")), false),
            ("sqrt((x + 1)/(x - 1))", "x", Some(("-5", "-2")), true),
            ("sqrt((x + 1)/(x - 1))", "x", Some(("-5", "2")), false),
            ("ln(ln(x))", "x", Some(("1", "2")), true),
            ("ln(ln(x))", "x", Some(("1/2", "2")), false),
        ];
        for (src, x, range, expected) in cases {
            let e = ctx.parse(src).unwrap().id();
            let x = ctx.symbol(x).id();
            let ends = range.map(|(lo, hi)| [lo, hi].map(|t| ctx.parse(t).unwrap().id()));
            let got = ctx.with_arena_mut(|a| {
                let mut v = match ends {
                    None => RealVariable::on_the_line(a, x),
                    Some([lo, hi]) => RealVariable::between(a, x, lo, hi),
                };
                v.is_real(a, e)
            });
            assert_eq!(got, expected, "{src} on {range:?}");
        }
    }
}
