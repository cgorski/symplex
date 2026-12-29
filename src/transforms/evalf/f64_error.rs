//! The rounding of an integrand compiled to `f64` (part of [`evalf`](super)).
//!
//! An adaptive `f64` quadrature estimates the error of its *rule*; that the
//! `f64` integrand is the integrand nobody asked up to 0.60.1.  Where double
//! precision absorbs or cancels it is not: `(x + 10²⁰)³ − 3·10²⁰x² −
//! 3·10⁴⁰x − 10⁶⁰` (`x³`) integrated over `[0, 1]` to `−1.5·10⁴⁰`, and
//! `Heaviside(√(x + 10³⁰) − √(10³⁰ + 1/3))` to `0.5` (it is `2/3`).
//!
//! [`Evaluator`] computes the integrand at an `f64` point together with a
//! running bound of the distance to its exact value: the operands' bounds
//! times the derivative (or the exact growth of the operation over the
//! operand's interval where that is as cheap), plus the rounding of the
//! operation itself.  A condition whose argument is smaller than its bound is
//! *undecided*: the value's bound is then the jump, the largest distance to
//! the value of a branch that can hold.  [`integrated_bound`] adds the bound
//! up over the range, at the nodes of a run and at points graded towards
//! every cut, so that
//!
//! * absorption and cancellation weigh what they move in the integral,
//! * a condition undecided at an isolated node costs the node's cell times the
//!   jump, and one decided by rounding noise everywhere costs all of it,
//! * a kink that rounding moved costs the zone in which the condition is
//!   undecided times the jump: the quadrature was split at a place inside that
//!   zone, not at the kink.
//!
//! The compiled program is not modelled (it shares subexpressions, folds
//! constants, sums in its own order): at every point the distance between its
//! value and the evaluator's is part of the bound.
//!
//! These are `f64` numbers judging `f64` numbers, added up over a sample of
//! the range: an estimate that takes every rounding at its largest and with
//! the same sign (that is its margin), no proof.  It decides one thing only, that a run is
//! *not* served.

use super::*;
use crate::base::truth::Truth;
use crate::output::codegen::numeric_rt as rt;

/// Half an ulp of 1: the relative rounding of one operation.
const U: f64 = f64::EPSILON / 2.0;
/// What an operation loses below the normal range.
const TINY: f64 = 4.0 * 5e-324;
/// Relative rounding of `exp`, `ln`, `pow`, `sin` and `cos` of `std` (glibc's
/// table of errors and Apple's: below one ulp).
const LIBM: f64 = 2.0 * U;
/// Relative rounding of its other functions (two ulps by the same tables).
const LIBM_OTHER: f64 = 4.0 * U;
/// Relative rounding of a special function of the embedded runtime: its
/// accuracy table states at most `2.1·10⁻¹⁵` (`numeric_rt`), `19·U`.
const SPECIAL: f64 = 64.0 * U;
/// A constant part known less accurately than this is evaluated by `evalf`.
const CONSTANT_BITS: f64 = 1.0 / (1u64 << 40) as f64;
/// What a value written `±∞` exceeds: `f64::MAX` less the factors down to
/// `2⁻²⁴` (a coefficient) that leave it "beyond the range".
const BEYOND: f64 = f64::MAX / (1u64 << 24) as f64;
/// The digits to which constant terms that cancel each other are evaluated.
const TERM_DIGITS: u32 = 40;
/// The nodes of a run at which the bound is evaluated in one round (twice as
/// many in the first, see [`at_nodes`]).  An integrand of
/// 20 nodes costs about half a microsecond per point.
const SAMPLE: usize = 128;
/// Rounds of [`at_nodes`]: an ordinary integrand needs one or two; beside a
/// feature of width `10⁻¹¹` a few.
const ROUNDS: usize = 8;
/// Next to a pole inside the rounding of its argument (`|x − 1/3|^(−1/10)` an
/// ulp from `1/3`) the integrand's own size, this many times, is its bound:
/// `∫₀^δ x^(−α) dx = δ·δ^(−α)/(1 − α)`.
const POLE: f64 = 16.0;

/// A value and a bound of its error.  `v = ±∞` with `e = 0` stands for a
/// value beyond [`BEYOND`]; `v = NaN` for one nothing is known of; a finite
/// `v` with `e = ∞` for a pole within the rounding of its argument.
#[derive(Clone, Copy, Debug)]
struct Val {
    v: f64,
    e: f64,
}

const UNKNOWN: Val = Val {
    v: f64::NAN,
    e: f64::INFINITY,
};

impl Val {
    fn exact(v: f64) -> Val {
        Val { v, e: 0.0 }
    }

    /// `v` with the bound `e` and the relative rounding `ulps` of `v`.
    fn new(v: f64, e: f64, ulps: f64) -> Val {
        let size = v.abs();
        if !size.is_finite() || e.is_nan() {
            return UNKNOWN;
        }
        let lost = if size < f64::MIN_POSITIVE { TINY } else { 0.0 };
        Val {
            v,
            e: e + ulps * size + lost,
        }
    }

    /// As [`Val::new`], for a function of bounded values: nothing is known
    /// when the bound is not finite.
    fn known(v: f64, e: f64, ulps: f64) -> Val {
        if e.is_finite() {
            Val::new(v, e, ulps)
        } else {
            UNKNOWN
        }
    }

    /// Is a constant known to less than [`CONSTANT_BITS`]?
    fn is_rough(self) -> bool {
        self.v.is_nan() || self.e > CONSTANT_BITS * self.v.abs()
    }

    /// Is the sign (or the exact 0) certain?
    fn decided(self) -> bool {
        self.v.abs() > self.e || self.e == 0.0
    }

    /// A truth value: is it certain?
    fn truth(self) -> Truth {
        if self.decided() && !self.v.is_nan() {
            Truth::from_bool(self.v != 0.0)
        } else {
            Truth::Unknown
        }
    }

    /// `computed`, undecided unless `known`.
    fn of_truth(known: bool, computed: bool) -> Val {
        Val {
            v: if computed { 1.0 } else { 0.0 },
            e: if known { 0.0 } else { 1.0 },
        }
    }
}

/// One operation of the integrand on the values of earlier steps.
#[derive(Clone, Copy, Debug)]
enum Op {
    Var,
    Constant(Val),
    Add,
    /// `e^{first} − 1 + …`, compiled to `exp_m1`.
    AddExpM1,
    Mul,
    Neg,
    Same,
    Zero,
    Pow,
    Exp,
    Ln,
    /// `ln(1 + ·)`, compiled to `ln_1p`.
    Ln1p,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Abs,
    Sign,
    Heaviside,
    Floor,
    Ceiling,
    Min,
    Max,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Not,
    /// Children: value, condition, value, condition, …
    Piecewise,
    /// A smooth function, probed at the ends of its argument's interval.
    Special(fn(f64) -> f64),
    /// As `Special`, monotone: probed on an interval of any width.
    Monotone(fn(f64) -> f64),
    Ordered(fn(i32, f64) -> f64, i32),
    Special2(fn(f64, f64) -> f64),
    Unknown,
}

struct Step {
    op: Op,
    from: usize,
    to: usize,
}

/// The integrand as a list of steps in post-order.
struct Evaluator {
    steps: Vec<Step>,
    kids: Vec<usize>,
}

impl Evaluator {
    /// The steps of `body`, its constant parts evaluated once: in `f64` with
    /// the same bounds, and by `evalf` where those are wide (the compiler
    /// folds them the same way).
    fn new(arena: &Arena, body: ExprId, var: ExprId) -> Evaluator {
        let order = walk::post_order_ids(arena, body);
        let mut place: FxHashMap<ExprId, usize> = FxHashMap::default();
        let mut this = Evaluator {
            steps: Vec::with_capacity(order.len()),
            kids: Vec::with_capacity(2 * order.len()),
        };
        // For every step: `None` when it depends on the variable, its value
        // otherwise, and whether `evalf` was asked for it.
        let mut fixed: Vec<Option<Val>> = Vec::with_capacity(order.len());
        // The node of every step (none for the sum of the constant terms of
        // one).
        let mut nodes: Vec<Option<ExprId>> = Vec::with_capacity(order.len());
        for &id in &order {
            let from = this.kids.len();
            let (op, children) = lower(arena, id, var);
            let mut depends = matches!(op, Op::Var);
            for c in children {
                // (Every child precedes its parent in the post-order.)
                let k = place.get(&c).copied().unwrap_or(usize::MAX);
                depends |= fixed.get(k).is_none_or(Option::is_none);
                this.kids.push(k);
            }
            let to = this.kids.len();
            if depends {
                for i in from..to {
                    let k = this.kids.get(i).copied().unwrap_or(usize::MAX);
                    if let Some(Some(c)) = fixed.get(k).copied()
                        && c.is_rough()
                        && let Some(&Some(child)) = nodes.get(k)
                        && let Some(step) = this.steps.get_mut(k)
                    {
                        let better = constant(arena, child, c);
                        step.op = Op::Constant(better);
                        if let Some(slot) = fixed.get_mut(k) {
                            *slot = Some(better);
                        }
                    }
                }
                if matches!(op, Op::Add)
                    && let Some(group) = this.constant_terms(arena, from, &fixed, &nodes)
                {
                    // Terms that cancel each other are one constant, as the
                    // compiler makes them (`group_constant_parts`).
                    let at = this.steps.len();
                    this.kids.push(at);
                    fixed.push(Some(group));
                    nodes.push(None);
                    this.steps.push(Step {
                        op: Op::Constant(group),
                        from,
                        to: from,
                    });
                }
                let to = this.kids.len();
                fixed.push(None);
                nodes.push(Some(id));
                this.steps.push(Step { op, from, to });
            } else {
                let kids = this.kids.get(from..to).unwrap_or(&[]);
                let value = apply(op, kids, f64::NAN, |k| {
                    fixed.get(k).copied().flatten().unwrap_or(UNKNOWN)
                });
                this.kids.truncate(from);
                fixed.push(Some(value));
                nodes.push(Some(id));
                this.steps.push(Step {
                    op: Op::Constant(value),
                    from,
                    to: from,
                });
            }
            place.insert(id, this.steps.len() - 1);
        }
        // An integrand that is a constant.
        if let Some(Some(c)) = fixed.last().copied()
            && c.is_rough()
            && let Some(step) = this.steps.last_mut()
        {
            step.op = Op::Constant(constant(arena, body, c));
        }
        this
    }

    /// The constant terms of the sum whose children are the kids from `from`
    /// on, when they cancel each other (their `f64` sum is rough): removed
    /// from the kids, and their sum from [`TERM_DIGITS`]-digit values.
    fn constant_terms(
        &mut self,
        arena: &Arena,
        from: usize,
        fixed: &[Option<Val>],
        nodes: &[Option<ExprId>],
    ) -> Option<Val> {
        let value = |k: &usize| fixed.get(*k).copied().flatten();
        let kids = self.kids.get(from..)?;
        let terms: Vec<usize> = kids
            .iter()
            .copied()
            .filter(|k| value(k).is_some())
            .collect();
        let rough = sum(Val::exact(0.0), terms.iter().filter_map(value));
        if terms.len() < 2 || !rough.is_rough() {
            return None;
        }
        let mut total = Ratio::<BigInt>::zero();
        let mut size = 0.0f64;
        for k in &terms {
            let id = nodes.get(*k).copied().flatten()?;
            let term = match arena.as_num(id) {
                Some(r) => r.clone(),
                None => const_value(arena, id, TERM_DIGITS)
                    .ok()
                    .filter(|c| c.to_f64().is_some())?
                    .re_decimal()?
                    .to_ratio(400)?,
            };
            size = size.max(value(k)?.v.abs());
            total += term;
        }
        let v = crate::base::numeric::ratio_to_f64(&total)?;
        let digits = 10f64.powi(1 - i32::try_from(TERM_DIGITS).ok()?);
        let kept: Vec<usize> = kids
            .iter()
            .copied()
            .filter(|k| value(k).is_none())
            .collect();
        self.kids.truncate(from);
        self.kids.extend(kept);
        Some(Val::new(v, terms.len() as f64 * size * digits, U))
    }

    /// The integrand at `t` and the bound of its error; `values` is scratch
    /// (and holds the value of every step afterwards).
    fn at(&self, t: f64, values: &mut Vec<Val>) -> Val {
        values.clear();
        for step in &self.steps {
            let kids = self.kids.get(step.from..step.to).unwrap_or(&[]);
            let value = apply(step.op, kids, t, |k| {
                values.get(k).copied().unwrap_or(UNKNOWN)
            });
            values.push(value);
        }
        values.last().copied().unwrap_or(UNKNOWN)
    }

    /// Is a condition (or an integer part) undecided at the point of `values`?
    fn undecided(&self, values: &[Val]) -> bool {
        self.steps.iter().zip(values).any(|(step, value)| {
            value.e != 0.0
                && matches!(
                    step.op,
                    Op::Sign
                        | Op::Heaviside
                        | Op::Floor
                        | Op::Ceiling
                        | Op::Gt
                        | Op::Ge
                        | Op::Eq
                        | Op::Ne
                )
        })
    }

    /// A bound of the distance between the exact integrand at `point` and
    /// what the quadrature took for it.
    fn error_at(&self, point: &Point, values: &mut Vec<Val>) -> f64 {
        let own = self.at(point.t, values);
        let undecided = self.undecided(values);
        if !undecided && !point.node {
            // Next to a cut, where the run has no node: the rounding of a
            // value it did not use is none of its errors.
            return 0.0;
        }
        if own.e.is_finite() {
            let computed = if point.computed.is_finite() {
                point.computed
            } else {
                own.v
            };
            return own.e + (own.v - computed).abs();
        }
        if undecided {
            // A branch that can hold has no value here (`√(x − 1/3)` an ulp
            // below 1/3): the jump is at most twice the largest value.
            2.0 * point.largest
        } else if own.v.is_nan() {
            f64::INFINITY
        } else {
            POLE * point.computed.abs()
        }
    }
}

/// A point at which the bound is evaluated.
struct Point {
    t: f64,
    /// The compiled integrand there.
    computed: f64,
    /// Did the run evaluate there?
    node: bool,
    /// The largest value of the compiled integrand around a cut, or of all.
    largest: f64,
}

/// A constant part of the integrand from the certified evaluator, or `rough`
/// (its `f64` value) where that has none.
fn constant(arena: &Arena, id: ExprId, rough: Val) -> Val {
    if matches!(
        arena.node(id),
        ExprNode::Num(_)
            | ExprNode::Infinity
            | ExprNode::NegInfinity
            | ExprNode::BoolTrue
            | ExprNode::BoolFalse
            | ExprNode::Gt(..)
            | ExprNode::Ge(..)
            | ExprNode::Eq_(..)
            | ExprNode::Ne(..)
            | ExprNode::And(_)
            | ExprNode::Or(_)
            | ExprNode::Not(_)
    ) {
        return rough;
    }
    match evalf_f64(arena, id) {
        // 0 is what `evalf` returns within `2⁻⁶⁰`.
        Ok(v) if v.abs() > 0.0 => Val::new(v, 0.0, 16.0 * U),
        Ok(v) if v.is_finite() => Val {
            v,
            e: (-60f64).exp2(),
        },
        _ => rough,
    }
}

/// The operation at `id` and the children it takes.
fn lower(arena: &Arena, id: ExprId, var: ExprId) -> (Op, Vec<ExprId>) {
    let is = |c: ExprId, n: i32| {
        arena
            .as_num(c)
            .is_some_and(|r| *r == Ratio::from_integer(BigInt::from(n)))
    };
    let neg_one =
        |c: ExprId| is(c, -1) || matches!(arena.node(c), ExprNode::Neg(inner) if is(*inner, 1));
    let constant = |v: f64| (Op::Constant(Val::new(v, 0.0, U)), Vec::new());
    match arena.node(id) {
        ExprNode::Num(n) => {
            let r = arena.num(*n);
            let value = match crate::base::numeric::ratio_to_f64(r) {
                Some(v) => {
                    // Exact when it is an integer or a binary fraction of at
                    // most 53 bits.
                    let binary = r.numer().bits() <= 53
                        && r.denom().bits() <= 1000
                        && r.denom().trailing_zeros().unwrap_or(0) + 1 == r.denom().bits();
                    if binary {
                        Val::exact(v)
                    } else {
                        Val::new(v, 0.0, U)
                    }
                }
                None => Val::exact(if r.numer().sign() == num_bigint::Sign::Minus {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }),
            };
            (Op::Constant(value), Vec::new())
        }
        ExprNode::Symbol(_) if id == var => (Op::Var, Vec::new()),
        ExprNode::Pi => constant(std::f64::consts::PI),
        ExprNode::E => constant(std::f64::consts::E),
        ExprNode::EulerGamma => constant(rt::EULER_GAMMA_F64),
        ExprNode::Catalan => constant(rt::CATALAN_F64),
        ExprNode::GoldenRatio => constant(rt::GOLDEN_RATIO_F64),
        ExprNode::Infinity => (Op::Constant(Val::exact(f64::INFINITY)), Vec::new()),
        ExprNode::NegInfinity => (Op::Constant(Val::exact(f64::NEG_INFINITY)), Vec::new()),
        ExprNode::BoolTrue => (Op::Constant(Val::exact(1.0)), Vec::new()),
        ExprNode::BoolFalse => (Op::Constant(Val::exact(0.0)), Vec::new()),
        ExprNode::PhysicalConstant(_, value) => (Op::Same, vec![*value]),
        ExprNode::Add(children) => {
            // (As the compiler does.)
            let exp = children.iter().find_map(|&c| match arena.node(c) {
                ExprNode::Exp(inner) => Some((c, *inner)),
                _ => None,
            });
            let one = children.iter().copied().find(|&c| neg_one(c));
            if let (Some((e, inner)), Some(one)) = (exp, one) {
                let rest = children.iter().copied().filter(|&c| c != e && c != one);
                return (Op::AddExpM1, std::iter::once(inner).chain(rest).collect());
            }
            (Op::Add, children.to_vec())
        }
        ExprNode::Mul(children) => (Op::Mul, children.to_vec()),
        ExprNode::Min(children) => (Op::Min, children.to_vec()),
        ExprNode::Max(children) => (Op::Max, children.to_vec()),
        ExprNode::And(children) => (Op::And, children.to_vec()),
        ExprNode::Or(children) => (Op::Or, children.to_vec()),
        ExprNode::Not(x) => (Op::Not, vec![*x]),
        ExprNode::Gt(a, b) => (Op::Gt, vec![*a, *b]),
        ExprNode::Ge(a, b) => (Op::Ge, vec![*a, *b]),
        ExprNode::Eq_(a, b) => (Op::Eq, vec![*a, *b]),
        ExprNode::Ne(a, b) => (Op::Ne, vec![*a, *b]),
        ExprNode::Piecewise(branches) => (
            Op::Piecewise,
            branches.iter().flat_map(|&(v, c)| [v, c]).collect(),
        ),
        ExprNode::Pow(a, b) => (Op::Pow, vec![*a, *b]),
        ExprNode::Neg(x) => (Op::Neg, vec![*x]),
        ExprNode::Re(x) => (Op::Same, vec![*x]),
        ExprNode::Im(x) => (Op::Zero, vec![*x]),
        ExprNode::Exp(x) => (Op::Exp, vec![*x]),
        ExprNode::Ln(x) => {
            if let Some(u) = crate::output::codegen::abs_gamma_arg(arena, *x) {
                return (Op::Special(rt::lgamma), vec![u]);
            }
            if let ExprNode::Add(children) = arena.node(*x)
                && let [a, b] = children[..]
            {
                if is(a, 1) {
                    return (Op::Ln1p, vec![b]);
                }
                if is(b, 1) {
                    return (Op::Ln1p, vec![a]);
                }
            }
            (Op::Ln, vec![*x])
        }
        ExprNode::Sin(x) => (Op::Sin, vec![*x]),
        ExprNode::Cos(x) => (Op::Cos, vec![*x]),
        ExprNode::Tan(x) => (Op::Tan, vec![*x]),
        ExprNode::Asin(x) => (Op::Asin, vec![*x]),
        ExprNode::Acos(x) => (Op::Acos, vec![*x]),
        ExprNode::Atan(x) => (Op::Atan, vec![*x]),
        ExprNode::Atan2(y, x) => (Op::Atan2, vec![*y, *x]),
        ExprNode::Sinh(x) => (Op::Sinh, vec![*x]),
        ExprNode::Cosh(x) => (Op::Cosh, vec![*x]),
        ExprNode::Tanh(x) => (Op::Tanh, vec![*x]),
        ExprNode::Asinh(x) => (Op::Asinh, vec![*x]),
        ExprNode::Acosh(x) => (Op::Acosh, vec![*x]),
        ExprNode::Atanh(x) => (Op::Atanh, vec![*x]),
        ExprNode::Abs(x) => (Op::Abs, vec![*x]),
        ExprNode::Sign(x) => (Op::Sign, vec![*x]),
        ExprNode::Heaviside(x) => (Op::Heaviside, vec![*x]),
        ExprNode::Floor(x) => (Op::Floor, vec![*x]),
        ExprNode::Ceiling(x) => (Op::Ceiling, vec![*x]),
        ExprNode::Gamma(x) => (Op::Special(rt::gamma), vec![*x]),
        ExprNode::LogGamma(x) => (Op::Special(rt::loggamma), vec![*x]),
        ExprNode::Digamma(x) => (Op::Special(rt::digamma), vec![*x]),
        ExprNode::Erf(x) => (Op::Monotone(rt::erf), vec![*x]),
        ExprNode::Erfc(x) => (Op::Monotone(rt::erfc), vec![*x]),
        ExprNode::LambertW(x) => (Op::Special(rt::lambert_w0), vec![*x]),
        ExprNode::Si(x) => (Op::Special(rt::sin_integral), vec![*x]),
        ExprNode::Ci(x) => (Op::Special(rt::cos_integral), vec![*x]),
        ExprNode::Ei(x) => (Op::Special(rt::exp_integral_ei), vec![*x]),
        ExprNode::Li(x) => (Op::Special(rt::log_integral), vec![*x]),
        ExprNode::Factorial(x) => (Op::Special(rt::factorial), vec![*x]),
        ExprNode::Beta(a, b) => (Op::Special2(rt::beta), vec![*a, *b]),
        ExprNode::Binomial(n, k) => (Op::Special2(rt::binomial), vec![*n, *k]),
        ExprNode::Lib(f, args) => library(arena, *f, args),
        _ => (Op::Unknown, Vec::new()),
    }
}

/// The library functions the compiler knows.
fn library(arena: &Arena, f: LibFn, args: &[ExprId]) -> (Op, Vec<ExprId>) {
    let ordered: Option<fn(i32, f64) -> f64> = match f {
        LibFn::BesselJ => Some(rt::bessel_j),
        LibFn::BesselY => Some(rt::bessel_y),
        LibFn::BesselI => Some(rt::bessel_i),
        LibFn::BesselK => Some(rt::bessel_k),
        LibFn::Legendre => Some(rt::legendre_p),
        LibFn::ChebyshevT => Some(rt::chebyshev_t),
        LibFn::ChebyshevU => Some(rt::chebyshev_u),
        LibFn::Hermite => Some(rt::hermite_h),
        LibFn::Laguerre => Some(rt::laguerre_l),
        _ => None,
    };
    if let (Some(function), &[order, x]) = (ordered, args) {
        let n = arena
            .as_num(order)
            .filter(|r| r.is_integer())
            .and_then(|r| num_traits::ToPrimitive::to_i32(r.numer()));
        return n.map_or((Op::Unknown, Vec::new()), |n| {
            (Op::Ordered(function, n), vec![x])
        });
    }
    let unary: Option<fn(f64) -> f64> = match f {
        LibFn::Fibonacci => Some(rt::fibonacci),
        LibFn::Lucas => Some(rt::lucas),
        LibFn::Harmonic => Some(rt::harmonic),
        LibFn::Factorial2 => Some(rt::factorial2),
        LibFn::ErfInv => Some(rt::erfinv),
        LibFn::ErfcInv => Some(rt::erfcinv),
        LibFn::Erfi => Some(rt::erfi),
        LibFn::Shi => Some(rt::sinh_integral),
        LibFn::Chi => Some(rt::cosh_integral),
        LibFn::FresnelS => Some(rt::fresnel_s),
        LibFn::FresnelC => Some(rt::fresnel_c),
        LibFn::EllipticK => Some(rt::elliptic_k),
        LibFn::EllipticE => Some(rt::elliptic_e),
        _ => None,
    };
    if let (Some(function), &[x]) = (unary, args) {
        return (Op::Special(function), vec![x]);
    }
    match (f, args) {
        (LibFn::LambertW, &[x, ..]) => {
            match crate::output::codegen::lambert_rt_helper(arena, args) {
                Ok("lambert_wm1") => (Op::Special(rt::lambert_wm1), vec![x]),
                Ok(_) => (Op::Special(rt::lambert_w0), vec![x]),
                Err(_) => (Op::Unknown, Vec::new()),
            }
        }
        (LibFn::RisingFactorial, &[x, n]) => (Op::Special2(rt::rising_factorial), vec![x, n]),
        (LibFn::FallingFactorial, &[x, n]) => (Op::Special2(rt::falling_factorial), vec![x, n]),
        _ => (Op::Unknown, Vec::new()),
    }
}

/// `op` on the values `of` its children `kids`, at `t`.
fn apply(op: Op, kids: &[usize], t: f64, of: impl Fn(usize) -> Val) -> Val {
    let arg = |i: usize| kids.get(i).map_or(UNKNOWN, |&k| of(k));
    let a = arg(0);
    // The least size the argument can have.
    let least = |x: Val| (x.v.abs() - x.e).max(0.0);
    match op {
        Op::Var => Val::exact(t),
        Op::Constant(value) => value,
        Op::Unknown => UNKNOWN,
        Op::Same => a,
        Op::Zero => Val::exact(0.0),
        Op::Neg => Val { v: -a.v, e: a.e },
        Op::Abs => Val {
            v: a.v.abs(),
            e: a.e,
        },
        Op::Add => sum(Val::exact(0.0), kids.iter().map(|&k| of(k))),
        Op::AddExpM1 => {
            let v = a.v.exp_m1();
            let first = if v.is_infinite() {
                beyond(v, a)
            } else {
                Val::known(v, grown((v + 1.0).abs(), a), LIBM_OTHER)
            };
            sum(first, kids.iter().skip(1).map(|&k| of(k)))
        }
        Op::Mul => product(kids.iter().map(|&k| of(k))),
        Op::Pow => power(a, arg(1)),
        Op::Exp => {
            if a.v == f64::NEG_INFINITY {
                return Val { v: 0.0, e: TINY };
            }
            let v = a.v.exp();
            if v.is_infinite() {
                return beyond(v, a);
            }
            // (`e^{−10⁻³⁰}` is 1 to its own argument, not to an ulp.)
            Val::known(v, grown(v, a), LIBM.min(2.0 * a.v.abs()))
        }
        Op::Ln => {
            if a.v <= 0.0 && a.e == 0.0 {
                return UNKNOWN;
            }
            let v = a.v.abs().ln();
            if a.v > a.e {
                Val::known(v, -(-a.e / a.v).ln_1p(), LIBM)
            } else if v.is_finite() && a.e.is_finite() {
                Val {
                    v,
                    e: f64::INFINITY,
                }
            } else {
                UNKNOWN
            }
        }
        Op::Ln1p => {
            let base = 1.0 + a.v;
            if base > a.e {
                Val::known(a.v.ln_1p(), -(-a.e / base).ln_1p(), LIBM)
            } else {
                UNKNOWN
            }
        }
        Op::Sin | Op::Cos => {
            let v = if matches!(op, Op::Sin) {
                a.v.sin()
            } else {
                a.v.cos()
            };
            let ulps = if matches!(op, Op::Sin) {
                LIBM
            } else {
                LIBM.min(a.v * a.v)
            };
            Val::new(v, a.e.min(2.0), ulps)
        }
        Op::Tan => {
            let v = a.v.tan();
            let slope = 1.0 + v * v;
            // (Up to a tenth of the distance to the pole.)
            if a.e * slope.sqrt() < 0.1 {
                Val::known(v, 1.3 * a.e * slope, LIBM_OTHER)
            } else {
                UNKNOWN
            }
        }
        Op::Asin | Op::Acos => {
            let v = if matches!(op, Op::Asin) {
                a.v.asin()
            } else {
                a.v.acos()
            };
            let far = a.v.abs() + a.e;
            let room = (1.0 - far) * (1.0 + far);
            // Next to ±1 the modulus of continuity, `π·√(d/2)`.
            let steep = 2.3 * a.e.sqrt();
            let e = if room > 0.0 {
                (a.e / room.sqrt()).min(steep)
            } else {
                steep
            };
            Val::known(v, e, LIBM_OTHER)
        }
        Op::Atan => {
            let m = least(a);
            Val::new(a.v.atan(), (a.e / (1.0 + m * m)).min(3.2), LIBM_OTHER)
        }
        Op::Atan2 => {
            let x = arg(1);
            let r = a.v.hypot(x.v);
            let moved = a.e.hypot(x.e);
            let v = a.v.atan2(x.v);
            // The cut: the left half of the axis `y = 0`.
            if moved < 0.1 * r && (a.decided() || x.v > 0.0) {
                Val::known(v, 1.2 * moved / r, LIBM_OTHER)
            } else {
                Val::new(v, 6.4, LIBM_OTHER)
            }
        }
        Op::Sinh | Op::Cosh => {
            let v = if matches!(op, Op::Sinh) {
                a.v.sinh()
            } else {
                a.v.cosh()
            };
            if v.is_infinite() {
                beyond(v, a)
            } else {
                Val::known(v, (a.v.abs() + a.e).cosh() * a.e, LIBM_OTHER)
            }
        }
        Op::Tanh => {
            let v = a.v.tanh();
            let m = least(a).min(400.0);
            let moved = (a.e / m.cosh().powi(2)).min(2.0);
            if v.abs() == 1.0 {
                // Saturated: `1 − tanh x < 2e^{−2x}`, far below an ulp.  (Over
                // a range of 10¹⁰ the ulps would add up.)
                Val {
                    v,
                    e: moved + 2.0 * (-2.0 * m).exp(),
                }
            } else {
                Val::new(v, moved, LIBM_OTHER)
            }
        }
        Op::Asinh => {
            let m = least(a);
            Val::known(a.v.asinh(), a.e / (1.0 + m * m).sqrt(), LIBM_OTHER)
        }
        Op::Acosh => {
            let v = a.v.acosh();
            let low = a.v - a.e;
            if low > 1.0 {
                let slope = ((low - 1.0) * (low + 1.0)).sqrt();
                Val::known(v, (a.e / slope).min(2.0 * a.e.sqrt()), LIBM_OTHER)
            } else {
                // `acosh(1 + d) ≤ √(2d)`.
                Val::known(v, 2.0 * a.e.sqrt(), LIBM_OTHER)
            }
        }
        Op::Atanh => {
            let far = a.v.abs() + a.e;
            if far < 1.0 {
                Val::known(a.v.atanh(), a.e / ((1.0 - far) * (1.0 + far)), LIBM_OTHER)
            } else {
                UNKNOWN
            }
        }
        Op::Sign | Op::Heaviside => {
            let step = matches!(op, Op::Heaviside);
            let v = if a.v > 0.0 {
                1.0
            } else if a.v < 0.0 {
                if step { 0.0 } else { -1.0 }
            } else if a.v == 0.0 {
                if step { 0.5 } else { 0.0 }
            } else {
                return UNKNOWN;
            };
            let jump = if step { 1.0 } else { 2.0 };
            Val {
                v,
                e: if a.decided() { 0.0 } else { jump },
            }
        }
        Op::Floor | Op::Ceiling => {
            if !a.v.is_finite() || !a.e.is_finite() {
                return UNKNOWN;
            }
            let round = |x: f64| {
                if matches!(op, Op::Floor) {
                    x.floor()
                } else {
                    x.ceil()
                }
            };
            // (`v ± e` itself rounds: an argument within an ulp of an
            // integer is undecided unless it is exact.)
            let slack = if a.e > 0.0 {
                a.e + 2.0 * U * a.v.abs()
            } else {
                0.0
            };
            Val {
                v: round(a.v),
                e: round(a.v + slack) - round(a.v - slack),
            }
        }
        Op::Min | Op::Max => {
            let mut best = a;
            for i in 1..kids.len() {
                let x = arg(i);
                if x.v.is_nan() || best.v.is_nan() {
                    return UNKNOWN;
                }
                // An operand clear of the other is not chosen: its bound does
                // not count.
                let (small, large) = if x.v < best.v { (x, best) } else { (best, x) };
                let (chosen, other) = if matches!(op, Op::Min) {
                    (small, large)
                } else {
                    (large, small)
                };
                let clear = large.v - small.v > large.e + small.e;
                best = Val {
                    v: chosen.v,
                    e: if clear {
                        chosen.e
                    } else {
                        chosen.e.max(other.e)
                    },
                };
            }
            best
        }
        Op::Gt | Op::Ge | Op::Eq | Op::Ne => {
            let b = arg(1);
            let d = a.v - b.v;
            let computed = match op {
                Op::Gt => a.v > b.v,
                Op::Ge => a.v >= b.v,
                Op::Eq => a.v == b.v,
                _ => a.v != b.v,
            };
            let slack = a.e + b.e;
            let certain = if slack == 0.0 {
                !a.v.is_nan() && !b.v.is_nan()
            } else {
                d.abs() > slack + 2.0 * U * d.abs()
            };
            Val::of_truth(certain, computed)
        }
        Op::Not => Val::of_truth(a.truth().is_known(), a.v == 0.0),
        Op::And | Op::Or => {
            // The value that decides the connective alone.
            let deciding = matches!(op, Op::Or);
            let (mut certain, mut computed) = (true, !deciding);
            for &k in kids {
                let x = of(k);
                let decides = if deciding {
                    x.truth().is_true()
                } else {
                    x.truth().is_false()
                };
                if decides {
                    return Val::of_truth(true, deciding);
                }
                certain &= x.truth().is_known();
                if (x.v != 0.0) == deciding {
                    computed = deciding;
                }
            }
            Val::of_truth(certain, computed)
        }
        Op::Piecewise => {
            // The branches that can hold: up to the first certain one.
            let mut chosen: Option<Val> = None;
            let mut spread = 0.0f64;
            let mut first: Option<Val> = None;
            for &[value, condition] in kids.as_chunks::<2>().0 {
                let (value, condition) = (of(value), of(condition));
                let holds = condition.truth();
                if holds.is_false() {
                    continue;
                }
                let reference = *first.get_or_insert(value);
                spread = spread.max((value.v - reference.v).abs() + value.e);
                if value.v.is_nan() {
                    spread = f64::INFINITY;
                }
                if chosen.is_none() && condition.v != 0.0 {
                    chosen = Some(value);
                }
                if holds.is_true() {
                    break;
                }
            }
            match (chosen, first) {
                (Some(c), Some(f)) => {
                    let e = spread + (c.v - f.v).abs();
                    if e.is_nan() || (e.is_infinite() && c.e.is_finite()) {
                        UNKNOWN
                    } else {
                        Val { v: c.v, e }
                    }
                }
                _ => UNKNOWN,
            }
        }
        Op::Special(f) => probe(f, a, false),
        Op::Monotone(f) => probe(f, a, true),
        Op::Ordered(f, n) => probe(|x| f(n, x), a, false),
        Op::Special2(f) => {
            let b = arg(1);
            let first = probe(|x| f(x, b.v), a, false);
            let second = probe(|y| f(a.v, y), b, false);
            Val::known(first.v, first.e + second.e, 0.0)
        }
    }
}

/// How far `e^{a}` can lie from `v`, its value at the middle of `a`.
fn grown(v: f64, a: Val) -> f64 {
    if a.e < 1.0 {
        v * a.e.exp_m1() + if v > 0.0 { 0.0 } else { TINY }
    } else {
        // (Not less than the distance down.)
        (a.v + a.e).exp() + v
    }
}

/// An exponential whose value `v` overflows, of the argument `a`: beyond the
/// range when the argument's bound does not reach back into it (709 of
/// `ln(f64::MAX) = 709.78`).
fn beyond(v: f64, a: Val) -> Val {
    if a.v.abs() - a.e > 709.0 || (a.v.is_infinite() && a.e == 0.0) {
        Val::exact(v)
    } else {
        UNKNOWN
    }
}

/// `first + x₁ + x₂ + …` from the left.  The rounding of a partial sum is
/// measured, not bounded (Knuth's two-sum is exact): the difference of two
/// neighbouring numbers has none.
fn sum(first: Val, rest: impl Iterator<Item = Val>) -> Val {
    let (mut v, mut e) = (first.v, first.e);
    let mut infinite = v.is_infinite();
    for x in rest {
        let s = v + x.v;
        infinite |= s.is_infinite();
        let part = s - v;
        let rounded = ((v - (s - part)) + (x.v - part)).abs();
        e += x.e + if infinite { 0.0 } else { rounded };
        v = s;
    }
    if infinite && v.is_infinite() && e < f64::MAX {
        // A term beyond the range next to finite ones.
        return Val::exact(v);
    }
    Val::new(v, e, 0.0)
}

/// The product, its size kept apart from its mantissa: neither the order of
/// the factors nor an intermediate beyond the range matters.
fn product(factors: impl Iterator<Item = Val>) -> Val {
    const STEP: i32 = 500;
    let big = 2f64.powi(STEP);
    let (mut v, mut e) = (1.0f64, 0.0f64);
    let mut shift = 0i32;
    let mut beyond = false;
    for x in factors {
        if x.v.is_infinite() {
            beyond = true;
            v *= x.v.signum();
            continue;
        }
        // (`0·∞`: an exact zero times a pole.)
        e = v.abs() * x.e + x.v.abs() * e + e * x.e;
        // (A factor ±1 rounds nothing.)
        let exact = v.abs() == 1.0 || x.v.abs() == 1.0;
        v *= x.v;
        if !exact {
            e += U * v.abs();
        }
        let size = v.abs().max(if e.is_finite() { e } else { 0.0 });
        if size > big {
            v /= big;
            e /= big;
            shift = shift.saturating_add(1);
        } else if size < 1.0 / big && size > 0.0 {
            v *= big;
            e *= big;
            shift = shift.saturating_sub(1);
        }
    }
    if v.is_nan() || e.is_nan() {
        return UNKNOWN;
    }
    for _ in 0..shift.unsigned_abs().min(5) {
        let by = if shift > 0 { big } else { 1.0 / big };
        v *= by;
        e *= by;
    }
    if beyond {
        // (One such coefficient: products of many are not kept count of.)
        return if v.abs() - e > BEYOND / f64::MAX {
            Val::exact(v.signum() * f64::INFINITY)
        } else {
            UNKNOWN
        };
    }
    if v.is_infinite() {
        return if e < v.abs() { Val::exact(v) } else { UNKNOWN };
    }
    Val::new(v, e, 0.0)
}

/// `a^b` for a real power: over the interval of `a` it grows by the factor
/// `(1 ± r)^b`, `r` the relative bound of `a`.
fn power(a: Val, b: Val) -> Val {
    if a.v.is_nan() || !b.v.is_finite() || !b.e.is_finite() {
        return UNKNOWN;
    }
    let size = a.v.abs();
    let integer = b.e == 0.0 && b.v.fract() == 0.0;
    let odd = integer && b.v.abs() < 9e15 && b.v % 2.0 != 0.0;
    let signed = |v: f64| if a.v < 0.0 && odd { -v } else { v };
    let raise = |x: f64| {
        if b.e > 0.0 {
            x.powf(b.v)
        } else if b.v == 2.0 {
            x * x
        } else if b.v == -1.0 {
            1.0 / x
        } else if b.v == 0.5 {
            x.sqrt()
        } else {
            x.powf(b.v)
        }
    };
    if size.is_infinite() {
        return if b.v + b.e < 0.0 {
            Val {
                v: 0.0,
                e: BEYOND.powf(b.v + b.e) + TINY,
            }
        } else if b.v - b.e >= 1.0 {
            Val::exact(signed(f64::INFINITY))
        } else {
            UNKNOWN
        };
    }
    if a.v < 0.0 && !integer && size > a.e {
        return UNKNOWN;
    }
    if size <= a.e || size == 0.0 {
        // The base can be 0.
        let v = signed(raise(size));
        return if b.v > b.e {
            Val::known(v, raise(size + a.e), LIBM)
        } else if b.v == 0.0 && b.e == 0.0 {
            Val::exact(1.0)
        } else if v.is_finite() && a.e.is_finite() {
            Val {
                v,
                e: f64::INFINITY,
            }
        } else {
            UNKNOWN
        };
    }
    let r = a.e / size;
    let stretch = if r < 1e-3 { 1.001 * r } else { -(-r).ln_1p() };
    let mut growth = b.v.abs() * stretch;
    if b.e > 0.0 {
        growth += b.e * (size.ln().abs() + stretch);
    }
    let relative = if growth < 1e-3 {
        1.001 * growth
    } else {
        growth.exp_m1()
    };
    let v = signed(raise(size));
    if v.is_infinite() {
        return if relative < 0.5 {
            Val::exact(v)
        } else {
            UNKNOWN
        };
    }
    if v == 0.0 {
        return Val::known(0.0, TINY * (1.0 + relative), 0.0);
    }
    let ulps = if size == 1.0 {
        0.0
    } else if b.e == 0.0 && (b.v == -1.0 || b.v == 0.5 || b.v == 2.0) {
        // One operation, correctly rounded.
        U
    } else {
        LIBM
    };
    Val::known(v, v.abs() * relative, ulps)
}

/// A function of the runtime at `a`: how far its values at the ends of the
/// argument's interval (at least an ulp wide) lie from the value, twice.
fn probe(f: impl Fn(f64) -> f64, a: Val, monotone: bool) -> Val {
    if a.v.is_infinite() && a.e == 0.0 {
        // An argument beyond the range: the limit, where the runtime has one.
        let v = f(a.v);
        return if v.is_nan() {
            UNKNOWN
        } else if v.is_infinite() {
            Val::exact(v)
        } else {
            Val::new(v, 0.0, SPECIAL)
        };
    }
    if !monotone && a.e > 1e-3 * a.v.abs().max(1.0) {
        return UNKNOWN;
    }
    let v = f(a.v);
    if !a.e.is_finite() {
        return UNKNOWN;
    }
    if v.is_infinite() {
        // Beyond the range (`Γ(180)`, `erfi(30)`) when it is over the whole
        // interval and a little around it; a pole otherwise.
        let h = a.e.max(1e-3 * a.v.abs());
        let same = |x: f64| f(x) == v;
        return if same(a.v - h) && same(a.v + h) {
            Val::exact(v)
        } else {
            UNKNOWN
        };
    }
    if v.is_nan() {
        return UNKNOWN;
    }
    let h = a.e.max(2.0 * U * a.v.abs());
    let (below, above) = ((f(a.v - h) - v).abs(), (f(a.v + h) - v).abs());
    // One end can lie outside the domain (`erfinv` at 1), not both.
    let moved = match (below.is_finite(), above.is_finite()) {
        (true, true) => below.max(above),
        (true, false) => below,
        (false, true) => above,
        (false, false) => return UNKNOWN,
    };
    if monotone && a.v.abs() > 5.0 && (v.abs() == 1.0 || v == 2.0) {
        // `erf` or `erfc` saturated: `erfc|x|` from its limit.
        return Val {
            v,
            e: 2.0 * moved + 2.0 * rt::erfc((a.v.abs() - a.e).max(0.0)),
        };
    }
    // (Next to a zero, where the runtime's error is absolute, `moved` is the
    // slope times an ulp of the argument.)
    Val::new(v, 2.0 * moved, SPECIAL)
}

/// The integral over `[lo, hi]` of the bound of the rounding of the integrand
/// `body` (in `var`): what an `f64` quadrature with the nodes `nodes`, split
/// at the increasing `cuts`, whose integrand is `compiled`, can be wrong by
/// although its rule converged.  `∞` where nothing is known.
///
/// Every node weighs its cell (half-way to its neighbours).  The bound is
/// evaluated at a sample of them (see [`at_nodes`]) and at points
/// graded towards every cut and every finite end (distances growing by a
/// constant factor from an ulp to the nearest node): no node of a rule comes
/// near a cut, and that is where the rounding of the kink's place shows.
#[allow(clippy::too_many_arguments)]
pub(super) fn integrated_bound(
    arena: &Arena,
    body: ExprId,
    var: ExprId,
    lo: f64,
    hi: f64,
    cuts: &[f64],
    nodes: &[f64],
    compiled: &dyn Fn(f64) -> f64,
) -> f64 {
    let mut sorted: Vec<f64> = nodes
        .iter()
        .copied()
        .filter(|&t| t.is_finite() && lo <= t && t <= hi)
        .collect();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted.dedup();
    // (Where the compiled body has no value the rule had none either: a
    // segment with such a node was split.)
    let run: Vec<Point> = sorted
        .iter()
        .map(|&t| Point {
            t,
            computed: compiled(t),
            node: true,
            largest: 0.0,
        })
        .filter(|p| p.computed.is_finite())
        .collect();
    if run.is_empty() {
        return f64::INFINITY;
    }
    let evaluator = Evaluator::new(arena, body, var);
    let mut values = Vec::with_capacity(evaluator.steps.len());
    let rounding = at_nodes(&evaluator, run, lo, hi, &mut values);

    let inside: Vec<f64> = cuts.iter().copied().filter(|&c| lo < c && c < hi).collect();
    // Finer steps while there are few cuts: about 40 points for each of up to
    // 8, about 1,000 in all for the 64 a scan can give.
    let factor = match inside.len() {
        0..=8 => 8.0,
        9..=64 => 128.0,
        _ => 65536.0,
    };
    let finite = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
    let mut misplaced = 0.0f64;
    let ends = [lo, hi].into_iter().filter(|c| c.is_finite());
    for c in inside.iter().copied().chain(ends) {
        let i = sorted.partition_point(|&t| t < c);
        let below = i.checked_sub(1).and_then(|k| sorted.get(k));
        let above = sorted.iter().skip(i).find(|&&t| t > c);
        let mut largest = [below, above]
            .into_iter()
            .flatten()
            .fold(0.0f64, |m, &t| m.max(finite(compiled(t))));
        // (The point and the width it stands for.)
        let mut graded: Vec<(Point, f64)> = Vec::new();
        for (near, sign) in [(below, -1.0), (above, 1.0)] {
            let Some(room) = near.map(|t| (t - c).abs()) else {
                continue;
            };
            let mut d = (c.abs() * f64::EPSILON).max(room * (-60f64).exp2());
            let mut from = 0.0;
            while d > 0.0 && d < room {
                let t = c + sign * d;
                let computed = compiled(t);
                largest = largest.max(finite(computed));
                let to = (0.5 * (1.0 + factor) * d).min(room);
                graded.push((
                    Point {
                        t,
                        computed,
                        node: false,
                        largest: 0.0,
                    },
                    to - from,
                ));
                from = to;
                d *= factor;
            }
        }
        for (mut point, width) in graded {
            point.largest = largest;
            misplaced += width * evaluator.error_at(&point, &mut values);
        }
    }
    debug!(
        rounding,
        misplaced, "evalf: rounding of the f64 integrand over the range"
    );
    let total = rounding + misplaced;
    if total.is_nan() { f64::INFINITY } else { total }
}

/// The sum over the nodes `run` (increasing) of the evaluator's bound times
/// the node's cell.  Evaluated at the [`SAMPLE`] nodes whose value weighs most
/// and at as many evenly through the list; between two of those a node has the
/// larger of their bounds, in size or relative to its own value, whichever is
/// less.  While those guesses are more than a third of the sum the
/// [`SAMPLE`] that weigh most are evaluated too, up to [`ROUNDS`] times.
fn at_nodes(
    evaluator: &Evaluator,
    mut run: Vec<Point>,
    lo: f64,
    hi: f64,
    values: &mut Vec<Val>,
) -> f64 {
    let largest = run.iter().fold(0.0f64, |m, p| m.max(p.computed.abs()));
    for p in &mut run {
        p.largest = largest;
    }
    let place = |i: usize| run.get(i).map(|p| p.t);
    let cells: Vec<f64> = run
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let before = i.checked_sub(1).and_then(place).map(|t| p.t - t);
            let after = place(i + 1).map(|t| t - p.t);
            // Outside the outermost nodes: up to the end of the range, and as
            // far again as the neighbour on an infinite one.
            let outer = |end: f64, other: Option<f64>| {
                if end.is_finite() {
                    (end - p.t).abs()
                } else {
                    other.unwrap_or(p.t.abs().max(1.0))
                }
            };
            before.map_or_else(|| outer(lo, after), |g| 0.5 * g)
                + after.map_or_else(|| outer(hi, before), |g| 0.5 * g)
        })
        .collect();
    let heaviest = |weights: &[f64]| -> Vec<usize> {
        let mut order: Vec<usize> = (0..weights.len()).collect();
        if order.len() > SAMPLE {
            let weight = |i: usize| weights.get(i).copied().unwrap_or(0.0);
            order.select_nth_unstable_by(SAMPLE, |&a, &b| {
                weight(b).total_cmp(&weight(a)).then(a.cmp(&b))
            });
            order.truncate(SAMPLE);
        }
        order
    };
    let mut bounds: Vec<Option<f64>> = vec![None; run.len()];
    let mut evaluate = |indices: Vec<usize>, bounds: &mut Vec<Option<f64>>| {
        for i in indices {
            if let (Some(p), Some(slot @ None)) = (run.get(i), bounds.get_mut(i)) {
                *slot = Some(evaluator.error_at(p, values));
            }
        }
    };
    let weights: Vec<f64> = run
        .iter()
        .zip(&cells)
        .map(|(p, cell)| p.computed.abs() * cell)
        .collect();
    evaluate(heaviest(&weights), &mut bounds);
    let stride = run.len().div_ceil(SAMPLE);
    evaluate((0..run.len()).step_by(stride).collect(), &mut bounds);
    evaluate(run.len().checked_sub(1).into_iter().collect(), &mut bounds);

    let relative = |i: usize, bound: f64| {
        let size = run.get(i).map_or(0.0, |p| p.computed.abs());
        if size > 0.0 {
            bound / size
        } else {
            f64::INFINITY
        }
    };
    let mut total = f64::INFINITY;
    for _ in 0..ROUNDS {
        // The next evaluated node at or after each.
        let mut next: Vec<(f64, f64)> = Vec::with_capacity(run.len());
        let mut seen = (0.0f64, 0.0f64);
        for (i, bound) in bounds.iter().enumerate().rev() {
            if let Some(b) = bound {
                seen = (*b, relative(i, *b));
            }
            next.push(seen);
        }
        next.reverse();
        let mut seen = (0.0f64, 0.0f64);
        let (mut known, mut guessed) = (0.0f64, 0.0f64);
        let mut weights: Vec<f64> = Vec::with_capacity(run.len());
        for (i, ((p, bound), (after, cell))) in run
            .iter()
            .zip(&bounds)
            .zip(next.iter().zip(&cells))
            .enumerate()
        {
            if let Some(b) = bound {
                seen = (*b, relative(i, *b));
                known += b * cell;
                weights.push(0.0);
                continue;
            }
            let size = seen.0.max(after.0);
            let guess = size.min(seen.1.max(after.1) * p.computed.abs()) * cell;
            guessed += guess;
            weights.push(guess);
        }
        total = known + guessed;
        if guessed <= 0.5 * known || !total.is_finite() {
            break;
        }
        evaluate(heaviest(&weights), &mut bounds);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bound at `t` contains the distance of the `f64` value to the exact
    /// one, and is small where nothing cancels.
    fn at(build: impl Fn(&mut Arena, ExprId) -> ExprId, t: f64) -> Val {
        let mut arena = Arena::new();
        let x = arena.symbol("x");
        let body = build(&mut arena, x);
        Evaluator::new(&arena, body, x).at(t, &mut Vec::new())
    }

    #[test]
    fn test_absorption_is_in_the_bound() {
        // ln(x + 10²⁰) at 1/2: the sum absorbs x.
        let v = at(
            |a, x| {
                let big = a.big_int(BigInt::from(10).pow(20));
                let s = a.add(&[x, big]);
                a.ln(s)
            },
            0.5,
        );
        // ln(10²⁰ + 1/2) − ln(10²⁰) = 5·10⁻²¹ (by hand): below the bound.
        assert!(v.e > 5e-21 && v.e < 1e-13, "{v:?}");
    }

    #[test]
    fn test_an_undecided_condition_costs_its_jump() {
        let step = |t: f64| {
            at(
                |a, x| {
                    let third = a.rational(-1, 3);
                    let s = a.add(&[x, third]);
                    a.heaviside(s)
                },
                t,
            )
        };
        assert_eq!(step(1.0 / 3.0).e, 1.0);
        assert_eq!((step(0.5).v, step(0.5).e), (1.0, 0.0));
        assert_eq!((step(0.25).v, step(0.25).e), (0.0, 0.0));
    }
}
