//! The inverse of a strictly monotone formula, taken apart step by step.
//!
//! `sinh(x + c)³` is a shift, a hyperbolic sine and a cube, each strictly
//! monotone with an inverse of its own.  So its direction, its image and its
//! inverse need no derivative, no limit and no equation solver, and they are
//! proved for every value of a parameter that the step's condition covers.

use crate::api::expr::Ex;
use crate::base::node::{ExprId, ExprNode};
use crate::base::truth::Truth;

use super::support::{is_neg_inf, is_pos_inf};

/// A `g` proved strictly monotone and continuous on an open interval.
pub(super) struct Inverted {
    /// Is `g` increasing?
    pub(super) increasing: bool,
    /// The limits of `g` at the lower and the upper end of the interval.
    pub(super) ends: (Ex, Ex),
    /// The inverse, an expression in the image variable.
    pub(super) inverse: Ex,
}

/// A strictly monotone function of one real variable, defined on the
/// interval it was made for.
enum Step {
    /// `t + c`.
    Shift(Ex),
    /// `c·t`, `c > 0` or `c < 0`.
    Scale(Ex),
    /// `tⁿ`, `n` odd, on an interval that may hold 0 inside.
    OddPower(u32),
    /// `t^q`, `q > 0`, on `t ≥ 0`.
    Power(Ex),
    /// `1/t` on an interval to one side of 0.
    Reciprocal,
    Exp,
    Ln,
    Sinh,
    Asinh,
    Tanh,
    Atan,
    /// `a·((t + s)³ + p·(t + s)) + b` with `p > 0`.
    Cubic {
        a: Ex,
        s: Ex,
        p: Ex,
        b: Ex,
    },
}

/// The interval reached so far, and which way.
struct Reached {
    lo: Ex,
    hi: Ex,
    increasing: bool,
    steps: Vec<Step>,
}

fn proved(b: Option<bool>) -> bool {
    Truth::from(b).is_true()
}

fn infinite(e: &Ex) -> bool {
    is_neg_inf(e) || is_pos_inf(e)
}

impl Reached {
    /// Apply an increasing step, whose value at an end is `at(end)` (its
    /// limit there).
    fn up(&mut self, step: Step, at: impl Fn(&Ex) -> Ex) {
        (self.lo, self.hi) = (at(&self.lo).eval(), at(&self.hi).eval());
        self.steps.push(step);
    }

    /// Apply a decreasing step.
    fn down(&mut self, step: Step, at: impl Fn(&Ex) -> Ex) {
        (self.lo, self.hi) = (at(&self.hi).eval(), at(&self.lo).eval());
        self.increasing = !self.increasing;
        self.steps.push(step);
    }

    fn nonnegative(&self) -> bool {
        proved(self.lo.is_nonnegative())
    }

    fn nonpositive(&self) -> bool {
        proved(self.hi.is_nonpositive())
    }

    fn negate(&mut self) {
        let minus = -self.lo.context().one();
        self.down(Step::Scale(minus), |e| -e);
    }

    fn shift(&mut self, c: &Ex) -> Option<()> {
        if !proved(c.is_real()) {
            return None;
        }
        self.up(Step::Shift(c.clone()), |e| {
            if infinite(e) { e.clone() } else { e + c }
        });
        Some(())
    }

    fn scale(&mut self, c: &Ex) -> Option<()> {
        let at = |e: &Ex| if infinite(e) { e.clone() } else { e * c };
        if proved(c.is_positive()) {
            self.up(Step::Scale(c.clone()), at);
        } else if proved(c.is_negative()) {
            self.down(
                Step::Scale(c.clone()),
                |e| {
                    if infinite(e) { -e } else { e * c }
                },
            );
        } else {
            return None;
        }
        Some(())
    }

    fn exp(&mut self) {
        self.up(Step::Exp, |e| {
            if is_neg_inf(e) {
                e.context().zero()
            } else if is_pos_inf(e) {
                e.clone()
            } else {
                e.exp()
            }
        });
    }

    fn reciprocal(&mut self) -> Option<()> {
        let positive = self.nonnegative();
        if !positive && !self.nonpositive() {
            return None;
        }
        // An end is 0, or it is proved to be another number.
        for end in [&self.lo, &self.hi] {
            if !infinite(end) && !proved(end.is_zero()) && !proved(end.is_nonzero()) {
                return None;
            }
        }
        self.down(Step::Reciprocal, |e| {
            let ctx = e.context();
            if infinite(e) {
                ctx.zero()
            } else if proved(e.is_zero()) {
                if positive {
                    ctx.infinity()
                } else {
                    ctx.neg_infinity()
                }
            } else {
                ctx.one() / e
            }
        });
        Some(())
    }

    /// `t^q` for a rational `q ≠ 0`.
    fn power(&mut self, q: &Ex) -> Option<()> {
        if proved(q.is_negative()) {
            self.power(&(-q).eval())?;
            return self.reciprocal();
        }
        let integer = q.as_rational().filter(|r| r.is_integer());
        let n = integer.and_then(|r| u32::try_from(r.to_integer()).ok());
        let raise = |e: &Ex| if is_pos_inf(e) { e.clone() } else { e.pow(q) };
        if self.nonnegative() {
            self.up(Step::Power(q.clone()), raise);
            return Some(());
        }
        let n = n?;
        if n.is_multiple_of(2) {
            if !self.nonpositive() {
                return None;
            }
            self.negate();
            self.up(Step::Power(q.clone()), raise);
        } else {
            self.up(Step::OddPower(n), |e| {
                if infinite(e) { e.clone() } else { e.pow(q) }
            });
        }
        Some(())
    }

    /// A polynomial of degree 2 (the vertex not inside the interval) or 3
    /// (a slope without a real zero).
    fn polynomial(&mut self, g: &Ex, x: &Ex) -> Option<()> {
        let coeffs = g.expand().coeffs(x)?;
        let ctx = g.context();
        let coeff = |k: usize| coeffs.get(k).cloned().unwrap_or_else(|| ctx.zero());
        match coeffs.len().saturating_sub(1) {
            2 => {
                // a·(x + s)² + g(−s)
                let a = coeff(2);
                let s = (coeff(1) / (&a * 2)).simplify();
                self.shift(&s)?;
                self.power(&ctx.int(2))?;
                self.scale(&a)?;
                return self.shift(&g.subs(x, &-&s).simplify());
            }
            3 => {}
            _ => return None,
        }
        let (a, b, c) = (coeff(3), coeff(2), coeff(1));
        if ![&a, &b, &c, &coeff(0)].iter().all(|e| proved(e.is_real())) {
            return None;
        }
        let s = (&b / (&a * 3)).simplify();
        let p = (&c / &a - (&b / &a).powi(2) / 3).simplify();
        if !proved(p.is_positive()) {
            return None;
        }
        let at = |e: &Ex| g.subs(x, e);
        let b = at(&-&s).simplify();
        let step = Step::Cubic {
            a: a.clone(),
            s,
            p,
            b,
        };
        if proved(a.is_positive()) {
            self.up(step, |e| if infinite(e) { e.clone() } else { at(e) });
        } else if proved(a.is_negative()) {
            self.down(step, |e| if infinite(e) { -e } else { at(e) });
        } else {
            return None;
        }
        Some(())
    }
}

impl Step {
    /// The `t` at which the step has the value `v`.
    fn undo(&self, v: &Ex) -> Option<Ex> {
        let ctx = v.context();
        Some(match self {
            Step::Shift(c) => v - c,
            Step::Scale(c) => v / c,
            Step::OddPower(n) => v.real_root(*n).ok()?,
            Step::Power(q) => v.pow(&(ctx.one() / q)),
            Step::Reciprocal => ctx.one() / v,
            Step::Exp => v.ln(),
            Step::Ln => v.exp(),
            Step::Sinh => v.asinh(),
            Step::Asinh => v.sinh(),
            Step::Tanh => v.atanh(),
            Step::Atan => v.tan(),
            // `t = 2·√(p/3)·sinh θ` turns `t³ + p·t` into
            // `(2p/3)·√(p/3)·sinh 3θ`.
            Step::Cubic { a, s, p, b } => {
                let w = (v - b) / a * 3 / (p * 2) * (ctx.int(3) / p).sqrt();
                (p / 3).sqrt() * 2 * (w.asinh() / 3).sinh() - s
            }
        })
    }
}

/// The direction, the image and the inverse (in `y`) of `g` on the open
/// interval `(lo, hi)`, when `g` is a chain of known strictly monotone steps
/// from `x` outward: sums and products with constants, powers, `exp`, `ln`,
/// `sinh`, `asinh`, `tanh`, `atan`, `|·|` to one side of 0, and at the start a
/// quadratic polynomial to one side of its vertex or a cubic one whose slope
/// has no real zero.  A constant's sign (or that it is real) must be proved
/// from its declaration.
pub(super) fn invert_steps(g: &Ex, x: &Ex, y: &Ex, lo: &Ex, hi: &Ex) -> Option<Inverted> {
    // From the outside in: the nodes on the way to `x`.
    let mut path: Vec<Ex> = Vec::new();
    let mut at = g.clone();
    while at != *x {
        let inside: Vec<ExprId> = {
            let inner = at.inner.read();
            inner.arena.children(at.raw_id()).to_vec()
        };
        let mut holding = inside
            .into_iter()
            .map(|id| at.wrap(id))
            .filter(|e: &Ex| e.contains(x));
        let next = holding.next()?;
        let several = holding.next().is_some();
        path.push(at.clone());
        if several {
            break;
        }
        at = next;
    }
    let mut r = Reached {
        lo: lo.clone(),
        hi: hi.clone(),
        increasing: true,
        steps: Vec::new(),
    };
    // From the inside out.
    if at != *x {
        let start = path.pop()?;
        r.polynomial(&start, x)?;
    }
    for node in path.iter().rev() {
        apply(&mut r, node, x)?;
    }
    let mut inverse = y.clone();
    for step in r.steps.iter().rev() {
        inverse = step.undo(&inverse)?;
    }
    let ends = if r.increasing {
        (r.lo, r.hi)
    } else {
        (r.hi, r.lo)
    };
    Some(Inverted {
        increasing: r.increasing,
        ends,
        inverse,
    })
}

/// One node on the way out: the function of its one child that holds `x`.
fn apply(r: &mut Reached, node: &Ex, x: &Ex) -> Option<()> {
    let ctx = node.context();
    let (kind, constants) = {
        let inner = node.inner.read();
        let kind = inner.arena.node(node.raw_id()).clone();
        let constants: Vec<ExprId> = inner.arena.children(node.raw_id()).to_vec();
        (kind, constants)
    };
    let constants: Vec<Ex> = constants
        .into_iter()
        .map(|id| node.wrap(id))
        .filter(|e: &Ex| !e.contains(x))
        .collect();
    match kind {
        ExprNode::Add(_) => r.shift(&constants.iter().fold(ctx.zero(), |s, c| s + c)),
        ExprNode::Mul(_) => r.scale(&constants.iter().fold(ctx.one(), |s, c| s * c)),
        ExprNode::Neg(_) => {
            r.negate();
            Some(())
        }
        ExprNode::Pow(base, _) => {
            let c = constants.first()?;
            if node.wrap(base).contains(x) {
                c.as_rational()?;
                return r.power(c);
            }
            // c^t = e^(t·ln c) for c > 0
            if !proved(c.is_positive()) {
                return None;
            }
            r.scale(&c.ln())?;
            r.exp();
            Some(())
        }
        ExprNode::Exp(_) => {
            r.exp();
            Some(())
        }
        ExprNode::Ln(_) => {
            if !r.nonnegative() || !(proved(r.lo.is_zero()) || proved(r.lo.is_positive())) {
                return None;
            }
            r.up(Step::Ln, |e| {
                if is_pos_inf(e) {
                    e.clone()
                } else if proved(e.is_zero()) {
                    e.context().neg_infinity()
                } else {
                    e.ln()
                }
            });
            Some(())
        }
        ExprNode::Sinh(_) => {
            r.up(
                Step::Sinh,
                |e| if infinite(e) { e.clone() } else { e.sinh() },
            );
            Some(())
        }
        ExprNode::Asinh(_) => {
            r.up(
                Step::Asinh,
                |e| if infinite(e) { e.clone() } else { e.asinh() },
            );
            Some(())
        }
        ExprNode::Tanh(_) => {
            r.up(Step::Tanh, |e| {
                let one = e.context().one();
                if is_pos_inf(e) {
                    one
                } else if is_neg_inf(e) {
                    -one
                } else {
                    e.tanh()
                }
            });
            Some(())
        }
        ExprNode::Atan(_) => {
            r.up(Step::Atan, |e| {
                let half_pi = e.context().pi() / 2;
                if is_pos_inf(e) {
                    half_pi
                } else if is_neg_inf(e) {
                    -half_pi
                } else {
                    e.atan()
                }
            });
            Some(())
        }
        ExprNode::Abs(_) => {
            if !r.nonnegative() {
                if !r.nonpositive() {
                    return None;
                }
                r.negate();
            }
            Some(())
        }
        _ => None,
    }
}
