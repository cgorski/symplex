//! The constants of a formula in single precision.
//!
//! A generated function multiplies the constants of its formula when it runs.
//! In `f64` the constants of nature survive that; the numbers of an `f32` end
//! at 1.2e-38 and 3.4e38, and `(2*u*e*m_e)^(-1/2)*h`, the wavelength of an
//! electron, was ∞ because `e*m_e` = 1.5e-49 is 0 there, and the Bohr radius
//! was 0.  So for `f32` the constants that stand together are one number,
//! computed here (certified, in `f64`), and one that an `f32` cannot hold is
//! an error that names it.

use num_traits::Zero;
use rustc_hash::FxHashMap;

use crate::base::arena::Arena;
use crate::base::errors::SymplexError;
use crate::base::node::{ExprId, ExprNode};
use crate::base::walk::{free_symbols, post_order_ids, rebuild_with};
use crate::transforms::evalf::evalf_f64;

/// The longest formula of a constant that is looked at part by part, in
/// nodes; a longer one is written as its value.  Each part is evaluated for
/// itself, so the work grows with the square; what people write has under 20.
const LOOKED_AT: usize = 64;

/// Does an `f32` hold `v` with all its digits?  A value of 0 does not count:
/// it may be a number below the range of an `f64` too.
fn fits(v: f64) -> bool {
    (v as f32).is_normal()
}

/// Do these constants give their product (or sum) in `f32` as well, in any
/// order and with arguments between them?
fn parts_survive(values: &[f64], is_mul: bool) -> bool {
    let combine = |a: f64, v: f64| if is_mul { a * v } else { a + v };
    let one = if is_mul { 1.0 } else { 0.0 };
    // The worst orders: the large ones first, or the small ones.
    let is_up = |v: f64| if is_mul { v.abs() > 1.0 } else { v > 0.0 };
    let some = |up: bool| values.iter().copied().filter(move |&v| is_up(v) == up);
    let ends = [some(true).reduce(combine), some(false).reduce(combine)];
    let exact = values.iter().copied().fold(one, combine);
    let single = values.iter().fold(
        one as f32,
        |a, &v| {
            if is_mul { a * v as f32 } else { a + v as f32 }
        },
    );
    let close = (f64::from(single) - exact).abs() <= 4.0 * f64::from(f32::EPSILON) * exact.abs();
    let in_range = |v: Option<f64>| v.is_none_or(fits);
    values.iter().all(|&v| fits(v)) && ends.into_iter().all(in_range) && fits(exact) && close
}

/// Is a constant of nature in `id`?
fn names_nature(arena: &Arena, id: ExprId) -> bool {
    let mut all = post_order_ids(arena, id).into_iter();
    all.any(|part| matches!(arena.node(part), ExprNode::PhysicalConstant(..)))
}

/// Must the constants `consts` of one product or sum be written as one
/// number?  Always with a constant of nature: an argument between two of them
/// (`1.6e-19 * u * 9.1e-31`) takes a product out of the range that is in it.
pub(super) fn is_one_number(
    arena: &Arena,
    consts: &[ExprId],
    values: &[f64],
    is_mul: bool,
) -> bool {
    consts.iter().any(|&c| names_nature(arena, c)) || !parts_survive(values, is_mul)
}

/// Does the formula of the constant `id` give its value in `f32` as well?
pub(super) fn survives(arena: &Arena, id: ExprId) -> bool {
    let parts = post_order_ids(arena, id);
    if parts.len() > LOOKED_AT {
        return false;
    }
    let value = |part: ExprId| evalf_f64(arena, part).ok();
    parts.into_iter().all(|part| match arena.node(part) {
        ExprNode::PhysicalConstant(..) => false,
        ExprNode::Num(n) if arena.num(*n).is_zero() => true,
        node @ (ExprNode::Add(children) | ExprNode::Mul(children)) => {
            let values: Option<Vec<f64>> = children.iter().map(|&c| value(c)).collect();
            values.is_none_or(|v| parts_survive(&v, matches!(node, ExprNode::Mul(_))))
        }
        // A part without a value (a condition) is not a number to check.
        _ => value(part).is_none_or(fits),
    })
}

/// The constants and the rest of the product under a power with a constant
/// exponent, if `(c*x)^p` is `c^p * x^p`: with `c > 0` for every real `p`,
/// with `c < 0` for a whole one.
fn constant_in_power(arena: &mut Arena, id: ExprId) -> Option<Taken> {
    let ExprNode::Pow(base, exp) = *arena.node(id) else {
        return None;
    };
    let ExprNode::Mul(factors) = arena.node(base).clone() else {
        return None;
    };
    if !free_symbols(arena, exp).is_empty() {
        return None;
    }
    let (rest, consts): (Vec<ExprId>, Vec<ExprId>) = factors
        .into_iter()
        .partition(|&f| !free_symbols(arena, f).is_empty());
    if rest.is_empty() || consts.is_empty() {
        return None;
    }
    let constant = arena.mul(&consts);
    let value = evalf_f64(arena, constant).ok()?;
    let is_whole = arena.as_num(exp).is_some_and(|e| e.is_integer());
    if !(value > 0.0 || is_whole && value < 0.0) {
        return None;
    }
    let rest = arena.mul(&rest);
    Some(Taken {
        fits: fits(value),
        power: arena.pow(constant, exp),
        rest: arena.pow(rest, exp),
    })
}

/// A power `(c*x)^p` in two: `c^p` and `x^p`.
struct Taken {
    /// Does `c` fit into an `f32`?
    fits: bool,
    power: ExprId,
    rest: ExprId,
}

/// Take constants out of powers, `(c*x)^p` as `c^p * x^p`, where `c` does not
/// fit into an `f32`, or where the constants of a product fit when they are
/// together: `(2*u*e*m_e)^(-1/2)*h` is `1.2e-9 * u^(-1/2)`, in range from end
/// to end.  Formulas without a constant of nature and with numbers that fit
/// are left as they are.
pub(super) fn constants_out_of_powers(arena: &mut Arena, root: ExprId) -> ExprId {
    let mut map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for id in post_order_ids(arena, root) {
        let mut new = rebuild_with(arena, id, &|c| map.get(&c).copied().unwrap_or(c));
        match arena.node(new).clone() {
            ExprNode::Pow(..) => {
                if let Some(taken) = constant_in_power(arena, new)
                    && !taken.fits
                {
                    new = arena.mul(&[taken.power, taken.rest]);
                }
            }
            ExprNode::Mul(factors) => {
                let (mut consts, mut rest) = (Vec::new(), Vec::new());
                let mut any = false;
                for factor in factors {
                    if free_symbols(arena, factor).is_empty() {
                        consts.push(factor);
                    } else if let Some(taken) = constant_in_power(arena, factor) {
                        any = true;
                        consts.push(taken.power);
                        rest.push(taken.rest);
                    } else {
                        rest.push(factor);
                    }
                }
                if any {
                    let constant = arena.mul(&consts);
                    if names_nature(arena, constant) && evalf_f64(arena, constant).is_ok_and(fits) {
                        rest.push(constant);
                        new = arena.mul(&rest);
                    }
                }
            }
            _ => {}
        }
        if new != id {
            map.insert(id, new);
        }
    }
    map.get(&root).copied().unwrap_or(root)
}

/// The error for the constant `formula` of the value `v`.
pub(super) fn does_not_fit(
    arena: &Arena,
    formula: ExprId,
    v: f64,
    operation: &'static str,
) -> SymplexError {
    let is_number = matches!(arena.node(formula), ExprNode::Num(_));
    let reason = if !v.is_normal() {
        // A number of 400 digits is not worth printing.
        let named = if is_number {
            "a number of the formula".to_string()
        } else {
            format!("the constant `{}`", arena.display(formula))
        };
        format!("{named} is out of the range of an `f32`, and of an `f64` too")
    } else {
        let named = if is_number {
            format!("{v:e}")
        } else {
            format!("`{}` = {v:.4e}", arena.display(formula))
        };
        format!(
            "the constant {named} does not fit into an `f32` (1.2e-38 to 3.4e38): \
             take `Precision::F64`"
        )
    };
    SymplexError::invalid_argument(operation, reason)
}

/// Is the constant proved to be 0 (`√2·√3 − √6`)?
fn is_zero(arena: &mut Arena, constant: ExprId) -> bool {
    let verdict = crate::calculus::calculus_util::hidden_zero(arena, constant);
    verdict.proven() == Some(crate::base::truth::Truth::True)
}

/// Refuse a constant that an `f32` cannot hold: it was written as 0, as ∞, or
/// with a part of its digits.  `folded` has the numbers that stand for a
/// formula, each with that formula.
pub(super) fn refuse_what_does_not_fit(
    arena: &mut Arena,
    root: ExprId,
    folded: &FxHashMap<ExprId, (ExprId, f64)>,
    operation: &'static str,
) -> Result<(), SymplexError> {
    for id in post_order_ids(arena, root) {
        let (formula, value) = match arena.node(id) {
            ExprNode::Num(n) if arena.num(*n).is_zero() => continue,
            ExprNode::Num(n) => (id, super::rational_to_f64(arena.num(*n))),
            ExprNode::PhysicalConstant(..) => match evalf_f64(arena, id) {
                Ok(value) => (id, value),
                Err(_) => continue,
            },
            _ => match folded.get(&id) {
                Some(&known) => known,
                None => continue,
            },
        };
        if !fits(value) && !is_zero(arena, formula) {
            return Err(does_not_fit(arena, formula, value, operation));
        }
    }
    Ok(())
}
