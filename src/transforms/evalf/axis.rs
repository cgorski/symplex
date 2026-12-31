//! Values proved to lie on the real or on the imaginary axis (part of
//! [`evalf`](super)).
//!
//! The error bound of a value below the exponent range covers both of its
//! parts, also where the function is real: the ball of `π − K₀(10¹⁰)` holds
//! numbers with an imaginary part.  Whether a part may be left out of the printed
//! number is decided here from the functions and the signs of their arguments.

use super::ball::Cache;
use super::*;
use crate::base::func::{Conj, Parity, RealOn};
use crate::num::Rational;

/// The axis a value lies on.  0 is on both and counts as real.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Axis {
    Real,
    Imaginary,
}

/// The axis on which the value of `root` is proved to lie, by the functions in it and
/// the certified values of the nodes below (`cache`); `None`: not known.
pub(super) fn axis_of(
    arena: &Arena,
    root: ExprId,
    post_order: &[ExprId],
    cache: Cache<'_>,
) -> Option<Axis> {
    let mut known: FxHashMap<ExprId, Axis> = FxHashMap::default();
    for &id in post_order {
        // (a value above the exponent range has no entry in the cache)
        let exact = cache.get(&id).zip(cache.bound(&id)).and_then(|(v, e)| {
            if accuracy::exact_zero(&v.1, e.im) {
                Some(Axis::Real)
            } else if accuracy::exact_zero(&v.0, e.re) {
                Some(Axis::Imaginary)
            } else {
                None
            }
        });
        let axis = exact.or_else(|| by_rule(arena, id, &known, cache));
        known.extend(axis.map(|a| (id, a)));
    }
    known.get(&root).copied()
}

fn by_rule(
    arena: &Arena,
    id: ExprId,
    known: &FxHashMap<ExprId, Axis>,
    cache: Cache<'_>,
) -> Option<Axis> {
    let node = arena.node(id);
    let of = |c: &ExprId| known.get(c).copied();
    let real = |c: &ExprId| of(c) == Some(Axis::Real);
    // (a ball that lies there)
    let positive = |c: &ExprId| {
        let ball = cache.get(c).zip(cache.bound(c));
        real(c)
            && ball.is_some_and(|(v, e)| {
                is_strictly_positive(&v.0) && !accuracy::part_contains_zero(&v.0, e.re)
            })
    };
    match node {
        ExprNode::Num(_) => return Some(Axis::Real),
        ExprNode::Add(terms) => {
            let first = of(terms.first()?)?;
            return terms.iter().all(|t| of(t) == Some(first)).then_some(first);
        }
        ExprNode::Mul(factors) => {
            let mut turns = 0;
            for f in factors {
                turns += usize::from(of(f)? == Axis::Imaginary);
            }
            return Some(if turns % 2 == 0 {
                Axis::Real
            } else {
                Axis::Imaginary
            });
        }
        ExprNode::Neg(c) | ExprNode::Conjugate(c) => return of(c),
        ExprNode::Pow(b, e) => {
            let integer = arena.as_num(*e).filter(|e| e.is_integer());
            return match (of(b)?, integer) {
                (Axis::Real, Some(_)) => Some(Axis::Real),
                (Axis::Imaginary, Some(e)) => Some(if (e.trunc() % 2i32).is_zero() {
                    Axis::Real
                } else {
                    Axis::Imaginary
                }),
                (Axis::Real, None) => (positive(b) && real(e)).then_some(Axis::Real),
                (Axis::Imaginary, None) => None,
            };
        }
        _ => {}
    }
    let (f, args) = node.func(arena)?;
    let spec = f.spec();
    let last = args.last()?;
    // `conj f(iy) = f(−iy) = ±f(iy)`.
    if spec.conj == Conj::Entire && args.len() == 1 && of(last) == Some(Axis::Imaginary) {
        return match spec.parity {
            Parity::Even(_) => Some(Axis::Real),
            Parity::Odd(_) => Some(Axis::Imaginary),
            Parity::Neither => None,
        };
    }
    let on_the_axis = match spec.real_on {
        RealOn::Everywhere => true,
        RealOn::Reals | RealOn::RealLine | RealOn::NonNegativeIntegers => args.iter().all(real),
        RealOn::PositiveReals | RealOn::NonNegativeReals => args.iter().all(real) && positive(last),
        RealOn::BesselOrder => {
            args.iter().all(real)
                && (positive(last) || arena.as_num(*args.first()?).is_some_and(|n| n.is_integer()))
        }
        // `B(z₁, z₂; a, b)` for positive `a`, `b`: an integral of a real function
        // over a part of `[0, 1]`.
        _ => match (node, args.as_slice()) {
            (ExprNode::Lib(LibFn::BetaInc | LibFn::BetaIncRegularized, _), [a, b, ends @ ..]) => {
                let in_unit = |c: &ExprId| {
                    arena
                        .as_num(*c)
                        .is_some_and(|q| !q.is_negative() && *q <= Rational::one())
                };
                positive(a) && positive(b) && ends.iter().all(in_unit)
            }
            _ => false,
        },
    };
    on_the_axis.then_some(Axis::Real)
}
