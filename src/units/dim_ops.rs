//! The operations that [`dim!`](crate::dim) expands to.
//!
//! Hidden from the documentation: nothing here is meant to be called by hand.
//! Everything that is not `+`, `-`, `*` or `/` on [`Qty`] goes through this
//! module, so that `dim!` has one place where a dimension could be lost, and
//! it is not lost there: a function takes a pure number ([`PureNumber`]), a
//! power multiplies the exponents ([`RationalPower`]), and what neither covers
//! does not compile.

use std::ops::{Div, Mul, Rem};

use typenum::operator_aliases::{Mod, Prod, Quot};
use typenum::{B0, B1, Integer, NInt, P1, P2, PInt, UInt, UTerm, Z0};

use super::dim::{Dim, DimensionlessDim};
use super::qty::{FromDimExpr, Qty};
use crate::prelude::Ex;

// `dim!` writes the exponent of a power as a type, in a crate that need not
// depend on `typenum`.  Aliases, not a re-export: a second public path to these
// types is what the compiler would print in every error about a dimension.

/// The integer 0.
pub type Zero = Z0;
/// A positive integer with the binary digits `U`.
pub type Positive<U> = PInt<U>;
/// A negative integer with the binary digits `U` of its magnitude.
pub type Negative<U> = NInt<U>;
/// No digits yet.
pub type NoDigits = UTerm;
/// The digits `U` followed by a 0.
pub type Digit0<U> = UInt<U, B0>;
/// The digits `U` followed by a 1.
pub type Digit1<U> = UInt<U, B1>;

pub(crate) mod sealed {
    /// Keeps the traits of this module closed to other crates.
    pub trait Sealed {}
}

impl<L, M, T, I, Th, N, J> sealed::Sealed for Dim<L, M, T, I, Th, N, J> {}
impl<D> sealed::Sealed for Qty<D> {}
impl<Q: sealed::Sealed> sealed::Sealed for &Q {}

// ═══════════════════════════════════════════════════════════════════════════
// The output and the variables
// ═══════════════════════════════════════════════════════════════════════════

/// A formula of the dimension of `Out`.
///
/// The formula is the receiver, so its dimension is settled before `Out` is
/// asked for it, and a wrong one gets this message.  Were it the argument of
/// [`FromDimExpr::from_dim_expr`], the compiler would take the dimension from
/// `Out` and report `mismatched types` between two lists of binary digits.
#[diagnostic::on_unimplemented(
    message = "dimension mismatch: expression does not produce `{Out}`",
    label = "wrong physical dimension",
    note = "the formula in `dim!` has another dimension than `{Out}`",
    note = "check that your factors multiply/divide to the correct physical dimension"
)]
pub trait Formula<Out>: sealed::Sealed {
    /// The formula as the named type.
    fn named(self) -> Out;
}

#[diagnostic::do_not_recommend]
impl<D, Out: FromDimExpr<D>> Formula<Out> for Qty<D> {
    #[inline]
    fn named(self) -> Out {
        Out::from_dim_expr(self)
    }
}

/// What an identifier in `dim!` may be bound to: a named quantity or a
/// [`Qty`], owned or borrowed.  A raw [`Ex`] has no dimension, so it is none.
#[diagnostic::on_unimplemented(
    message = "a variable in `dim!` must be a quantity, and `{Self}` is none",
    label = "this has no physical dimension",
    note = "a pure number is bound as one: `let pi = Dimensionless::from_ex(ctx.pi());`",
    note = "an expression whose dimension you know is wrapped in its type: `Length::from_ex(ex)`"
)]
pub trait DimOperand: sealed::Sealed {
    /// The dimension of the quantity.
    type Dimension;
    /// The quantity with its dimension as the only type information.
    fn to_qty(&self) -> Qty<Self::Dimension>;
}

impl<D> DimOperand for Qty<D> {
    type Dimension = D;
    #[inline]
    fn to_qty(&self) -> Qty<D> {
        Qty::from_ex(&self.inner)
    }
}

impl<Q: DimOperand> DimOperand for &Q {
    type Dimension = Q::Dimension;
    #[inline]
    fn to_qty(&self) -> Qty<Q::Dimension> {
        (**self).to_qty()
    }
}

/// An identifier of the formula.
#[inline]
pub fn variable<Q: DimOperand>(q: &Q) -> Qty<Q::Dimension> {
    q.to_qty()
}

// ═══════════════════════════════════════════════════════════════════════════
// Functions of a pure number
// ═══════════════════════════════════════════════════════════════════════════

/// The dimension of a pure number or an angle (the two are one dimension
/// vector, all exponents zero).
#[diagnostic::on_unimplemented(
    message = "`dim!`: a pure number or an angle is needed here, not a quantity with a physical dimension",
    label = "the operand has a physical dimension",
    note = "`sin`, `exp`, `ln` and the other functions take a ratio: `exp(-t / tau)`, `ln(p / p0)`",
    note = "a power of a quantity needs its exponent as a literal, `x^3`, `x^(-2)` or `x^(1/2)`; \
            any other exponent needs a pure number on both sides of `^`"
)]
pub trait PureNumber: sealed::Sealed {}
#[diagnostic::do_not_recommend]
impl PureNumber for DimensionlessDim {}

/// The value of a pure number: the argument of `sin`, `exp`, `ln`, …
#[inline]
pub fn number<D: PureNumber>(q: Qty<D>) -> Ex {
    q.inner
}

/// `base ^ exponent` with an exponent that is not a literal.
#[inline]
pub fn pow_symbolic<B: PureNumber, E: PureNumber>(
    base: Qty<B>,
    exponent: Qty<E>,
) -> Qty<DimensionlessDim> {
    Qty::from_ex(base.inner.pow(&exponent.inner))
}

/// `|x|`, of the dimension of `x`.
#[inline]
pub fn abs<D>(q: Qty<D>) -> Qty<D> {
    Qty::from_ex(q.inner.abs())
}

// ═══════════════════════════════════════════════════════════════════════════
// Powers with a literal exponent
// ═══════════════════════════════════════════════════════════════════════════

/// The remainder of a dimension exponent after a root: zero, or the root has
/// no dimension.
pub trait NoRemainder: sealed::Sealed {}
impl sealed::Sealed for Z0 {}
impl NoRemainder for Z0 {}

/// The dimension raised to the power `P/Q`: every exponent times `P`, divided
/// by `Q` without a remainder.
#[diagnostic::on_unimplemented(
    message = "`dim!`: this root has no physical dimension with whole exponents",
    label = "the dimension exponents are not divisible by the root",
    note = "`sqrt(x)` and `x^(1/2)` need even exponents: the root of an area is a length, the \
            root of a length is not a quantity",
    note = "bring the factors under one root: `sqrt(l / g)`, not `sqrt(l) / sqrt(g)`"
)]
pub trait RationalPower<P, Q>: sealed::Sealed {
    /// The dimension of the power.
    type Output;
}

// The message of the trait, not that of the failing remainder of one exponent.
#[diagnostic::do_not_recommend]
impl<L, M, T, I, Th, N, J, P, Q> RationalPower<P, Q> for Dim<L, M, T, I, Th, N, J>
where
    L: Mul<P>,
    M: Mul<P>,
    T: Mul<P>,
    I: Mul<P>,
    Th: Mul<P>,
    N: Mul<P>,
    J: Mul<P>,
    Prod<L, P>: Rem<Q> + Div<Q>,
    Prod<M, P>: Rem<Q> + Div<Q>,
    Prod<T, P>: Rem<Q> + Div<Q>,
    Prod<I, P>: Rem<Q> + Div<Q>,
    Prod<Th, P>: Rem<Q> + Div<Q>,
    Prod<N, P>: Rem<Q> + Div<Q>,
    Prod<J, P>: Rem<Q> + Div<Q>,
    Mod<Prod<L, P>, Q>: NoRemainder,
    Mod<Prod<M, P>, Q>: NoRemainder,
    Mod<Prod<T, P>, Q>: NoRemainder,
    Mod<Prod<I, P>, Q>: NoRemainder,
    Mod<Prod<Th, P>, Q>: NoRemainder,
    Mod<Prod<N, P>, Q>: NoRemainder,
    Mod<Prod<J, P>, Q>: NoRemainder,
{
    type Output = Dim<
        Quot<Prod<L, P>, Q>,
        Quot<Prod<M, P>, Q>,
        Quot<Prod<T, P>, Q>,
        Quot<Prod<I, P>, Q>,
        Quot<Prod<Th, P>, Q>,
        Quot<Prod<N, P>, Q>,
        Quot<Prod<J, P>, Q>,
    >;
}

/// `base ^ P`.  The value is computed from the same type-level integer as the
/// dimension, so the two cannot disagree.
#[inline]
pub fn pow_integer<P: Integer, D: RationalPower<P, P1>>(base: Qty<D>) -> Qty<D::Output> {
    Qty::from_ex(base.inner.powi(P::I64))
}

/// `base ^ (P/Q)`.
#[inline]
pub fn pow_fraction<P: Integer, Q: Integer, D: RationalPower<P, Q>>(
    base: Qty<D>,
) -> Qty<D::Output> {
    let exponent = base.inner.context().rational(P::I64, Q::I64);
    Qty::from_ex(base.inner.pow(&exponent))
}

/// `√base`.
#[inline]
pub fn sqrt<D: RationalPower<P1, P2>>(base: Qty<D>) -> Qty<D::Output> {
    Qty::from_ex(base.inner.sqrt())
}
