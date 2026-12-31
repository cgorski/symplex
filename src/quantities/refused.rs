//! Operators that are refused, with a message that says what to write
//! instead.
//!
//! An operator without an impl is reported in the compiler's own words, with
//! a list of the impls there are.  An impl whose bound no program can meet is
//! chosen first, and then the text of the bound is reported.  What the impls
//! compute is right, so that the rest of the line has its type and causes no
//! second error.  The documentation does not show them.

use std::ops;

use super::any::AnyQuantity;
use super::dim::{Dim, DimDiv, DimMul};
use super::kinds::{QuantityKind, class};
use super::quantity::Quantity;
use super::storage::{Arithmetic, Storage};
use super::units::Unit;
use crate::api::expr::Ex;
use crate::base::errors::SymplexError;

/// The kind of no quantity.  It alone meets the bounds on units: that keeps
/// `t * …` open for a temperature `t`, which has no product at all, until the
/// compiler has seen the right side and can report the rule for temperatures.
pub struct Nothing;

/// `40.0 * NEWTON * METER`.
#[diagnostic::on_unimplemented(
    message = "write the units in parentheses: 40.0 * (NEWTON * METER)",
    label = "a quantity times a unit",
    note = "a unit used as a constant is a quantity: `1.0 * STANDARD_GRAVITY`"
)]
pub trait UnitAfterQuantity {}
#[diagnostic::do_not_recommend]
impl UnitAfterQuantity for Unit<Nothing> {}

/// `90.0 * KILOMETER / HOUR`.
#[diagnostic::on_unimplemented(
    message = "write the units in parentheses: 90.0 * (KILOMETER / HOUR)",
    label = "a quantity divided by a unit",
    note = "a unit used as a constant is a quantity: `1.0 * STANDARD_GRAVITY`"
)]
pub trait UnitUnderQuantity {}
#[diagnostic::do_not_recommend]
impl UnitUnderQuantity for Unit<Nothing> {}

macro_rules! unit_after_quantity {
    ($([$Q:ty] [$U:ty];)*) => { $(
        #[doc(hidden)]
        impl<A: QuantityKind, B: QuantityKind, V: Storage> ops::Mul<$U> for $Q
        where
            Unit<B>: UnitAfterQuantity,
            A::Dim: DimMul<B::Dim>,
        {
            type Output = Quantity<<A::Dim as DimMul<B::Dim>>::Out, V>;
            fn mul(self, unit: $U) -> Self::Output {
                Quantity::raw(Arithmetic::to_si(&self.value, &unit))
            }
        }
        #[doc(hidden)]
        impl<A: QuantityKind, B: QuantityKind, V: Storage> ops::Div<$U> for $Q
        where
            Unit<B>: UnitUnderQuantity,
            A::Dim: DimDiv<B::Dim>,
        {
            type Output = Quantity<<A::Dim as DimDiv<B::Dim>>::Out, V>;
            fn div(self, unit: $U) -> Self::Output {
                Quantity::raw(Arithmetic::count_in(&self.value, &unit))
            }
        }
    )* };
}
unit_after_quantity! {
    [Quantity<A, V>] [Unit<B>];
    [Quantity<A, V>] [&Unit<B>];
    [&Quantity<A, V>] [Unit<B>];
    [&Quantity<A, V>] [&Unit<B>];
}

/// `5 * METER`.
#[diagnostic::on_unimplemented(
    message = "write `5.0 * METER`, or `ctx.int(5) * METER` for an exact quantity",
    label = "a whole number times a unit"
)]
pub trait UnitAfterInteger {}

#[doc(hidden)]
impl<K> ops::Mul<Unit<K>> for i32
where
    Unit<K>: UnitAfterInteger,
{
    type Output = Quantity<K, f64>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        f64::from(self) * unit
    }
}

/// `q * ctx.pi()`.  The other way round, `ctx.pi() * q`, the bound `Scalar` of
/// the operators of `Ex` has the message.
#[diagnostic::on_unimplemented(
    message = "a quantity times an expression without a unit: write `q.scaled(&ctx.pi())`",
    label = "an expression without a unit",
    note = "an expression that stands for a quantity needs its unit: `x * METER`"
)]
pub trait ExpressionAfterQuantity {}

macro_rules! expression_after_quantity {
    ($([$Q:ty] [$X:ty];)*) => { $(
        #[doc(hidden)]
        impl<K: QuantityKind> ops::Mul<$X> for $Q
        where
            Quantity<K>: ExpressionAfterQuantity,
        {
            type Output = Quantity<K>;
            fn mul(self, x: $X) -> Self::Output {
                Quantity::raw(&self.value * x)
            }
        }
    )* };
}
expression_after_quantity! {
    [Quantity<K>] [Ex];
    [Quantity<K>] [&Ex];
    [&Quantity<K>] [Ex];
    [&Quantity<K>] [&Ex];
}

/// `let v: Velocity<f64> = (distance / time).into();`
#[diagnostic::on_unimplemented(
    message = "an unnamed product gets its name with `of`, not with `into`: `Velocity::of(…)`",
    label = "no conversion"
)]
pub trait NameByInto<K> {}

#[doc(hidden)]
impl<K, V, L, M, T, I, H, N, J> From<Quantity<Dim<L, M, T, I, H, N, J>, V>> for Quantity<K, V>
where
    K: QuantityKind<Class = class::Plain>,
    Dim<L, M, T, I, H, N, J>: NameByInto<K>,
{
    fn from(q: Quantity<Dim<L, M, T, I, H, N, J>, V>) -> Self {
        Quantity::raw(q.value)
    }
}

/// `a * b` and `a * 1.5` for quantities whose kinds are known at run time.
#[diagnostic::on_unimplemented(
    message = "an `AnyQuantity` has no operators, because each can fail: write `a.try_mul(&b)?`",
    label = "`try_add`, `try_sub`, `try_mul`, `try_div`",
    note = "a plain number goes in with `a.try_scaled(&1.5)?`; into the types leads `a.try_into_kind()?`"
)]
pub trait OperatorAtRunTime {}
#[diagnostic::do_not_recommend]
impl OperatorAtRunTime for AnyQuantity<Nothing> {}

// The storage of the right side is a parameter of its own: only then does the
// compiler choose an impl before it asks for the bound, and reports the bound.
macro_rules! operator_at_run_time {
    ($($Tr:ident $f:ident;)*) => { $(
        operator_at_run_time!(@one $Tr $f [AnyQuantity<V>] [AnyQuantity<W>]);
        operator_at_run_time!(@one $Tr $f [AnyQuantity<V>] [&AnyQuantity<W>]);
        operator_at_run_time!(@one $Tr $f [&AnyQuantity<V>] [AnyQuantity<W>]);
        operator_at_run_time!(@one $Tr $f [&AnyQuantity<V>] [&AnyQuantity<W>]);
    )* };
    (@one $Tr:ident $f:ident [$L:ty] [$R:ty]) => {
        #[doc(hidden)]
        impl<V, W> ops::$Tr<$R> for $L
        where
            AnyQuantity<W>: OperatorAtRunTime,
        {
            type Output = Result<AnyQuantity<V>, SymplexError>;
            fn $f(self, _: $R) -> Self::Output {
                Err(no_operators())
            }
        }
    };
    (@number $Tr:ident $f:ident [$($Q:ty),*]) => { $(
        #[doc(hidden)]
        impl<V> ops::$Tr<f64> for $Q
        where
            AnyQuantity<V>: OperatorAtRunTime,
        {
            type Output = Result<AnyQuantity<V>, SymplexError>;
            fn $f(self, _: f64) -> Self::Output {
                Err(no_operators())
            }
        }
        #[doc(hidden)]
        impl<V> ops::$Tr<$Q> for f64
        where
            AnyQuantity<V>: OperatorAtRunTime,
        {
            type Output = Result<AnyQuantity<V>, SymplexError>;
            fn $f(self, _: $Q) -> Self::Output {
                Err(no_operators())
            }
        }
    )* };
}
operator_at_run_time! {
    Add add;
    Sub sub;
    Mul mul;
    Div div;
}
operator_at_run_time!(@number Mul mul [AnyQuantity<V>, &AnyQuantity<V>]);
operator_at_run_time!(@number Div div [AnyQuantity<V>, &AnyQuantity<V>]);

fn no_operators() -> SymplexError {
    SymplexError::invalid_argument(
        "AnyQuantity",
        "no operators: use `try_add`, `try_sub`, `try_mul`, `try_div`, `try_scaled`",
    )
}
