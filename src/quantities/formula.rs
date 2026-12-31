//! What `dim!` expands to, beside the ordinary operators and methods of
//! [`Quantity`].
//!
//! The macro has no rules of its own.  Here is only what the operators do not
//! need: the words for a name that is no quantity or is kept the other way,
//! and the power of a pure number with any exponent.

use super::kinds::{IsQuantity, PureNumber, QuantityKind};
use super::quantity::Quantity;
use super::storage::Storage;
use super::tables::kind;
use crate::api::expr::Ex;

/// The kind of a quantity type: `kind::Energy` for `Energy`, whatever its
/// storage.
pub type KindOf<Q> = <Q as IsQuantity>::Kind;

/// A name in `dim!(ctx, …)`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` in `dim!` is no quantity",
    label = "no quantity",
    note = "an expression that stands for a length is `&x * METER`, one that stands for a pure number `Ratio::from_si(x)`; a unit or a constant of nature is bound first: `let c = ctx.int(1) * SPEED_OF_LIGHT;`"
)]
pub trait ExactName {
    /// The kind of the quantity.
    type Kind: QuantityKind;
    /// A copy.
    fn get(&self) -> Quantity<Self::Kind>;
}
impl<K: QuantityKind, V: KeptExact> ExactName for Quantity<K, V> {
    type Kind = K;
    fn get(&self) -> Quantity<K> {
        Quantity::raw(self.value.kept())
    }
}
impl<T: ExactName + ?Sized> ExactName for &T {
    type Kind = T::Kind;
    fn get(&self) -> Quantity<T::Kind> {
        (**self).get()
    }
}

/// How the names in `dim!(ctx, …)` are kept.
#[diagnostic::on_unimplemented(
    message = "a quantity in `{Self}` in a `dim!` with a context, which is for exact quantities",
    label = "kept as `{Self}`",
    note = "leave the context out: `dim!(Energy: m * v^2 / 2)`"
)]
pub trait KeptExact {
    /// A copy.
    fn kept(&self) -> Ex;
}
impl KeptExact for Ex {
    fn kept(&self) -> Ex {
        self.clone()
    }
}

/// A name in `dim!(…)` without a context.
#[diagnostic::on_unimplemented(
    message = "`{Self}` in `dim!` is no quantity",
    label = "neither a quantity nor an `f64`",
    note = "a unit or a constant of nature is bound first: `let c = 1.0 * SPEED_OF_LIGHT;`"
)]
pub trait FastName {
    /// The kind of the quantity.
    type Kind: QuantityKind;
    /// A copy.
    fn get(&self) -> Quantity<Self::Kind, f64>;
}
impl<K: QuantityKind, V: KeptFast> FastName for Quantity<K, V> {
    type Kind = K;
    #[inline]
    fn get(&self) -> Quantity<K, f64> {
        Quantity::raw(self.value.kept())
    }
}
/// A bare `f64` is a pure number, as it is beside `*`, `/`, `+` and `-`.
impl FastName for f64 {
    type Kind = kind::Ratio;
    #[inline]
    fn get(&self) -> Quantity<kind::Ratio, f64> {
        Quantity::raw(*self)
    }
}
impl<T: FastName + ?Sized> FastName for &T {
    type Kind = T::Kind;
    #[inline]
    fn get(&self) -> Quantity<T::Kind, f64> {
        (**self).get()
    }
}

/// How the names in `dim!(…)` without a context are kept.
#[diagnostic::on_unimplemented(
    message = "an exact quantity in a `dim!` without a context, which is for `f64`",
    label = "exact, a formula",
    note = "write `dim!(ctx, Force: m * a)`, with the `Context` first"
)]
pub trait KeptFast {
    /// A copy.
    fn kept(&self) -> f64;
}
impl KeptFast for f64 {
    #[inline]
    fn kept(&self) -> f64 {
        *self
    }
}

/// The quantity of this name, for a `dim!` with a context.
pub fn exact_name<T: ExactName + ?Sized>(name: &T) -> Quantity<T::Kind> {
    name.get()
}

/// The quantity of this name, for a `dim!` without one.
#[inline]
pub fn fast_name<T: FastName + ?Sized>(name: &T) -> Quantity<T::Kind, f64> {
    name.get()
}

/// What has a power with any exponent.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no power with this exponent",
    label = "only a pure number has",
    note = "beside a dimension an exponent is a number, whole or half, from −12 to 12: `l^3`, `l^(-1/2)`; for any other divide by a quantity of the same kind first: `(l / l0)^n`"
)]
pub trait AnyPower {}
#[diagnostic::do_not_recommend]
impl<K: PureNumber> AnyPower for K {}

/// What can be an exponent.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is no exponent",
    label = "an exponent is a pure number",
    note = "divide by a quantity of the same kind first: `2^(t / t0)`"
)]
pub trait Exponent {}
#[diagnostic::do_not_recommend]
impl<K: PureNumber> Exponent for K {}

/// `base ^ exponent` for pure numbers.
#[inline]
pub fn power<A: AnyPower, B: Exponent, V: Storage>(
    base: &Quantity<A, V>,
    exponent: &Quantity<B, V>,
) -> Quantity<kind::Ratio, V> {
    Quantity::raw(base.value.powf(&exponent.value))
}
