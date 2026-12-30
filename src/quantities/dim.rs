//! Dimensions as types, and their arithmetic.

use std::fmt;
use std::marker::PhantomData;

use super::kinds::{QuantityKind, class};
use super::num::{Num, NumAdd, NumPow, NumRoot, NumSub};
use super::text::{self, Style};
use crate::base::dimension::DimValue;

/// The powers of m, kg, s, A, K, mol, cd: `P2` is 2, `N1` is −1, `P1_2` is
/// 1/2.  The kind of a product nobody has named yet.
#[allow(clippy::type_complexity)] // seven names, one per base quantity
pub struct Dim<L, M, T, I, H, N, J>(PhantomData<fn() -> (L, M, T, I, H, N, J)>);

/// A [`Dim`].
pub trait Dimension: QuantityKind<Dim = Self> + Sized {
    /// The powers, as a value.
    const VALUE: DimValue;
}

impl<L: Num, M: Num, T: Num, I: Num, H: Num, N: Num, J: Num> Dimension
    for Dim<L, M, T, I, H, N, J>
{
    const VALUE: DimValue = DimValue([
        L::HALVES,
        M::HALVES,
        T::HALVES,
        I::HALVES,
        H::HALVES,
        N::HALVES,
        J::HALVES,
    ]);
}

impl<L: Num, M: Num, T: Num, I: Num, H: Num, N: Num, J: Num> QuantityKind
    for Dim<L, M, T, I, H, N, J>
{
    type Dim = Self;
    type Class = class::Bare;
    const NAME: &'static str = "";
    const UNIT: &'static [(&'static str, i8)] = &[];
}

/// The dimension of a product or a quotient.
macro_rules! of_two {
    ($(#[$doc:meta])* $Tr:ident, $Op:ident, $msg:literal) => {
        $(#[$doc])*
        #[diagnostic::on_unimplemented(message = $msg, label = "`{Self}` and `{R}`")]
        pub trait $Tr<R> {
            type Out: Dimension;
        }
        #[diagnostic::do_not_recommend]
        impl<L, M, T, I, H, N, J, L2, M2, T2, I2, H2, N2, J2>
            $Tr<Dim<L2, M2, T2, I2, H2, N2, J2>> for Dim<L, M, T, I, H, N, J>
        where
            L: $Op<L2>,
            M: $Op<M2>,
            T: $Op<T2>,
            I: $Op<I2>,
            H: $Op<H2>,
            N: $Op<N2>,
            J: $Op<J2>,
        {
            type Out = Dim<L::Out, M::Out, T::Out, I::Out, H::Out, N::Out, J::Out>;
        }
    };
}
of_two!(
    /// The dimension of `a * b`.
    DimMul,
    NumAdd,
    "a power in this product is beyond ±16"
);
of_two!(
    /// The dimension of `a / b`.
    DimDiv,
    NumSub,
    "a power in this quotient is beyond ±16"
);

/// The dimension of `a.pow::<E>()`; `E` is an [`Exp`](super::num::Exp).
#[diagnostic::on_unimplemented(
    message = "a power in this result is beyond ±16",
    label = "`{Self}` and the exponent `{E}`"
)]
pub trait DimPow<E> {
    type Out: Dimension;
}
#[diagnostic::do_not_recommend]
impl<L, M, T, I, H, N, J, E> DimPow<E> for Dim<L, M, T, I, H, N, J>
where
    L: NumPow<E>,
    M: NumPow<E>,
    T: NumPow<E>,
    I: NumPow<E>,
    H: NumPow<E>,
    N: NumPow<E>,
    J: NumPow<E>,
{
    type Out = Dim<L::Out, M::Out, T::Out, I::Out, H::Out, N::Out, J::Out>;
}

/// The dimension of `a.sqrt()`.
#[diagnostic::on_unimplemented(
    message = "this root does not exist: the powers of a dimension count in half steps",
    label = "the square root of `{Self}`"
)]
pub trait DimRoot {
    type Out: Dimension;
}
#[diagnostic::do_not_recommend]
impl<L, M, T, I, H, N, J> DimRoot for Dim<L, M, T, I, H, N, J>
where
    L: NumRoot,
    M: NumRoot,
    T: NumRoot,
    I: NumRoot,
    H: NumRoot,
    N: NumRoot,
    J: NumRoot,
{
    type Out = Dim<L::Out, M::Out, T::Out, I::Out, H::Out, N::Out, J::Out>;
}

/// The dimension in base units, in the order of the SI brochure:
/// `kg·m²/s²`; nothing for a pure number.
pub(crate) fn write_dim(dim: DimValue, style: Style) -> String {
    let DimValue([length, mass, time, current, temperature, amount, luminous]) = dim;
    let parts = [
        ("kg", mass),
        ("m", length),
        ("s", time),
        ("A", current),
        ("K", temperature),
        ("mol", amount),
        ("cd", luminous),
    ];
    text::write(style, parts.into_iter())
}

/// In base units: `kg·m²/s²`; `{:#}` writes ASCII, `kg*m^2/s^2`.
///
/// ```
/// use symplex::quantities::Energy;
/// assert_eq!(Energy::dimension().to_string(), "kg·m²/s²");
/// assert_eq!(format!("{:#}", Energy::dimension()), "kg*m^2/s^2");
/// ```
impl fmt::Display for DimValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&write_dim(*self, Style::of(f)))
    }
}
