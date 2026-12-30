//! The exponents of a dimension: numbers as types, in half steps from −16 to
//! 16.  Each has a name of its own (`P1` is 1, `N1_2` is −1/2), because the
//! compiler prints it in its messages; `typenum` computes the sums.

use std::ops::{Add, Mul, Sub};

use typenum::Integer;

/// An exponent.
pub trait Num: 'static {
    /// The exponent, counted in half steps.
    const HALVES: i8;
}

/// `Self + B`.
#[diagnostic::on_unimplemented(
    message = "a power in this product is beyond ±16",
    label = "the exponents `{Self}` + `{B}` are out of range"
)]
pub trait NumAdd<B>: Num {
    type Out: Num;
}

/// `Self − B`.
#[diagnostic::on_unimplemented(
    message = "a power in this quotient is beyond ±16",
    label = "the exponents `{Self}` − `{B}` are out of range"
)]
pub trait NumSub<B>: Num {
    type Out: Num;
}

/// `Self · E`, `E` an [`Exp`].
#[diagnostic::on_unimplemented(
    message = "this power is beyond ±16",
    label = "the exponent `{Self}` times `{E}` is out of range"
)]
pub trait NumPow<E>: Num {
    type Out: Num;
}

/// `Self / 2`, where the half exists.
#[diagnostic::on_unimplemented(
    message = "this root has no dimension",
    label = "the exponent `{Self}` cannot be halved",
    note = "exponents count in halves: m^(1/2) exists, its square root does not"
)]
pub trait NumRoot: Num {
    type Out: Num;
}

/// The integer of `pow::<3>()`, as a type.
pub struct Exp<const E: i8>;

/// The number of `typenum` for an [`Exp`].
pub trait IntExp {
    type T: Integer;
}

/// The number of `typenum` behind a name.
pub trait Named: Num {
    type T: Integer;
}

/// The way back: the name of a number of `typenum`.
#[diagnostic::on_unimplemented(message = "a power in this result is beyond ±16")]
pub trait ToNum {
    type N: Num;
}

macro_rules! exponents_of_pow {
    ($($e:literal $t:ident;)*) => { $(
        impl IntExp for Exp<$e> {
            type T = typenum::$t;
        }
    )* };
}

/// Name, half steps, the number of `typenum`.
macro_rules! numbers {
    ($($n:ident $v:literal $t:ident;)*) => { $(
        pub struct $n;
        impl Num for $n {
            const HALVES: i8 = $v;
        }
        impl Named for $n {
            type T = typenum::$t;
        }
        impl ToNum for typenum::$t {
            type N = $n;
        }
    )* };
}

/// A number and its half.
macro_rules! halves {
    ($($n:ident $h:ident;)*) => { $(
        impl NumRoot for $n {
            type Out = $h;
        }
    )* };
}

exponents_of_pow! {
    -12 N12; -11 N11; -10 N10; -9 N9; -8 N8; -7 N7; -6 N6; -5 N5; -4 N4;
    -3 N3; -2 N2; -1 N1; 0 Z0; 1 P1; 2 P2; 3 P3; 4 P4; 5 P5;
    6 P6; 7 P7; 8 P8; 9 P9; 10 P10; 11 P11; 12 P12;
}

numbers! {
    N16 -32 N32; N31_2 -31 N31; N15 -30 N30; N29_2 -29 N29; N14 -28 N28; N27_2 -27 N27;
    N13 -26 N26; N25_2 -25 N25; N12 -24 N24; N23_2 -23 N23; N11 -22 N22; N21_2 -21 N21;
    N10 -20 N20; N19_2 -19 N19; N9 -18 N18; N17_2 -17 N17; N8 -16 N16; N15_2 -15 N15;
    N7 -14 N14; N13_2 -13 N13; N6 -12 N12; N11_2 -11 N11; N5 -10 N10; N9_2 -9 N9;
    N4 -8 N8; N7_2 -7 N7; N3 -6 N6; N5_2 -5 N5; N2 -4 N4; N3_2 -3 N3;
    N1 -2 N2; N1_2 -1 N1; Z0 0 Z0; P1_2 1 P1; P1 2 P2; P3_2 3 P3;
    P2 4 P4; P5_2 5 P5; P3 6 P6; P7_2 7 P7; P4 8 P8; P9_2 9 P9;
    P5 10 P10; P11_2 11 P11; P6 12 P12; P13_2 13 P13; P7 14 P14; P15_2 15 P15;
    P8 16 P16; P17_2 17 P17; P9 18 P18; P19_2 19 P19; P10 20 P20; P21_2 21 P21;
    P11 22 P22; P23_2 23 P23; P12 24 P24; P25_2 25 P25; P13 26 P26; P27_2 27 P27;
    P14 28 P28; P29_2 29 P29; P15 30 P30; P31_2 31 P31; P16 32 P32;
}

halves! {
    N16 N8; N15 N15_2; N14 N7; N13 N13_2; N12 N6; N11 N11_2; N10 N5; N9 N9_2;
    N8 N4; N7 N7_2; N6 N3; N5 N5_2; N4 N2; N3 N3_2; N2 N1; N1 N1_2;
    Z0 Z0; P1 P1_2; P2 P1; P3 P3_2; P4 P2; P5 P5_2; P6 P3; P7 P7_2;
    P8 P4; P9 P9_2; P10 P5; P11 P11_2; P12 P6; P13 P13_2; P14 P7; P15 P15_2;
    P16 P8;
}

#[diagnostic::do_not_recommend]
impl<A, B> NumAdd<B> for A
where
    A: Named<T: Add<B::T, Output: ToNum>>,
    B: Named,
{
    type Out = <<A::T as Add<B::T>>::Output as ToNum>::N;
}

#[diagnostic::do_not_recommend]
impl<A, B> NumSub<B> for A
where
    A: Named<T: Sub<B::T, Output: ToNum>>,
    B: Named,
{
    type Out = <<A::T as Sub<B::T>>::Output as ToNum>::N;
}

#[diagnostic::do_not_recommend]
impl<A, E> NumPow<E> for A
where
    A: Named<T: Mul<E::T, Output: ToNum>>,
    E: IntExp,
{
    type Out = <<A::T as Mul<E::T>>::Output as ToNum>::N;
}
