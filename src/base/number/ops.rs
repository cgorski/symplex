//! The one macro that writes the operators of the exact number types.
//!
//! A number type supplies, per operator, a function on borrowed operands
//! (`fn(&T, &T) -> T`) and one that updates the left operand in place
//! (`fn(&mut T, &T)`); [`number_ops`] turns the list into every form a
//! caller can write, so that no combination exists for one type or one
//! operator and is missing for another.  `S` is a *scalar* of `T`: for
//! `Rational` each of the twelve primitive integer types and `Integer`
//! (`Integer` has its own macro for these forms, `integer_scalar_ops!`).
//!
//! | form | example | goes through |
//! |---|---|---|
//! | `&T ⊕ &T`, `&T ⊕ T` | `&a + &b` | the borrowed function |
//! | `T ⊕ &T`, `T ⊕ T` | `a + &b` | the in-place function (the left operand's storage is reused) |
//! | `T ⊕= &T`, `T ⊕= T` | `a += &b` | the in-place function |
//! | `S` or `&S` on the right, in the three forms above | `&a * 2`, `a + 1`, `a -= 1` | the same, after `T::from(S)` |
//! | `S` or `&S` on the left of `T` or `&T` | `1 / &a` | the borrowed function, after `T::from(S)` |
//! | `-T`, `-&T` | `-&a` | `neg` |
//! | `Sum`, `Product` over `T` and `&T` | `xs.iter().sum::<T>()` | `+`, `·` from `T::zero()`, `T::one()` |

/// The scalar `s` as a number of type `T`.
#[inline]
pub(super) fn lift<S: Clone, T: From<S>>(s: &S) -> T {
    T::from(s.clone())
}

/// The arithmetic of the number type `$T`: see the [module doc](self).
///
/// `neg` is `fn($T) -> $T`; `scalars` lists the types that may stand on
/// either side of an operator in place of a `$T` (each needs `Clone`, and
/// `$T` needs `From` it); each listed operator names its borrowed function
/// and its in-place function.  `Add` and `Mul` must be among the operators
/// (`Sum` and `Product` use them), and `$T` needs `zero()`, `one()` and
/// `Clone`.
macro_rules! number_ops {
    // `&$L ⊕ &$R`, `&$L ⊕ $R`, `$L ⊕ &$R`, `$L ⊕ $R`, each an expression in
    // two borrowed operands.
    (@forms $T:ty, $Op:ident :: $op:ident, $L:ty, $R:ty, |$a:ident, $b:ident| $value:expr) => {
        impl ::core::ops::$Op<&$R> for &$L {
            type Output = $T;
            #[inline]
            fn $op(self, rhs: &$R) -> $T {
                let ($a, $b) = (self, rhs);
                $value
            }
        }
        impl ::core::ops::$Op<$R> for &$L {
            type Output = $T;
            #[inline]
            fn $op(self, rhs: $R) -> $T {
                let ($a, $b) = (self, &rhs);
                $value
            }
        }
        impl ::core::ops::$Op<&$R> for $L {
            type Output = $T;
            #[inline]
            fn $op(self, rhs: &$R) -> $T {
                let ($a, $b) = (&self, rhs);
                $value
            }
        }
        impl ::core::ops::$Op<$R> for $L {
            type Output = $T;
            #[inline]
            fn $op(self, rhs: $R) -> $T {
                let ($a, $b) = (&self, &rhs);
                $value
            }
        }
    };
    // `$T` on the left: the owned forms update it in place.
    (@right $T:ty, $Op:ident :: $op:ident, $Assign:ident :: $assign:ident, $R:ty, $by_ref:path, $in_place:path, |$b:ident| $rhs:expr) => {
        impl ::core::ops::$Op<&$R> for &$T {
            type Output = $T;
            #[inline]
            fn $op(self, $b: &$R) -> $T {
                $by_ref(self, $rhs)
            }
        }
        impl ::core::ops::$Op<$R> for &$T {
            type Output = $T;
            #[inline]
            fn $op(self, rhs: $R) -> $T {
                let $b = &rhs;
                $by_ref(self, $rhs)
            }
        }
        impl ::core::ops::$Op<&$R> for $T {
            type Output = $T;
            #[inline]
            fn $op(mut self, $b: &$R) -> $T {
                $in_place(&mut self, $rhs);
                self
            }
        }
        impl ::core::ops::$Op<$R> for $T {
            type Output = $T;
            #[inline]
            fn $op(mut self, rhs: $R) -> $T {
                let $b = &rhs;
                $in_place(&mut self, $rhs);
                self
            }
        }
        impl ::core::ops::$Assign<&$R> for $T {
            #[inline]
            fn $assign(&mut self, $b: &$R) {
                $in_place(self, $rhs);
            }
        }
        impl ::core::ops::$Assign<$R> for $T {
            #[inline]
            fn $assign(&mut self, rhs: $R) {
                let $b = &rhs;
                $in_place(self, $rhs);
            }
        }
    };
    // One operator in all of its forms.
    (@op $T:ty, [$($S:ty),*], $Op:ident :: $op:ident, $Assign:ident :: $assign:ident, $by_ref:path, $in_place:path) => {
        $crate::base::number::ops::number_ops!(
            @right $T, $Op::$op, $Assign::$assign, $T, $by_ref, $in_place, |b| b
        );
        $(
            $crate::base::number::ops::number_ops!(
                @right $T, $Op::$op, $Assign::$assign, $S, $by_ref, $in_place,
                |b| &$crate::base::number::ops::lift::<$S, $T>(b)
            );
            $crate::base::number::ops::number_ops!(
                @forms $T, $Op::$op, $S, $T,
                |a, b| $by_ref(&$crate::base::number::ops::lift::<$S, $T>(a), b)
            );
        )*
    };
    (
        $T:ty,
        neg: $neg:path,
        scalars: $scalars:tt,
        { $( $Op:ident :: $op:ident / $Assign:ident :: $assign:ident => $by_ref:path, $in_place:path; )* }
    ) => {
        $(
            $crate::base::number::ops::number_ops!(
                @op $T, $scalars, $Op::$op, $Assign::$assign, $by_ref, $in_place
            );
        )*
        impl ::core::ops::Neg for $T {
            type Output = $T;
            #[inline]
            fn neg(self) -> $T {
                $neg(self)
            }
        }
        impl ::core::ops::Neg for &$T {
            type Output = $T;
            #[inline]
            fn neg(self) -> $T {
                $neg(self.clone())
            }
        }
        impl ::core::iter::Sum for $T {
            fn sum<I: Iterator<Item = $T>>(iter: I) -> $T {
                iter.fold(<$T>::zero(), |acc, x| acc + x)
            }
        }
        impl<'a> ::core::iter::Sum<&'a $T> for $T {
            fn sum<I: Iterator<Item = &'a $T>>(iter: I) -> $T {
                iter.fold(<$T>::zero(), |acc, x| acc + x)
            }
        }
        impl ::core::iter::Product for $T {
            fn product<I: Iterator<Item = $T>>(iter: I) -> $T {
                iter.fold(<$T>::one(), |acc, x| acc * x)
            }
        }
        impl<'a> ::core::iter::Product<&'a $T> for $T {
            fn product<I: Iterator<Item = &'a $T>>(iter: I) -> $T {
                iter.fold(<$T>::one(), |acc, x| acc * x)
            }
        }
    };
}

pub(super) use number_ops;

/// `Serialize` and `Deserialize` of a number type as the string its
/// `Display` prints and its `FromStr` reads; `$expecting` completes "invalid
/// type: …, expected".
macro_rules! serde_as_text {
    ($T:ty, $expecting:literal) => {
        impl ::serde::Serialize for $T {
            fn serialize<S: ::serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_str(self)
            }
        }
        impl<'de> ::serde::Deserialize<'de> for $T {
            fn deserialize<D: ::serde::Deserializer<'de>>(deserializer: D) -> Result<$T, D::Error> {
                struct Text;
                impl ::serde::de::Visitor<'_> for Text {
                    type Value = $T;
                    fn expecting(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                        f.write_str($expecting)
                    }
                    fn visit_str<E: ::serde::de::Error>(self, s: &str) -> Result<$T, E> {
                        s.parse().map_err(E::custom)
                    }
                }
                deserializer.deserialize_str(Text)
            }
        }
    };
}

pub(super) use serde_as_text;
