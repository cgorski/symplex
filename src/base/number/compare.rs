//! `==` and `<` between the exact number types and the primitive integers, and
//! the conversions from a borrowed number.
//!
//! `n == 3`, `0 < q`, `q == n`: a number is compared with a literal as it is
//! added to one, without building a number of its own type first.  The other
//! side of the convenience: the type of the right side of `==` is no longer
//! determined by the left one, so `n == s.parse().unwrap()` has to say
//! `s.parse::<Integer>()`.

use std::cmp::Ordering;

use num_bigint::BigInt;

use super::{Integer, Rational};

/// `==` and the order between `$T` and `$S`, in both directions, from one
/// function `fn(&$T, &$S) -> Ordering` and one `fn(&$T, &$S) -> bool`.
macro_rules! mixed_comparison {
    ($T:ty, $S:ty, $eq:expr, $cmp:expr) => {
        impl PartialEq<$S> for $T {
            #[inline]
            fn eq(&self, other: &$S) -> bool {
                $eq(self, other)
            }
        }
        impl PartialEq<$T> for $S {
            #[inline]
            fn eq(&self, other: &$T) -> bool {
                $eq(other, self)
            }
        }
        impl PartialOrd<$S> for $T {
            #[inline]
            fn partial_cmp(&self, other: &$S) -> Option<Ordering> {
                Some($cmp(self, other))
            }
        }
        impl PartialOrd<$T> for $S {
            #[inline]
            fn partial_cmp(&self, other: &$T) -> Option<Ordering> {
                Some($cmp(other, self).reverse())
            }
        }
    };
}

macro_rules! with_primitives {
    ($($S:ty),+) => {$(
        mixed_comparison!(
            Integer, $S,
            |n: &Integer, s: &$S| n.0 == BigInt::from(*s),
            |n: &Integer, s: &$S| n.0.cmp(&BigInt::from(*s))
        );
        mixed_comparison!(
            Rational, $S,
            |q: &Rational, s: &$S| q.is_integer() && q.numer().0 == BigInt::from(*s),
            |q: &Rational, s: &$S| q.cmp(&Rational::from(*s))
        );
    )+};
}

with_primitives!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

mixed_comparison!(
    Rational,
    Integer,
    |q: &Rational, n: &Integer| q.is_integer() && q.numer() == n,
    |q: &Rational, n: &Integer| q.numer().cmp(&(q.denom() * n))
);

impl From<&Integer> for Integer {
    /// A copy: a function that takes `impl Into<Integer>` takes `&n` too.
    #[inline]
    fn from(n: &Integer) -> Integer {
        n.clone()
    }
}

impl From<&Integer> for Rational {
    #[inline]
    fn from(n: &Integer) -> Rational {
        Rational::from(n.clone())
    }
}

impl From<&Rational> for Rational {
    /// A copy: a function that takes `impl Into<Rational>` takes `&q` too.
    #[inline]
    fn from(q: &Rational) -> Rational {
        q.clone()
    }
}
