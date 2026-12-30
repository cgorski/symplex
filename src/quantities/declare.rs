//! `quantity!`: kinds of one's own.

/// Declares a kind of one's own, by a formula of known ones.
///
/// `quantity!(pub Snap(SnapKind) = Length / Time^4)` declares the quantity
/// `Snap` (a type alias with a storage, like
/// [`Force`](crate::quantities::Force)) and its label `SnapKind`, for units:
/// `Unit<SnapKind>`.
///
/// ```
/// use symplex::quantities::{unit::*, *};
///
/// quantity!(
///     /// The wear of a brake pad per braking.
///     pub Wear(WearKind) = Length / Energy
/// );
/// quantity!(pub Stokes(StokesKind): "St" = Length^2 / Time);
/// quantity!(pub Toughness(ToughnessKind) = Pressure * sqrt(Length));
///
/// const UM_PER_MJ: Unit<WearKind> = MICROMETER.per(KILOJOULE).named();
/// let w = Wear::of(3.0 * MICROMETER / (2.0 * KILOJOULE));
/// assert_eq!(w.in_unit(UM_PER_MJ), 1.5);
/// assert_eq!(Stokes::of(3.0 * SQUARE_METER / (2.0 * SECOND)).to_string(), "1.5 St");
/// let k = Toughness::of(2.0 * MEGAPASCAL * (4.0 * METER).sqrt());
/// assert_eq!(k.to_string(), "4000000 kg/(√m·s²)");
/// ```
///
/// The formula is read from left to right: factors joined by `*` and `/`,
/// each a quantity, a power `Length^2` or a root `sqrt(Length)`.  An inverse
/// starts with [`Ratio`](crate::quantities::Ratio): `Ratio / Time`.  The
/// text after the colon is the symbol of the coherent SI unit; without it
/// the unit is written in base units.
///
/// The new kind is an ordinary one: it adds to itself and to an unnamed
/// product of its dimension, and to no other name.
#[macro_export]
macro_rules! quantity {
    // The dimension of `A * B^2 / sqrt(C)`, from left to right.
    (@dim sqrt($a:ident) $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Sqrt<$a>] $($r)*) };
    (@dim $a:ident ^ $e:literal $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Pow<$a, $e>] $($r)*) };
    (@dim $a:ident $($r:tt)*) => { $crate::quantity!(@go [$a] $($r)*) };
    (@go [$q:ty]) => { $crate::quantities::__private::DimOf<$q> };
    (@go [$q:ty] * sqrt($a:ident) $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Times<$q, $crate::quantities::Sqrt<$a>>] $($r)*) };
    (@go [$q:ty] / sqrt($a:ident) $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Per<$q, $crate::quantities::Sqrt<$a>>] $($r)*) };
    (@go [$q:ty] * $a:ident ^ $e:literal $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Times<$q, $crate::quantities::Pow<$a, $e>>] $($r)*) };
    (@go [$q:ty] / $a:ident ^ $e:literal $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Per<$q, $crate::quantities::Pow<$a, $e>>] $($r)*) };
    (@go [$q:ty] * $a:ident $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Times<$q, $a>] $($r)*) };
    (@go [$q:ty] / $a:ident $($r:tt)*) => { $crate::quantity!(@go [$crate::quantities::Per<$q, $a>] $($r)*) };
    (@declare [$(#[$m:meta])*] $v:vis $Alias:ident, $Kind:ident, [$($unit:expr)?], $($formula:tt)+) => {
        #[doc = concat!("The kind of a [`", stringify!($Alias), "`].")]
        $v struct $Kind;
        impl $crate::quantities::QuantityKind for $Kind {
            type Dim = $crate::quantity!(@dim $($formula)+);
            type Class = $crate::quantities::class::Plain;
            const NAME: &'static str = stringify!($Alias);
            const UNIT: &'static [(&'static str, i8)] = &[$($unit)?];
        }
        #[doc = concat!("`", stringify!($($formula)+), "`")]
        #[doc = ""]
        $(#[$m])*
        $v type $Alias<V = $crate::quantities::__private::Exact> = $crate::quantities::Quantity<$Kind, V>;
    };
    ($(#[$m:meta])* $v:vis $Alias:ident($Kind:ident): $symbol:literal = $($formula:tt)+) => {
        $crate::quantity!(@declare [$(#[$m])*] $v $Alias, $Kind, [($symbol, 2)], $($formula)+);
    };
    ($(#[$m:meta])* $v:vis $Alias:ident($Kind:ident) = $($formula:tt)+) => {
        $crate::quantity!(@declare [$(#[$m])*] $v $Alias, $Kind, [], $($formula)+);
    };
}
