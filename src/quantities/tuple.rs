//! Several quantities at once: arguments, results and unknowns.

use std::slice::{Iter, IterMut};

use super::kinds::QuantityKind;
use super::quantity::Quantity;
use super::storage::Arithmetic as _;
use crate::api::expr::Ex;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;
use crate::output::codegen::UnitLabel;

/// One exact quantity or several: `&m`, or a tuple of one to eight
/// references, `(&m, &a)`.
///
/// This is how [`compile`](super::compile) takes its formulas and its
/// arguments, and [`solve_system`](super::solve_system) its unknowns.  What
/// comes back has the same shape: [`Fast`](Self::Fast) with numbers,
/// [`Exact`](Self::Exact) with formulas.  A reference to a
/// [`Vector3`](super::Vector3) stands wherever one to a quantity does.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// /// A formula at one point.
/// fn at<A: Quantities>(q: &Energy, args: A, point: A::Fast) -> Result<Energy<f64>, SymplexError> {
///     Ok(q.compile(args)?.call(point))
/// }
///
/// let ctx = Context::new();
/// quantities!(ctx; m: Mass, v: Velocity);
/// let kinetic = Energy::of(&m * &v.pow::<2>() / 2);
/// let e = at(&kinetic, (&m, &v), (2.0 * KILOGRAM, 3.0 * SPEED_OF_LIGHT))?;
/// assert_eq!(e.in_unit(JOULE), 9.0 * 299_792_458f64.powi(2));
/// # Ok::<(), SymplexError>(())
/// ```
///
/// Only the library implements it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is no exact quantity and no tuple of them",
    label = "write `&m` for one, `(&m, &a)` for several",
    note = "a tuple has one to eight references; a `Mass<f64>` is a number, no symbol and no formula"
)]
pub trait Quantities: Entries {
    /// The same with numbers: `(Mass<f64>, Acceleration<f64>)`.
    type Fast: Numbers;
    /// The same with formulas: `(Mass, Acceleration)`.
    type Exact;
    /// The formulas as quantities again; `None` if there are too few.
    #[doc(hidden)]
    fn exact(values: &mut dyn Iterator<Item = Ex>) -> Option<Self::Exact>;
    /// The dimension of each formula, in the order of [`Entries::push_to`].
    #[doc(hidden)]
    fn dimensions(all: &mut Vec<DimValue>);
}

/// The formulas of [`Quantities`], in order.  A trait of its own, outside of
/// `quantities::*`: nobody else can implement `Quantities`, and the import
/// adds no method to a tuple.
pub trait Entries {
    fn push_to<'a>(&'a self, all: &mut Vec<&'a Ex>);
    /// What each formula of [`push_to`](Self::push_to) is, in its order, for
    /// generated code.
    fn push_units(all: &mut Vec<UnitLabel>);
}

/// One place of a tuple: `&Force`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is no reference to an exact quantity",
    label = "write `&m`, for a symbol or a formula `m`",
    note = "a `Mass<f64>` is a number, no symbol and no formula"
)]
pub trait Entry: Entries {
    type Fast: Slot;
    type Exact;
    fn exact(values: &mut dyn Iterator<Item = Ex>) -> Option<Self::Exact>;
    fn dimensions(all: &mut Vec<DimValue>);
}

/// The numbers of one fast quantity, or of a tuple of them.
pub trait Numbers: Sized {
    /// How many.
    const LEN: usize;
    /// Room for them on the stack.
    type Array: Room;
    fn put(self, to: &mut IterMut<'_, f64>);
    fn take(from: &mut Iter<'_, f64>) -> Self;
}

/// One fast quantity as an entry of a tuple.
pub trait Slot: Numbers {
    /// `[f64; 1]`, and `[f64; 3]` for a vector.
    type Width: Width;
}

/// An array of numbers.
pub trait Room: AsRef<[f64]> + AsMut<[f64]> {
    const EMPTY: Self;
}
impl<const N: usize> Room for [f64; N] {
    const EMPTY: Self = [0.0; N];
}

/// The arrays for one to eight entries, each as wide as the widest of them.
/// Without a vector that is the size of the tuple: three numbers for every
/// entry took 88 ns for a call with four arguments and two results, where the
/// bare function takes 78 and this one 79.
pub trait Width {
    type OrWider<B: Width>: Width;
    type For1: Room;
    type For2: Room;
    type For3: Room;
    type For4: Room;
    type For5: Room;
    type For6: Room;
    type For7: Room;
    type For8: Room;
}
macro_rules! width {
    ($n:literal, $B:ident => $Wider:ty) => {
        impl Width for [f64; $n] {
            type OrWider<$B: Width> = $Wider;
            type For1 = [f64; $n];
            type For2 = [f64; 2 * $n];
            type For3 = [f64; 3 * $n];
            type For4 = [f64; 4 * $n];
            type For5 = [f64; 5 * $n];
            type For6 = [f64; 6 * $n];
            type For7 = [f64; 7 * $n];
            type For8 = [f64; 8 * $n];
        }
    };
}
width!(1, B => B);
width!(3, B => [f64; 3]);

impl<K: QuantityKind> Entries for &Quantity<K> {
    fn push_to<'a>(&'a self, all: &mut Vec<&'a Ex>) {
        all.push(&self.value);
    }
    fn push_units(all: &mut Vec<UnitLabel>) {
        all.push(UnitLabel::of::<K>());
    }
}

impl<K: QuantityKind> Entry for &Quantity<K> {
    type Fast = Quantity<K, f64>;
    type Exact = Quantity<K>;
    fn exact(values: &mut dyn Iterator<Item = Ex>) -> Option<Quantity<K>> {
        values.next().map(Quantity::raw)
    }
    fn dimensions(all: &mut Vec<DimValue>) {
        all.push(K::DIM);
    }
}

impl<K: QuantityKind> Quantities for &Quantity<K> {
    type Fast = Quantity<K, f64>;
    type Exact = Quantity<K>;
    fn exact(values: &mut dyn Iterator<Item = Ex>) -> Option<Quantity<K>> {
        <Self as Entry>::exact(values)
    }
    fn dimensions(all: &mut Vec<DimValue>) {
        <Self as Entry>::dimensions(all);
    }
}

impl<K> Numbers for Quantity<K, f64> {
    const LEN: usize = 1;
    type Array = [f64; 1];
    #[inline(always)]
    fn put(self, to: &mut IterMut<'_, f64>) {
        if let Some(place) = to.next() {
            *place = self.value;
        }
    }
    #[inline(always)]
    fn take(from: &mut Iter<'_, f64>) -> Self {
        Quantity::raw(from.next().copied().unwrap_or(f64::NAN))
    }
}

impl<K> Slot for Quantity<K, f64> {
    type Width = [f64; 1];
}

/// The widest of the entries.
macro_rules! widest {
    ($A:ident) => { $A::Width };
    ($A:ident $($B:ident)+) => { <$A::Width as Width>::OrWider<widest!($($B)+)> };
}

macro_rules! tuples {
    ($($Array:ident: $($E:ident $i:tt),+;)+) => { $(
        impl<$($E: Entries),+> Entries for ($($E,)+) {
            fn push_to<'a>(&'a self, all: &mut Vec<&'a Ex>) {
                $(self.$i.push_to(all);)+
            }
            fn push_units(all: &mut Vec<UnitLabel>) {
                $($E::push_units(all);)+
            }
        }
        impl<$($E: Entry),+> Quantities for ($($E,)+) {
            type Fast = ($($E::Fast,)+);
            type Exact = ($($E::Exact,)+);
            fn exact(values: &mut dyn Iterator<Item = Ex>) -> Option<Self::Exact> {
                Some(($($E::exact(values)?,)+))
            }
            fn dimensions(all: &mut Vec<DimValue>) {
                $($E::dimensions(all);)+
            }
        }
        impl<$($E: Slot),+> Numbers for ($($E,)+) {
            const LEN: usize = 0 $(+ $E::LEN)+;
            type Array = <widest!($($E)+) as Width>::$Array;
            #[inline(always)]
            fn put(self, to: &mut IterMut<'_, f64>) {
                $(self.$i.put(to);)+
            }
            #[inline(always)]
            fn take(from: &mut Iter<'_, f64>) -> Self {
                ($($E::take(from),)+)
            }
        }
    )+ };
}
tuples! {
    For1: A 0;
    For2: A 0, B 1;
    For3: A 0, B 1, C 2;
    For4: A 0, B 1, C 2, D 3;
    For5: A 0, B 1, C 2, D 3, E 4;
    For6: A 0, B 1, C 2, D 3, E 4, F 5;
    For7: A 0, B 1, C 2, D 3, E 4, F 5, G 6;
    For8: A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7;
}

/// The formulas of a tuple.
pub(super) fn formulas<T: Quantities>(of: &T) -> Vec<&Ex> {
    let mut all = Vec::new();
    of.push_to(&mut all);
    all
}

/// What the formulas of a tuple are.
pub(super) fn units<T: Quantities>(_: &T) -> Vec<UnitLabel> {
    let mut all = Vec::new();
    T::push_units(&mut all);
    all
}

/// The names of a tuple of symbols, each given once.
pub(super) fn names<T: Quantities>(
    of: &T,
    operation: &'static str,
) -> Result<Vec<String>, SymplexError> {
    let mut names: Vec<String> = Vec::new();
    for e in formulas(of) {
        let refuse = |why: String| SymplexError::invalid_argument(operation, why);
        let Some(symbol) = e.as_symbol() else {
            return Err(refuse(format!("`{e}` is not a symbol")));
        };
        let name = symbol.name();
        if names.contains(&name) {
            return Err(refuse(format!("the symbol `{name}` is given twice")));
        }
        names.push(name);
    }
    Ok(names)
}

/// Formulas from different contexts do not go together: an error, where the
/// operators would panic.
pub(super) fn in_one_context<'a>(
    all: impl IntoIterator<Item = &'a Ex>,
    operation: &'static str,
) -> Result<(), SymplexError> {
    let mut all = all.into_iter();
    let Some(first) = all.next() else {
        return Ok(());
    };
    if all.all(|e| first.goes_with(e)) {
        return Ok(());
    }
    Err(SymplexError::invalid_argument(
        operation,
        "the quantities belong to different contexts",
    ))
}
