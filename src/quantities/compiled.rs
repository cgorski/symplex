//! Formulas compiled to a fast function that keeps the kinds.

use std::fmt;
use std::marker::PhantomData;

use super::kinds::QuantityKind;
use super::quantity::Quantity;
use super::tuple::{Numbers, Quantities, Room, formulas, in_one_context, names};
use crate::api::expr::Ex;
use crate::base::errors::SymplexError;
use crate::output::lambdify::CompiledFnVec;

/// A function of `f64` quantities, made from formulas by [`compile`] or
/// [`Quantity::compile`]; it knows the kinds of its arguments and of its
/// results.
///
/// `In` and `Out` are types of fast quantities, or tuples of them, so that the
/// function can be kept in a field:
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// struct Spring {
///     force: Compiled<Length<f64>, Force<f64>>,
///     both: Compiled<(Length<f64>, Stiffness<f64>), (Force<f64>, Energy<f64>)>,
/// }
///
/// let ctx = Context::new();
/// quantities!(ctx; x: Length, k: Stiffness);
/// let (force, energy) = (Force::of(&k * &x), Energy::of(&k * &x.pow::<2>() / 2));
/// let stiff = Stiffness::of(ctx.int(200) * NEWTON / (ctx.int(1) * METER));
/// let spring = Spring {
///     force: force.subs(&k, &stiff).compile(&x)?,
///     both: compile((&force, &energy), (&x, &k))?,
/// };
/// assert_eq!(spring.force.call(3.0 * CENTIMETER), 6.0 * NEWTON);
/// let (f, e) = spring.both.call((0.5 * METER, Stiffness::of(8.0 * NEWTON / (1.0 * METER))));
/// assert_eq!((f, e), (4.0 * NEWTON, 1.0 * JOULE));
/// # Ok::<(), SymplexError>(())
/// ```
///
/// A clone shares the compiled program.
pub struct Compiled<In, Out> {
    f: CompiledFnVec,
    kinds: PhantomData<fn(In) -> Out>,
}

impl<In, Out> Clone for Compiled<In, Out> {
    fn clone(&self) -> Self {
        Compiled {
            f: self.f.clone(),
            kinds: PhantomData,
        }
    }
}

impl<In, Out> fmt::Debug for Compiled<In, Out> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.f.fmt(f)
    }
}

/// Compiles formulas to one fast function of the given symbols.
///
/// Both are one reference, or a tuple of one to eight; the function takes and
/// returns fast quantities in the same shape.  What the formulas have in
/// common is computed once.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// let ctx = Context::new();
/// quantities!(ctx; m: Mass, g: Acceleration, h: Length);
/// let weight = Force::of(&m * &g);
/// let energy = Energy::of(&m * &g * &h);
///
/// let f = compile((&weight, &energy), (&m, &g, &h))?;
/// let (w, e) = f.call((2.0 * KILOGRAM, 1.0 * STANDARD_GRAVITY, 3.0 * METER));
/// assert_eq!(w.to_string(), "19.6133 N"); // a `Force<f64>`
/// assert_eq!(e.to_string(), "58.8399 J"); // an `Energy<f64>`
/// # Ok::<(), SymplexError>(())
/// ```
///
/// An argument of another kind does not compile, and neither does a result
/// that is taken for something else:
///
/// ```compile_fail,E0308
/// # use symplex::prelude::*;
/// # use symplex::quantities::{unit::*, *};
/// # fn main() -> Result<(), SymplexError> {
/// # let ctx = Context::new();
/// # quantities!(ctx; m: Mass, g: Acceleration);
/// # let weight = Force::of(&m * &g);
/// let f = compile(&weight, (&m, &g))?;
/// let w = f.call((1.0 * STANDARD_GRAVITY, 2.0 * KILOGRAM)); // in the wrong order
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Those of [`Ex::compile_many`], [`SymplexError::FreeSymbol`] for a symbol
/// that is not listed among them; [`SymplexError::InvalidArgument`] if an
/// argument is no symbol, or is given twice, or if the quantities belong to
/// different contexts.
pub fn compile<In, Out>(
    results: impl Quantities<Fast = Out>,
    args: impl Quantities<Fast = In>,
) -> Result<Compiled<In, Out>, SymplexError> {
    const OPERATION: &str = "compile";
    let results = formulas(&results);
    in_one_context(results.iter().copied().chain(formulas(&args)), OPERATION)?;
    let names = names(&args, OPERATION)?;
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    Ok(Compiled {
        f: Ex::compile_many(&results, &names)?,
        kinds: PhantomData,
    })
}

impl<K: QuantityKind> Quantity<K> {
    /// Compiles the formula to a fast function of the given symbols: one, or
    /// a tuple of one to eight.  Arguments of another kind do not compile, and
    /// the result has the kind of the formula.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, Acceleration, Force, Mass};
    ///
    /// let ctx = Context::new();
    /// let (m, a) = (Mass::symbol(&ctx, "m")?, Acceleration::symbol(&ctx, "a")?);
    /// let f = Force::of(&m * &a).compile((&m, &a))?;
    /// let force: Force<f64> = f.call((2.0 * TONNE, 1.0 * STANDARD_GRAVITY));
    /// assert_eq!(force.to_string(), "19613.3 N");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// Several formulas at once: the function [`compile`].
    ///
    /// # Errors
    ///
    /// Those of [`compile`].
    pub fn compile<In>(
        &self,
        args: impl Quantities<Fast = In>,
    ) -> Result<Compiled<In, Quantity<K, f64>>, SymplexError> {
        compile(self, args)
    }
}

impl<In: Numbers, Out: Numbers> Compiled<In, Out> {
    /// The values of the formulas; NaN where one is not real.
    // `always`: with the hint alone two results took 148 ns, where the bare
    // function takes 80.
    #[inline(always)]
    pub fn call(&self, args: In) -> Out {
        let (mut given, mut found) = (In::Array::EMPTY, Out::Array::EMPTY);
        args.put(&mut given.as_mut().iter_mut());
        // An entry has at most as many numbers as there is room for: the
        // empty slices, and NaN from them, do not occur.
        self.f.call(
            given.as_ref().get(..In::LEN).unwrap_or_default(),
            found.as_mut().get_mut(..Out::LEN).unwrap_or_default(),
        );
        Out::take(&mut found.as_ref().iter())
    }
}
