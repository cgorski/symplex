//! A formula compiled to a fast function that keeps the kinds.

use std::marker::PhantomData;

use super::kinds::QuantityKind;
use super::quantity::Quantity;
use crate::api::expr::Ex;
use crate::base::errors::SymplexError;
use crate::output::lambdify::CompiledFn;

/// A formula compiled by [`Quantity::compile`]: a function of `f64`
/// quantities that knows the kinds of its arguments and of its result.
///
/// `Args` is a tuple of types, `(Mass<f64>, Acceleration<f64>)`.
pub struct CompiledQuantity<Args, K> {
    f: CompiledFn,
    kinds: PhantomData<fn(Args) -> K>,
}

/// The symbols that [`Quantity::compile`] takes: a tuple of one to eight
/// references to quantities.
pub trait CompileArgs {
    /// The arguments of the compiled function.
    type Values: CallArgs;
    /// The names, or an error for what is no symbol.
    fn names(&self) -> Result<Vec<String>, SymplexError>;
}

/// The arguments of [`CompiledQuantity::call`]: a tuple of fast quantities.
pub trait CallArgs {
    /// Calls the compiled function.
    fn call(self, f: &CompiledFn) -> f64;
}

fn name(e: &Ex) -> Result<String, SymplexError> {
    e.as_symbol().map(|s| s.name()).ok_or_else(|| {
        SymplexError::invalid_argument("Quantity::compile", format!("`{e}` is not a symbol"))
    })
}

macro_rules! arguments {
    ($($K:ident $i:tt),+) => {
        impl<$($K: QuantityKind),+> CompileArgs for ($(&Quantity<$K>,)+) {
            type Values = ($(Quantity<$K, f64>,)+);
            fn names(&self) -> Result<Vec<String>, SymplexError> {
                Ok(vec![$(name(&self.$i.value)?),+])
            }
        }
        impl<$($K: QuantityKind),+> CallArgs for ($(Quantity<$K, f64>,)+) {
            #[inline]
            fn call(self, f: &CompiledFn) -> f64 {
                f.call(&[$(self.$i.value),+])
            }
        }
    };
}
arguments!(A 0);
arguments!(A 0, B 1);
arguments!(A 0, B 1, C 2);
arguments!(A 0, B 1, C 2, D 3);
arguments!(A 0, B 1, C 2, D 3, E 4);
arguments!(A 0, B 1, C 2, D 3, E 4, F 5);
arguments!(A 0, B 1, C 2, D 3, E 4, F 5, G 6);
arguments!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7);

impl<K: QuantityKind> Quantity<K> {
    /// Compiles the formula to a fast function of the given symbols (a tuple
    /// of one to eight).  Arguments of another kind do not compile, and the
    /// result has the kind of the formula.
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
    /// # Errors
    ///
    /// Those of [`Ex::compile`], [`SymplexError::FreeSymbol`] for a symbol
    /// that is not listed among them; [`SymplexError::InvalidArgument`] if an
    /// argument is no symbol, or is given twice.
    pub fn compile<A: CompileArgs>(
        &self,
        args: A,
    ) -> Result<CompiledQuantity<A::Values, K>, SymplexError> {
        let names = args.names()?;
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err(SymplexError::invalid_argument(
                    "Quantity::compile",
                    format!("the symbol `{name}` is given twice"),
                ));
            }
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        Ok(CompiledQuantity {
            f: self.value.compile(&names)?,
            kinds: PhantomData,
        })
    }
}

impl<Args: CallArgs, K: QuantityKind> CompiledQuantity<Args, K> {
    /// The value of the formula; NaN where it is not real.
    #[inline]
    pub fn call(&self, args: Args) -> Quantity<K, f64> {
        Quantity::raw(args.call(&self.f))
    }
}
