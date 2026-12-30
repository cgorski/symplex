//! [`Symbol`]: a variable — an expression that is known to be a symbol;
//! [`FunctionSymbol`]: the name of an undefined function; and
//! [`UnknownFunction`]: what a differential equation is solved for.
//!
//! # Status: the types exist, the functions do not use them yet
//!
//! In this release nothing in the crate returns or takes a `Symbol` or an
//! `UnknownFunction`: [`Context::symbol`] and
//! [`Context::symbol_with`] still return an [`Ex`], and a variable parameter
//! (`e.diff(&x)`) is still an `&Ex`.  A `Symbol` is made from an expression,
//! with [`Ex::as_symbol`] or `Symbol::try_from(ex)`.
//!
//! What will change, in one later release before 1.0:
//!
//! * `Context::symbol`, `symbol_with`, `symbols` and `symbols_indexed` return
//!   `Symbol`s;
//! * a parameter that has to be a variable becomes `&Symbol`, so that
//!   `f.limit(&zero, &x)`, with its arguments swapped, no longer compiles;
//! * the ODE and recurrence solvers take `impl Into<UnknownFunction>`.
//!
//! `let x = ctx.symbol("x"); (&x * &x + 1).diff(&x)` compiles before and
//! after.  The programs under `tests/ui_symbol/` (driven by
//! `tests/ui_symbol_tests.rs`) hold what has to keep compiling, what must
//! not compile, and what waits for a change inside the crate.
//!
//! # What is implemented here
//!
//! | Item | Notes |
//! |---|---|
//! | `Deref<Target = Ex>` | Every expression method works on a `Symbol`; `&Symbol` coerces to `&Ex`. |
//! | `name`, `assumptions`, `as_ex`, `into_ex`, `is_wildcard` | The five inherent methods; none of the names exists on `Ex` (rule S-1). |
//! | `From<Symbol> for Ex`, `From<&Symbol> for Ex` | The second clones the handle. |
//! | `TryFrom<Ex> for Symbol`, `TryFrom<&Ex> for Symbol` | `Err(InvalidArgument)` for an expression that is not a symbol. |
//! | `AsRef<Ex>`, `AsRef<Symbol>`, `Borrow<Ex>` | `Borrow` is lawful: `Eq` and `Hash` are those of the `Ex`. |
//! | [`ToEx`] for `Symbol` and `&Symbol`; [`ZeroForm`] for `Symbol` | The crate's own bounds that an `Ex` satisfies (rule S-2): "number or expression" parameters, the equations of `linsolve`. |
//! | `PartialEq`, `Eq`, `Hash`; `PartialEq<Ex>` both ways; `PartialEq<Symbol>` for [`ExprView`] | Structural, as on `Ex`.  The last is for the closure of `replace`: `\|e\| (e == x).then(…)`. |
//! | `Display` (the name), `Debug` (`Symbol(x)`) | |
//! | `+ - * /` | `Symbol` / `&Symbol` with `Symbol`, `&Symbol`, `Ex`, `&Ex` on either side; any [`Scalar`] on the right; `i64`, `f64`, `BigInt`, `Ratio<BigInt>` on the left.  The result is always an `Ex`. |
//! | unary `-` | On `Symbol` and `&Symbol`. |
//! | `Ex += Symbol` (and `-=`, `*=`, `/=`) | With `Symbol` and `&Symbol` on the right. |
//! | `Sum` and `Product` of `Symbol` and `&Symbol`, for `Ex` and `Option<Ex>` | `xs.iter().sum::<Ex>()` for a list of symbols. |
//! | `Matrix * Symbol`, `Symbol * Matrix`, `Matrix / Symbol`; the same for `Quaternion` | The forms `Matrix` and `Quaternion` have with an `Ex` scalar. |
//!
//! # What is deliberately *not* implemented
//!
//! * **Compound assignment on a `Symbol`** (`x += 1`): the result could not
//!   stay a symbol.
//! * **`Default`, `PartialOrd`/`Ord`, serde**: identifiers have no order
//!   (sort by [`Symbol::name`]); an expression is serialised with its
//!   context.
//! * **What `src/units` needs** (it is the layer above this one, so the
//!   impls belong there): `units::qty::IntoEx` for `Symbol` and `&Symbol`
//!   (`Length::from_ex(&x)`); `tests/ui_symbol/pending/` has the case.  A
//!   quantity is not multiplied by a symbol, as it is not by a raw `Ex`.
//!
//! Two rules keep the type transparent, and `tests/v36/v36_s20v_symbol.rs`
//! checks both against the sources: **S-1**, a method of `Symbol`, inherent
//! or from a trait, never has the name of an inherent method of `Ex` (method
//! lookup would find it first and change what `x.lt(&y)` means); **S-2**, a
//! trait bound that an `Ex` satisfies is satisfied by `Symbol` and by
//! `&Symbol` where `&Ex` satisfies it.  A new `impl … for Ex` needs its twin
//! here.
//!
//! # Operator scheme
//!
//! The same scheme as [`expr_ops`](crate::api::expr_ops): concrete impls for
//! the expression operands, one impl generic over [`Scalar`] for a number on
//! the right (so `&x + 1` has exactly one candidate that accepts an integer
//! literal), and the four explicit left-hand number types (so `2 * &x` has
//! exactly one integer candidate).  Every impl forwards to the `&Ex`
//! operator of `expr_ops`, so a `Symbol` operand builds the same node, takes
//! the same lock and raises the same cross-context panic as the `Ex` it is.
//!
//! 98 operator impls are added here to the 70 of `expr_ops`: 48 expression ⊕
//! expression, 8 generic scalar on the right, 32 scalar on the left, 2 `Neg`,
//! 8 compound assignments on `Ex`.  The 24 scaling forms of `Matrix` and
//! `Quaternion` and the 8 `Sum`/`Product` impls are counted separately.

use std::borrow::Borrow;
use std::fmt::{self, Write as _};
use std::hash;
use std::iter;
use std::ops;
use std::sync::Arc;

use num_bigint::BigInt;
use smallvec::SmallVec;

use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::api::expr_ops::{Scalar, ToEx};
use crate::api::expr_solve_ext::ZeroForm;
use crate::api::expr_view::ExprView;
use crate::base::assumptions::{Assumption, Assumptions};
use crate::base::errors::SymplexError;
use crate::base::func::Func;
use crate::base::node::{ExprId, ExprNode, SymbolId};
use crate::base::numeric::Q;
use crate::domains::matrix::Matrix;
use crate::domains::quaternion::Quaternion;
use crate::output::parse;
use crate::transforms::pattern;

// ═══════════════════════════════════════════════════════════════════════════
// The type
// ═══════════════════════════════════════════════════════════════════════════

/// A variable: a named symbol of a [`Context`].
///
/// A `Symbol` *is* an expression — it dereferences to [`Ex`], so every
/// expression method and every `&Ex` parameter accepts it — that is known to
/// be a symbol.
///
/// # Functions still return `Ex`
///
/// The type is new, and nothing in the crate returns or takes it yet:
/// [`Context::symbol`] returns an [`Ex`], and `diff`, `limit`, `solve` take
/// their variable as an `&Ex` (which a `&Symbol` coerces to).  Until that
/// changes, a `Symbol` is made from an expression, with
/// [`Ex::as_symbol`] or `Symbol::try_from(ex)`.  A later release before 1.0
/// makes `Context::symbol` return a `Symbol` and variable parameters
/// `&Symbol`; code that writes `let x = ctx.symbol("x"); e.diff(&x)`
/// compiles unchanged then, and swapped arguments (`e.limit(&zero, &x)`)
/// become a compile error.  What that change asks of user code is a
/// conversion, `Ex::from(&x)` or `x.clone().into()`, where an owned `Ex` is
/// expected: an argument by value, a list that mixes symbols and
/// expressions, a `let mut` variable that starts as a symbol.
///
/// # What `Deref` does not give
///
/// * `x.clone()` is a `Symbol`: write `Ex::from(&x)` or `x.as_ex().clone()`
///   for an owned expression.
/// * A list literal that mixes symbols and expressions by value needs the
///   symbols converted.
/// * There is no `x += 1`: the sum is not a symbol.
///
/// As a key of a `HashMap` or `HashSet` a `Symbol` is as sound as an `Ex`
/// (`Eq` and `Hash` read two ids), and clippy's `mutable_key_type` fires for
/// it in the same way; name the type in `ignore-interior-mutability` of your
/// `clippy.toml`.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let x = Symbol::try_from(ctx.symbol("x"))?;
/// let e = &x * &x + 1;
/// assert_eq!(format!("{}", e.diff(&x)), "2*x");
/// assert_eq!(x.name(), "x");
/// assert_eq!(format!("{x:?}"), "Symbol(x)");
/// assert!(Symbol::try_from(e).is_err());
/// # Ok::<(), SymplexError>(())
/// ```
#[derive(Clone)]
#[must_use]
pub struct Symbol {
    /// Invariant: a symbol node.
    ex: Ex,
}

impl ops::Deref for Symbol {
    type Target = Ex;

    #[inline]
    fn deref(&self) -> &Ex {
        &self.ex
    }
}

/// `true` if `ex` is a symbol node.
fn is_symbol_node(ex: &Ex) -> bool {
    matches!(ex.inner.read().arena.node(ex.raw_id()), ExprNode::Symbol(_))
}

impl Symbol {
    /// The symbol's name.
    ///
    /// An owned `String`: the name lives behind the context's lock.
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let theta = Symbol::try_from(ctx.symbol("theta"))?;
    /// assert_eq!(theta.name(), "theta");
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use]
    pub fn name(&self) -> String {
        let inner = self.ex.inner.read();
        match inner.arena.node(self.ex.raw_id()) {
            ExprNode::Symbol(sid) => inner.arena.symbols.name(*sid).to_owned(),
            // Not reachable: every constructor checks the node kind.
            _ => String::new(),
        }
    }

    /// The assumptions declared on the symbol, with their consequences (a
    /// symbol declared positive is real).
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let t = Symbol::try_from(ctx.symbol_with("t", &[Assumption::Positive])?)?;
    /// let x = Symbol::try_from(ctx.symbol("x"))?;
    /// assert_ne!(t.assumptions(), Assumptions::default());
    /// assert_eq!(x.assumptions(), Assumptions::default());
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use]
    pub fn assumptions(&self) -> Assumptions {
        let inner = self.ex.inner.read();
        match inner.arena.node(self.ex.raw_id()) {
            ExprNode::Symbol(sid) => inner.arena.symbol_assumptions(*sid),
            // Not reachable: every constructor checks the node kind.
            _ => Assumptions::default(),
        }
    }

    /// The symbol as an expression: the explicit spelling of the deref.
    #[inline]
    #[must_use]
    pub fn as_ex(&self) -> &Ex {
        &self.ex
    }

    /// The symbol as an owned expression.
    #[inline]
    #[must_use]
    pub fn into_ex(self) -> Ex {
        self.ex
    }

    /// `true` if the name makes the symbol a wildcard of a rewrite rule: at
    /// least two characters, the last of them an underscore.
    ///
    /// `a_` matches one expression, `a__` (a sequence wildcard, for which
    /// this is `true` as well) any number of terms or factors; see
    /// [`Rule`](crate::api::expr_rules_ext::Rule).
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let symbol = |name: &str| Symbol::try_from(ctx.symbol(name));
    /// assert!(symbol("a_")?.is_wildcard());
    /// assert!(symbol("rest__")?.is_wildcard());
    /// assert!(!symbol("a")?.is_wildcard());
    /// assert!(!symbol("a_1")?.is_wildcard());
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use]
    pub fn is_wildcard(&self) -> bool {
        // The test the rule compiler itself applies to the symbols of a
        // left-hand side.
        pattern::is_wild_symbol(&self.ex.inner.read().arena, self.ex.raw_id())
    }
}

impl Ex {
    /// `true` if this expression is a symbol.
    ///
    /// Structural: `x` is a symbol, `2*x` and `sin(x)` are not.
    #[must_use]
    pub fn is_symbol(&self) -> bool {
        is_symbol_node(self)
    }

    /// This expression as a [`Symbol`], or `None` if it is not a symbol.
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// assert_eq!(x.as_symbol().map(|s| s.name()), Some("x".to_string()));
    /// assert!((&x + 1).as_symbol().is_none());
    /// ```
    #[must_use]
    pub fn as_symbol(&self) -> Option<Symbol> {
        is_symbol_node(self).then(|| Symbol { ex: self.clone() })
    }
}

impl Context {
    /// **Temporary.**  [`symbol`](Context::symbol) returning a [`Symbol`], for
    /// the compile contract and the crate's own code that is written against
    /// the type before `Context::symbol` changes its return type; it goes
    /// away then.
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty, as [`symbol`](Context::symbol) does.
    #[doc(hidden)]
    pub fn symbol_typed(&self, name: &str) -> Symbol {
        Symbol {
            ex: self.symbol(name),
        }
    }

    /// **Temporary.**  [`symbol_with`](Context::symbol_with) returning a
    /// [`Symbol`]; see [`symbol_typed`](Context::symbol_typed).
    ///
    /// # Errors
    ///
    /// Those of [`symbol_with`](Context::symbol_with).
    #[doc(hidden)]
    pub fn symbol_typed_with(
        &self,
        name: &str,
        assumptions: &[Assumption],
    ) -> Result<Symbol, SymplexError> {
        self.symbol_with(name, assumptions).map(|ex| Symbol { ex })
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Conversions
// ═══════════════════════════════════════════════════════════════════════════

impl From<Symbol> for Ex {
    #[inline]
    fn from(symbol: Symbol) -> Ex {
        symbol.ex
    }
}

impl From<&Symbol> for Ex {
    #[inline]
    fn from(symbol: &Symbol) -> Ex {
        symbol.ex.clone()
    }
}

/// A text that takes 120 characters (a line and a half of a terminal) and
/// then stops the printer: a shared subexpression is printed each time it
/// occurs, so the full text can be exponentially longer than the expression
/// has nodes.
struct Clipped {
    text: String,
    room: usize,
}

impl fmt::Write for Clipped {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for c in s.chars() {
            if self.room == 0 {
                self.text.push('…');
                return Err(fmt::Error);
            }
            self.room -= 1;
            self.text.push(c);
        }
        Ok(())
    }
}

/// The error of `Symbol::try_from` for an expression that is not a symbol.
fn not_a_symbol(ex: &Ex) -> SymplexError {
    let mut shown = Clipped {
        text: String::new(),
        room: 120,
    };
    // An error here is the clip itself; what was printed so far is kept.
    let _ = write!(shown, "{ex}");
    SymplexError::invalid_argument(
        "Symbol::try_from",
        format!("the expression `{}` is not a symbol", shown.text),
    )
}

impl TryFrom<Ex> for Symbol {
    type Error = SymplexError;

    fn try_from(ex: Ex) -> Result<Symbol, SymplexError> {
        if is_symbol_node(&ex) {
            Ok(Symbol { ex })
        } else {
            Err(not_a_symbol(&ex))
        }
    }
}

impl TryFrom<&Ex> for Symbol {
    type Error = SymplexError;

    fn try_from(ex: &Ex) -> Result<Symbol, SymplexError> {
        ex.as_symbol().ok_or_else(|| not_a_symbol(ex))
    }
}

impl AsRef<Ex> for Symbol {
    #[inline]
    fn as_ref(&self) -> &Ex {
        &self.ex
    }
}

impl AsRef<Symbol> for Symbol {
    #[inline]
    fn as_ref(&self) -> &Symbol {
        self
    }
}

/// Lawful: `Eq` and `Hash` of a `Symbol` are those of its `Ex`, so a
/// `HashMap<Symbol, _>` can be looked up with an `&Ex`.
impl Borrow<Ex> for Symbol {
    #[inline]
    fn borrow(&self) -> &Ex {
        &self.ex
    }
}

impl ToEx for Symbol {
    #[inline]
    fn to_ex(&self, ctx: &Context) -> Ex {
        self.ex.to_ex(ctx)
    }
}

impl ToEx for &Symbol {
    #[inline]
    fn to_ex(&self, ctx: &Context) -> Ex {
        self.ex.to_ex(ctx)
    }
}

/// The equation `symbol = 0`, as for the `Ex` it is (`&Symbol` has it
/// through the blanket impl for references).
impl ZeroForm for Symbol {
    #[inline]
    fn to_zero_form(&self) -> Ex {
        self.ex.clone()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Comparison, hashing, printing — those of the expression it is
// ═══════════════════════════════════════════════════════════════════════════

impl PartialEq for Symbol {
    #[inline]
    fn eq(&self, other: &Symbol) -> bool {
        self.ex == other.ex
    }
}

impl Eq for Symbol {}

impl hash::Hash for Symbol {
    #[inline]
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        self.ex.hash(state);
    }
}

impl PartialEq<Ex> for Symbol {
    #[inline]
    fn eq(&self, other: &Ex) -> bool {
        self.ex == *other
    }
}

impl PartialEq<Symbol> for Ex {
    #[inline]
    fn eq(&self, other: &Symbol) -> bool {
        *self == other.ex
    }
}

/// As `ExprView == Ex`: the node the view looks at is the symbol's node.
impl PartialEq<Symbol> for ExprView<'_> {
    #[inline]
    fn eq(&self, other: &Symbol) -> bool {
        *self == other.ex
    }
}

impl PartialEq<&Symbol> for ExprView<'_> {
    #[inline]
    fn eq(&self, other: &&Symbol) -> bool {
        *self == other.ex
    }
}

/// The name, as the expression prints.
impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.ex, f)
    }
}

/// `Symbol(x)` (an `Ex` prints `Ex(x)`).
impl fmt::Debug for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Symbol(")?;
        fmt::Display::fmt(&self.ex, f)?;
        f.write_str(")")
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Operators: expression ⊕ expression, at least one side a symbol
// ═══════════════════════════════════════════════════════════════════════════
//
// One concrete impl per pair of operand types, as `expr_ops` has for `Ex`
// and `&Ex`.  All four operand types are `AsRef<Ex>`.

macro_rules! impl_symbol_binop {
    ($trait:ident, $method:ident; $( ($l:ty, $r:ty) ),+ $(,)?) => { $(
        impl ops::$trait<$r> for $l {
            type Output = Ex;
            #[inline]
            fn $method(self, rhs: $r) -> Ex {
                let l: &Ex = <$l as AsRef<Ex>>::as_ref(&self);
                let r: &Ex = <$r as AsRef<Ex>>::as_ref(&rhs);
                ops::$trait::$method(l, r)
            }
        }
    )+ };
}

macro_rules! impl_symbol_binops {
    ($( $trait:ident, $method:ident );+ $(;)?) => { $(
        impl_symbol_binop!($trait, $method;
            (Symbol, Symbol), (Symbol, &Symbol), (&Symbol, Symbol), (&Symbol, &Symbol),
            (Symbol, Ex), (Symbol, &Ex), (&Symbol, Ex), (&Symbol, &Ex),
            (Ex, Symbol), (Ex, &Symbol), (&Ex, Symbol), (&Ex, &Symbol),
        );
    )+ };
}

impl_symbol_binops!(Add, add; Sub, sub; Mul, mul; Div, div);

// ── Neg ────────────────────────────────────────────────────────────────

impl ops::Neg for Symbol {
    type Output = Ex;
    #[inline]
    fn neg(self) -> Ex {
        -&self.ex
    }
}

impl ops::Neg for &Symbol {
    type Output = Ex;
    #[inline]
    fn neg(self) -> Ex {
        -&self.ex
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Operators: symbol ⊕ scalar (generic over `Scalar`)
// ═══════════════════════════════════════════════════════════════════════════
//
// A single generic impl per operator and operand, as for `Ex`: it is what
// keeps `let e = &x + 1;` inferable.

macro_rules! impl_symbol_scalar_rhs {
    ($( $trait:ident, $method:ident );+ $(;)?) => { $(
        impl<T: Scalar> ops::$trait<T> for Symbol {
            type Output = Ex;
            #[inline]
            fn $method(self, rhs: T) -> Ex {
                ops::$trait::$method(&self.ex, rhs)
            }
        }
        impl<T: Scalar> ops::$trait<T> for &Symbol {
            type Output = Ex;
            #[inline]
            fn $method(self, rhs: T) -> Ex {
                ops::$trait::$method(&self.ex, rhs)
            }
        }
    )+ };
}

impl_symbol_scalar_rhs!(Add, add; Sub, sub; Mul, mul; Div, div);

// ═══════════════════════════════════════════════════════════════════════════
// Operators: scalar ⊕ symbol (explicit types only)
// ═══════════════════════════════════════════════════════════════════════════
//
// The same four left-hand types as for `Ex`, and for the same reason: every
// further integer type would make `2 * &x` ambiguous.

macro_rules! impl_symbol_scalar_lhs {
    ($( $t:ty ),+ $(,)?) => { $(
        impl_symbol_scalar_lhs!(@op $t, Add, add);
        impl_symbol_scalar_lhs!(@op $t, Sub, sub);
        impl_symbol_scalar_lhs!(@op $t, Mul, mul);
        impl_symbol_scalar_lhs!(@op $t, Div, div);
    )+ };
    (@op $t:ty, $trait:ident, $method:ident) => {
        impl ops::$trait<Symbol> for $t {
            type Output = Ex;
            #[inline]
            fn $method(self, rhs: Symbol) -> Ex {
                ops::$trait::$method(self, &rhs.ex)
            }
        }
        impl ops::$trait<&Symbol> for $t {
            type Output = Ex;
            #[inline]
            fn $method(self, rhs: &Symbol) -> Ex {
                ops::$trait::$method(self, &rhs.ex)
            }
        }
    };
}

impl_symbol_scalar_lhs!(i64, f64, BigInt, Q);

// ═══════════════════════════════════════════════════════════════════════════
// Compound assignment on `Ex` with a symbol on the right
// ═══════════════════════════════════════════════════════════════════════════
//
// There is none on `Symbol`: `x += 1` could not stay a symbol.

macro_rules! impl_symbol_assign {
    ($( $trait:ident, $method:ident, $op:tt );+ $(;)?) => { $(
        impl ops::$trait<Symbol> for Ex {
            #[inline]
            fn $method(&mut self, rhs: Symbol) {
                *self = &*self $op &rhs.ex;
            }
        }
        impl ops::$trait<&Symbol> for Ex {
            #[inline]
            fn $method(&mut self, rhs: &Symbol) {
                *self = &*self $op &rhs.ex;
            }
        }
    )+ };
}

impl_symbol_assign!(
    AddAssign, add_assign, +;
    SubAssign, sub_assign, -;
    MulAssign, mul_assign, *;
    DivAssign, div_assign, /
);

// ═══════════════════════════════════════════════════════════════════════════
// Sum and product of symbols
// ═══════════════════════════════════════════════════════════════════════════
//
// What `expr_ops` has for iterators over `Ex` and `&Ex`, which these forward
// to: the same node, `None` on an empty iterator for `Option<Ex>`, and for
// `Ex` the documented panic there (`Context::sum` has a context to build `0`
// in).

macro_rules! impl_symbol_fold {
    ($( $trait:ident, $method:ident );+ $(;)?) => { $(
        impl_symbol_fold!(@out Ex, $trait, $method);
        impl_symbol_fold!(@out Option<Ex>, $trait, $method);
    )+ };
    (@out $out:ty, $trait:ident, $method:ident) => {
        impl iter::$trait<Symbol> for $out {
            fn $method<I: Iterator<Item = Symbol>>(iter: I) -> $out {
                iter.map(Symbol::into_ex).$method()
            }
        }
        impl<'a> iter::$trait<&'a Symbol> for $out {
            fn $method<I: Iterator<Item = &'a Symbol>>(iter: I) -> $out {
                iter.map(Symbol::as_ex).$method()
            }
        }
    };
}

impl_symbol_fold!(Sum, sum; Product, product);

// ═══════════════════════════════════════════════════════════════════════════
// Matrix ⊗ symbol, Quaternion ⊗ symbol: the forms the two types have with
// an `Ex` scalar
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_symbol_scaling {
    ($( $t:ident ),+ $(,)?) => { $(
        impl_symbol_scaling!(@pair $t, $t, Symbol);
        impl_symbol_scaling!(@pair $t, $t, &Symbol);
        impl_symbol_scaling!(@pair $t, &$t, Symbol);
        impl_symbol_scaling!(@pair $t, &$t, &Symbol);
    )+ };
    (@pair $out:ident, $m:ty, $s:ty) => {
        impl ops::Mul<$s> for $m {
            type Output = $out;
            #[inline]
            fn mul(self, rhs: $s) -> $out {
                self * <$s as AsRef<Ex>>::as_ref(&rhs)
            }
        }
        impl ops::Mul<$m> for $s {
            type Output = $out;
            #[inline]
            fn mul(self, rhs: $m) -> $out {
                <$s as AsRef<Ex>>::as_ref(&self) * rhs
            }
        }
        impl ops::Div<$s> for $m {
            type Output = $out;
            #[inline]
            fn div(self, rhs: $s) -> $out {
                self / <$s as AsRef<Ex>>::as_ref(&rhs)
            }
        }
    };
}

impl_symbol_scaling!(Matrix, Quaternion);

// ═══════════════════════════════════════════════════════════════════════════
// FunctionSymbol: the name of an undefined function
// ═══════════════════════════════════════════════════════════════════════════

/// The name of an undefined function: `f`.  `f.apply(&[&x])` is the
/// expression `f(x)`.
///
/// `f` alone is not an expression, so it is not an [`Ex`] and has no
/// operators.  [`Context::function`] makes one and checks the name;
/// [`apply`](Self::apply) cannot fail after that.
/// [`Context::apply`] stays the way to build a call from a name in one step,
/// built-in functions included; the two build the same expression.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let f = ctx.function("f")?;
/// let fx = f.apply(&[&x]);
/// assert_eq!(format!("{fx}"), "f(x)");
/// assert_eq!(fx, ctx.apply("f", &[&x])?);
/// assert_eq!(format!("{}", fx.diff(&x)), "Derivative(f(x), x)");
/// assert_eq!(f.name(), "f");
/// # Ok::<(), SymplexError>(())
/// ```
#[derive(Clone)]
#[must_use]
pub struct FunctionSymbol {
    ctx: Context,
    /// Invariant: a name that [`Context::function`] accepts.
    name: SymbolId,
}

impl FunctionSymbol {
    /// The function's name.
    ///
    /// An owned `String`: the name lives behind the context's lock.
    #[must_use]
    pub fn name(&self) -> String {
        self.ctx
            .inner
            .read()
            .arena
            .symbols
            .name(self.name)
            .to_owned()
    }

    /// The function applied to `args`: the expression `f(x, y)`.
    ///
    /// `args` may hold `Ex`, `&Ex`, [`Symbol`] or `&Symbol`.  The number of
    /// arguments is free, and `f(x)` and `f(x, y)` are unrelated.
    ///
    /// # Panics
    ///
    /// Panics if an argument belongs to another context than the function
    /// (the crate-wide cross-context logic error).
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    /// let g = ctx.function("g")?;
    /// assert_eq!(format!("{}", g.apply(&[&x * 2, y.sin()])), "g(2*x, sin(y))");
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use]
    pub fn apply(&self, args: &[impl AsRef<Ex>]) -> Ex {
        let ids: SmallVec<[ExprId; 2]> = args.iter().map(|a| self.ctx.own_id(a.as_ref())).collect();
        let mut inner = self.ctx.inner.write();
        let id = inner.arena.intern(ExprNode::Apply(self.name, ids));
        drop(inner);
        Ex::from_raw_parts(self.ctx.id, Arc::clone(&self.ctx.inner), id)
    }
}

impl Context {
    /// The undefined function `name`, to be applied with
    /// [`FunctionSymbol::apply`].
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `name` is
    ///
    /// * empty,
    /// * the name of a built-in function (`sin`, `log`, `besselj`, …; compared
    ///   ignoring ASCII case, as the parser reads it): what it builds is not
    ///   an undefined function; use the method (`x.sin()`) or
    ///   [`Context::apply`],
    /// * reserved for internal use (`__ei_asym`, …).
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// assert!(ctx.function("f").is_ok());
    /// for name in ["", "sin", "Sin", "besselj", "__ei_asym"] {
    ///     assert!(matches!(ctx.function(name), Err(SymplexError::InvalidArgument { .. })));
    /// }
    /// ```
    pub fn function(&self, name: &str) -> Result<FunctionSymbol, SymplexError> {
        let refused = |reason: String| SymplexError::invalid_argument("Context::function", reason);
        if name.is_empty() {
            return Err(refused("function name cannot be empty".to_owned()));
        }
        if Func::is_internal_name(name) {
            return Err(refused(format!(
                "function name '{name}' is reserved for internal use"
            )));
        }
        let mut inner = self.inner.write();
        // The test of `Context::apply`: `None` is an undefined function, with
        // any number of arguments.
        if parse::builtin_call(&mut inner.arena, name, &[]).is_some() {
            return Err(refused(format!(
                "'{name}' is a built-in function; apply it with its method or `Context::apply`"
            )));
        }
        let name = inner.arena.symbols.intern(name);
        drop(inner);
        Ok(FunctionSymbol {
            ctx: self.clone(),
            name,
        })
    }
}

/// Two handles are equal if they name the same function of the same context.
impl PartialEq for FunctionSymbol {
    #[inline]
    fn eq(&self, other: &FunctionSymbol) -> bool {
        self.ctx.id == other.ctx.id && self.name == other.name
    }
}

impl Eq for FunctionSymbol {}

impl hash::Hash for FunctionSymbol {
    #[inline]
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        self.ctx.id.hash(state);
        self.name.hash(state);
    }
}

/// The name.
impl fmt::Display for FunctionSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// `FunctionSymbol(f)`.
impl fmt::Debug for FunctionSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FunctionSymbol({self})")
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// UnknownFunction: what an equation is solved for
// ═══════════════════════════════════════════════════════════════════════════

/// What a differential equation or a recurrence is solved for: the `y` of
/// `y′ = y`.
///
/// A [`Symbol`] converts into it (`y` stands for `y(x)`, as in the equations
/// that [`Ex::solve_ode`] reads), so a function with a parameter
/// `unknown: impl Into<UnknownFunction>` is called with `&y`.  An expression
/// does not: `y′` or `2*y` is not an unknown, and that is a compile error.
///
/// **No function takes one yet**: `solve_ode` and its relatives still take
/// `&Ex`.  They change together with the variable parameters (see
/// [`Symbol`]); writing the unknown as the application `y(x)` can be added
/// to this type after that without changing a signature.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::symbol::UnknownFunction;
///
/// fn describe(unknown: impl Into<UnknownFunction>) -> String {
///     format!("{:?}", unknown.into())
/// }
///
/// let ctx = Context::new();
/// let y = Symbol::try_from(ctx.symbol("y"))?;
/// assert_eq!(describe(&y), "UnknownFunction(y)");
/// assert_eq!(describe(y), "UnknownFunction(y)");
/// # Ok::<(), SymplexError>(())
/// ```
#[derive(Clone)]
pub struct UnknownFunction {
    symbol: Symbol,
}

impl From<Symbol> for UnknownFunction {
    #[inline]
    fn from(symbol: Symbol) -> UnknownFunction {
        UnknownFunction { symbol }
    }
}

impl From<&Symbol> for UnknownFunction {
    #[inline]
    fn from(symbol: &Symbol) -> UnknownFunction {
        UnknownFunction {
            symbol: symbol.clone(),
        }
    }
}

/// `UnknownFunction(y)`.
impl fmt::Debug for UnknownFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UnknownFunction({})", self.symbol)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;

    fn ctx_xy() -> (Context, Symbol, Symbol) {
        let ctx = Context::new();
        let x = ctx.symbol_typed("x");
        let y = ctx.symbol_typed("y");
        (ctx, x, y)
    }

    #[test]
    fn name_assumptions_and_views() {
        let ctx = Context::new();
        let x = ctx.symbol_typed("x");
        assert_eq!(x.name(), "x");
        assert_eq!(x.assumptions(), Assumptions::default());
        assert_eq!(x.as_ex(), &ctx.symbol("x"));
        assert_eq!(x.clone().into_ex(), ctx.symbol("x"));
        let t = ctx.symbol_typed_with("t", &[Assumption::Positive]).unwrap();
        assert_eq!(t.is_positive(), Some(true));
        assert_ne!(t.assumptions(), Assumptions::default());
        assert!(
            ctx.symbol_typed_with("u", &[Assumption::Positive, Assumption::Negative])
                .is_err()
        );
    }

    #[test]
    fn conversions_accept_symbols_only() {
        let (ctx, x, _) = ctx_xy();
        assert_eq!(Ex::from(&x), ctx.symbol("x"));
        assert_eq!(Ex::from(x.clone()), ctx.symbol("x"));
        assert_eq!(Symbol::try_from(ctx.symbol("x")).unwrap(), x);
        assert_eq!(Symbol::try_from(&ctx.symbol("x")).unwrap(), x);
        let err = Symbol::try_from(&x + 1).unwrap_err();
        assert!(matches!(err, SymplexError::InvalidArgument { .. }));
        assert_eq!(
            err.to_string(),
            SymplexError::invalid_argument(
                "Symbol::try_from",
                "the expression `x + 1` is not a symbol"
            )
            .to_string()
        );
        assert!(Symbol::try_from(&ctx.int(3)).is_err());
        assert!(Symbol::try_from(&ctx.pi()).is_err());
        assert!(ctx.symbol("x").is_symbol());
        assert!(!x.sin().is_symbol());
        assert_eq!(ctx.symbol("x").as_symbol(), Some(x.clone()));
        assert_eq!(x.sin().as_symbol(), None);
        assert_eq!(x.to_ex(&ctx), ctx.symbol("x"));
        assert_eq!(<&Symbol as ToEx>::to_ex(&&x, &ctx), ctx.symbol("x"));
    }

    // clippy sees the `Arc<RwLock<…>>` inside a handle; `Eq` and `Hash` read
    // the two ids only, so a handle is a sound key (as an `Ex` is).
    #[allow(clippy::mutable_key_type)]
    #[test]
    fn eq_hash_and_borrow_are_those_of_the_ex() {
        let (ctx, x, y) = ctx_xy();
        assert_eq!(x, x.clone());
        assert_ne!(x, y);
        assert_eq!(x, ctx.symbol("x"));
        assert_eq!(ctx.symbol("x"), x);
        assert_ne!(ctx.symbol("y"), x);
        let set: HashSet<Symbol> = [x.clone(), y.clone(), x.clone()].into_iter().collect();
        assert_eq!(set.len(), 2);
        // `Borrow<Ex>`: a map keyed by symbols is looked up with an expression.
        let mut by_symbol: HashMap<Symbol, i32> = HashMap::new();
        by_symbol.insert(x.clone(), 1);
        assert_eq!(by_symbol.get(&ctx.symbol("x")), Some(&1));
        assert_eq!(by_symbol.get(&x), Some(&1));
        assert_eq!(by_symbol.get(&ctx.symbol("y")), None);
        let mut by_ex: HashMap<Ex, i32> = HashMap::new();
        by_ex.insert(Ex::from(&x), 2);
        assert_eq!(by_ex.get(x.as_ex()), Some(&2));
    }

    // `v == &y` is the point: the impl for `&Symbol`.
    #[allow(clippy::op_ref)]
    #[test]
    fn expr_view_compares_with_a_symbol() {
        let (ctx, x, y) = ctx_xy();
        let e = &x + &y;
        let swapped = e.replace(|v| (v == x).then(|| Ex::from(&y)));
        assert_eq!(swapped, ctx.symbol("y") * 2);
        let by_ref = e.replace(|v| (v == &y).then(|| Ex::from(&x)));
        assert_eq!(by_ref, ctx.symbol("x") * 2);
    }

    #[test]
    fn display_and_debug() {
        let (_, x, _) = ctx_xy();
        assert_eq!(format!("{x}"), "x");
        assert_eq!(format!("{x:?}"), "Symbol(x)");
        assert_eq!(format!("{:?}", Ex::from(&x)), "Ex(x)");
    }

    /// Every operator form with a symbol builds the node the same form
    /// builds with the `Ex` the symbol is.
    #[test]
    fn operators_match_the_ex_operators() {
        let (ctx, x, y) = ctx_xy();
        let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
        macro_rules! check {
            ($op:tt) => {
                let want = &ex $op &ey;
                assert_eq!(&x $op &y, want);
                assert_eq!(&x $op y.clone(), want);
                assert_eq!(x.clone() $op &y, want);
                assert_eq!(x.clone() $op y.clone(), want);
                assert_eq!(&x $op &ey, want);
                assert_eq!(&x $op ey.clone(), want);
                assert_eq!(x.clone() $op &ey, want);
                assert_eq!(x.clone() $op ey.clone(), want);
                assert_eq!(&ex $op &y, want);
                assert_eq!(&ex $op y.clone(), want);
                assert_eq!(ex.clone() $op &y, want);
                assert_eq!(ex.clone() $op y.clone(), want);
                assert_eq!(&x $op 2, &ex $op 2);
                assert_eq!(x.clone() $op 2_u64, &ex $op 2_u64);
                assert_eq!(&x $op 0.5, &ex $op 0.5);
                assert_eq!(&x $op BigInt::from(7), &ex $op BigInt::from(7));
                assert_eq!(2 $op &x, 2 $op &ex);
                assert_eq!(2 $op x.clone(), 2 $op &ex);
                assert_eq!(0.5 $op &x, 0.5 $op &ex);
                assert_eq!(BigInt::from(7) $op &x, BigInt::from(7) $op &ex);
                assert_eq!(Q::new(1.into(), 3.into()) $op &x, Q::new(1.into(), 3.into()) $op &ex);
            };
        }
        check!(+);
        check!(-);
        check!(*);
        check!(/);
        assert_eq!(-&x, -&ex);
        assert_eq!(-x.clone(), -&ex);
    }

    #[test]
    fn compound_assignment_on_ex() {
        let (ctx, x, y) = ctx_xy();
        let mut e = ctx.int(1);
        e += &x;
        e *= y.clone();
        e -= &y;
        e /= x.clone();
        let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
        assert_eq!(e, ((ctx.int(1) + &ex) * &ey - &ey) / &ex);
    }

    #[test]
    fn matrix_scalar_forms() {
        let (ctx, x, _) = ctx_xy();
        let ex = ctx.symbol("x");
        let m = Matrix::identity(&ctx, 2).unwrap();
        assert_eq!(&m * &x, &m * &ex);
        assert_eq!(m.clone() * x.clone(), &m * &ex);
        assert_eq!(&x * &m, &ex * &m);
        assert_eq!(x.clone() * m.clone(), &ex * &m);
        assert_eq!(&m / &x, &m / &ex);
        assert_eq!(m.clone() / x.clone(), &m / &ex);
    }

    #[test]
    fn quaternion_scalar_forms() {
        let (ctx, x, _) = ctx_xy();
        let ex = ctx.symbol("x");
        let q = Quaternion::new(ctx.int(1), ctx.int(2), ctx.int(3), ctx.int(4));
        assert_eq!(&q * &x, &q * &ex);
        assert_eq!(q.clone() * x.clone(), &q * &ex);
        assert_eq!(&x * &q, &ex * &q);
        assert_eq!(x.clone() * q.clone(), &ex * &q);
        assert_eq!(&q / &x, &q / &ex);
        assert_eq!(q.clone() / x.clone(), &q / &ex);
    }

    #[test]
    fn zero_form_of_a_symbol() {
        let (ctx, x, _) = ctx_xy();
        assert_eq!(x.to_zero_form(), ctx.symbol("x"));
        assert_eq!(<&Symbol as ZeroForm>::to_zero_form(&&x), ctx.symbol("x"));
    }

    #[test]
    #[should_panic(expected = "different contexts")]
    fn operators_keep_the_cross_context_guard() {
        let a = Context::new().symbol_typed("x");
        let b = Context::new().symbol_typed("x");
        let _ = &a + &b;
    }

    #[test]
    fn symbol_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Symbol>();
    }
}
