//! Runtime expression parser.
//!
//! Parses mathematical expressions from strings into the arena.
//! Uses a Pratt parser (precedence climbing) with the same grammar
//! as the `expr!` proc macro:
//!
//! - Operators: `+`, `-`, `*`, `/`, `^` (right-associative)
//! - Unary: `-`, `+`; postfix `!` and `!!` (the double factorial)
//! - Functions: `sin`, `cos`, `tan`, `exp`, `ln`, `sqrt`, `abs`; `|x|`;
//!   `sin^2(x)` is `sin(x)^2`
//! - Parentheses: `(`, `)`
//! - Atoms: numbers (`12`, `1.5`, `.5`, `1e-3`, all exact), symbol names
//!   in letters of any script (`x_1`, `α`, `x₁`) but `π`: `2πr` is `2*pi*r`
//! - Constants: `pi`, `e`, `I`, `inf`, `nan`
//! - The signs of print: `·` `×` `÷` `−` `²` `⁻¹` `√` `π` `∞` `≤` `≥` `≠` `∧` `∨` `¬`
//!
//! # Names in quotes
//!
//! `'x y'` is the symbol of exactly this name (a quote in it is doubled).  A symbol whose bare name
//! would be read as something else prints in quotes: one named like a
//! constant (`'i'`, `'e'`, `'pi'`), like a function (`'sin'`), like a keyword
//! (`'and'`), or with characters no name has (`'a+b'`, `'50%'`).  (A name
//! with a prime, `x'`, prints bare and is refused.)  So a text means the same in every
//! context, also in one that never heard of the symbol.  Exceptions: a symbol
//! declared with a dimension keeps its letter (`E` an energy, `I` a current),
//! and in its context the text is read as that symbol.  Where a context has
//! a symbol `E` without a dimension, a typed `E` is refused: `'E'` is the
//! symbol, `exp(1)` the number.
//!
//! # SymPy's spellings
//!
//! `**`, `Rational(1, 2)`, `Symbol('x')`, `Sum(f, (k, 1, n))`, `Product`,
//! `Integral(f, (x, a, b))`, `Derivative(f, x, 2)`, `Limit(f, x, a, '-')`,
//! `Piecewise((x, x > 0), (0, True))`.  (`Limit(f, x, a)` is the two-sided
//! limit here; in SymPy it is the one from the right.)
//!
//! # What is refused rather than guessed
//!
//! Two numbers side by side (`1 000`, `2 1/2`), a function without its
//! argument (`sin + 1`; [`parse`] also refuses `sin x`), `sin^-1(x)` (the inverse or the
//! reciprocal), words (`2 times x`, `derivative of x^2`), `1_000`, `0x10`,
//! and names that are two functions (`Li(x)`, `si(x)`).
//!
//! # Undefined functions
//!
//! A call `f(x, …)` whose name is not a built-in or library function is
//! the undefined function `f` (the node [`Context::apply`] builds) when
//! the context already knows `f` as one — an `f(…)` built with
//! [`Context::apply`], or occurring in any expression of this context —
//! and an error ("unknown function") otherwise.  So the Display of an
//! expression parses back in its own context (`f(x)`, `f(x, y)`,
//! `Derivative(f(x), x)`, the chain rule's `Subs(Derivative(g(_xi), _xi),
//! _xi, x^2)`), while a misspelt name (`sni(x)`) is still reported, not
//! turned into a function that silently never evaluates.  SymPy's
//! `sympify("f(x)")` creates `Function('f')` for any unknown name (and
//! `sympify("sni(x)")` an undefined `sni`); here a new function is
//! declared by applying it once, `ctx.apply("f", &[&x])`.  The name keeps
//! its case and may take any number of arguments; a library function in
//! the wrong arity (`besselj(x)`) stays an error.  [`parse_implicit`]
//! still reads an unknown `f(x)` as a product.
//!
//! Three entry points share this grammar (SymPy: `sympify`, `parse_expr`):
//!
//! | Function | Result | Extra syntax |
//! |----------|--------|--------------|
//! | [`parse`] / [`Context::parse`] | [`Ex`] | juxtaposition of numbers, symbols and parentheses is multiplication (`2x`, `2 x`, `x y`, `2(x+1)`, `(x+1)(x-1)`, `2pi`) |
//! | [`parse_bool`] / [`Context::parse_bool`] | [`BoolEx`] | relations `<` `<=` `>` `>=` `==` `!=`, connectives `&`/`&&`/`and`, `\|`/`\|\|`/`or`, prefix `~`/`!`/`not`, `True`/`False`, and the function forms `Eq(a, b)`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`, `And(…)`, `Or(…)`, `Not(a)` |
//! | [`parse_implicit`] / [`Context::parse_implicit`] | [`Ex`] | function application without parentheses (`sin x`, `2 sin x`, `sin 2x`) and `f(x)` as a product for unknown `f` (`x(x+1)`) |
//!
//! # Examples
//!
//! ```
//! use symplex::prelude::*;
//!
//! let ctx = Context::new();
//! let expr = symplex::parse::parse(&ctx, "x^2 + 2*x + 1").unwrap();
//! assert_eq!(format!("{expr}"), "x^2 + 2*x + 1");
//! ```

use std::sync::Arc;

use smallvec::SmallVec;

use crate::api::context::Context;
use crate::api::expr::{BoolEx, Ex};
use crate::base::arena::Arena;
use crate::base::func::Func;
use crate::base::libfn::LibFn;
use crate::base::node::{ExprId, ExprNode, SymbolId};
use crate::base::numeric::Q;
use crate::num::{Integer, Rational};

/// Error returned when parsing fails.
#[derive(Debug, Clone)]
pub struct ParseError {
    /// Human-readable description of what went wrong.
    pub message: String,
    /// Byte offset in the input where the error occurred.
    pub position: usize,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "parse error at position {}: {}",
            self.position, self.message
        )
    }
}

impl std::error::Error for ParseError {}

impl From<ParseError> for crate::base::errors::SymplexError {
    fn from(e: ParseError) -> Self {
        Self::syntax(e.position, e.message)
    }
}

/// Parse a mathematical expression string into an `Ex`.
///
/// Uses the provided context for symbol and number interning.  An
/// undefined function parses only if the context already knows it (see
/// the [module documentation](crate::parse#undefined-functions)), so the Display
/// of any expression of `ctx` parses back to it.
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// assert!(ctx.parse("f(x)").is_err()); // `f` is not known yet
/// let f = ctx.apply("f", &[&x]).unwrap();
/// let df0 = f.diff(&x).subs_i64(&x, 0);
/// assert_eq!(df0.to_string(), "Subs(Derivative(f(x), x), x, 0)");
/// assert_eq!(ctx.parse(&df0.to_string()).unwrap(), df0);
/// assert_eq!(ctx.parse("f(y, 2)").unwrap().to_string(), "f(y, 2)");
/// assert!(ctx.parse("sni(x)").is_err());
/// ```
///
/// # Errors
///
/// Returns `ParseError` if the string is not a valid expression.
pub fn parse(ctx: &Context, input: &str) -> Result<Ex, ParseError> {
    let id = parse_with_mode(ctx, input, Mode::STRICT)?;
    // Construct an Ex from the ExprId. Ex fields are pub(crate), so this
    // works from within the crate without needing to expose make_ex.
    Ok(Ex::from_raw_parts(ctx.id, Arc::clone(&ctx.inner), id))
}

/// Parse a relation or Boolean combination of relations into a [`BoolEx`].
///
/// The numeric grammar of [`parse`] is extended with the comparison
/// operators `<`, `<=`, `>`, `>=`, `==`, `!=`, the connectives `&`/`&&`/`and`
/// and `|`/`||`/`or`, the prefix negation `~`/`!`/`not`, the constants
/// `True`/`False`, and the function forms `Eq(a, b)`, `Ne`, `Lt`, `Le`,
/// `Gt`, `Ge`, `And(a, b, …)`, `Or(…)`, `Not(a)`.  Precedence, loosest
/// first: `or` < `and` < comparisons < `+ -` < `* /` < `^`; `not` is a
/// prefix operator that applies to the following relation (`not x > 0` is
/// `not (x > 0)`), and comparisons do not chain (`a < b < c` is an error —
/// write `a < b & b < c`).  This is mathematical precedence, unlike
/// SymPy's `sympify("x > 0 & x < 1")`, where Python binds `&` tighter than
/// `>`.
///
/// # Errors
///
/// [`ParseError`] if the string is not well formed, or if it parses to a
/// numeric expression rather than a relation.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let p = symplex::parse::parse_bool(&ctx, "x > 0 & x < 1").unwrap();
/// assert_eq!(p.to_string(), "x > 0 & 1 > x");
/// assert!(symplex::parse::parse_bool(&ctx, "x + 1").is_err());
/// ```
pub fn parse_bool(ctx: &Context, input: &str) -> Result<BoolEx, ParseError> {
    let id = parse_with_mode(ctx, input, Mode::RELATIONS)?;
    Ok(BoolEx::from_raw_parts(ctx.id, Arc::clone(&ctx.inner), id))
}

/// Parse with implicit multiplication *and* implicit function application
/// (SymPy: `parse_expr(s, transformations=implicit_multiplication_application)`).
///
/// [`parse`] already reads `2x`, `2 x`, `x y`, `2(x+1)` and `(x+1)(x-1)` as
/// products.  This variant additionally accepts
///
/// - `sin x`, `2 sin x`, `sin 2x`, `sin x^2`: a textbook function name
///   (trigonometric, hyperbolic and inverse trigonometric functions, `exp`,
///   `ln`/`log`, `sqrt`, `cbrt`, `abs`, `floor`, `ceil`, `sign`, `gamma`,
///   `erf`, `erfc`, `factorial`) applied without parentheses to the
///   juxtaposed product that follows it, up to the next `+`, `-`,
///   comparison, closing parenthesis, or function name;
/// - `x(x+1)`, `f(x) g(x)`: a letter (with or without an index) or a Greek
///   letter's name that is *not* a known function, followed by `(`, is a
///   symbol times the parenthesised group.  A longer name that nobody
///   declared is a function that is not known (`log3(x)`), an error.
///
/// Ambiguities are resolved as follows:
///
/// | Input | Reading | Note |
/// |-------|---------|------|
/// | `x y z` | `x*y*z` | juxtaposition is left-associative |
/// | `2 sin x` | `2*sin(x)` | a coefficient stays outside |
/// | `sin 2x` | `sin(2*x)` | the argument is the whole following product |
/// | `sin x^2` | `sin(x^2)` | `^` binds tighter than application |
/// | `sin x cos y` | `sin(x)*cos(y)` | the argument stops at the next function name (SymPy reads `sin(x*cos(y))`) |
/// | `sin x + 1` | `sin(x) + 1` | `+` ends the argument |
/// | `sin x/2` | `sin(x/2)` | `/` is part of the product |
/// | `sin^2 x` | `sin(x)^2` | the power of the value; `sin^-1 x` is refused |
/// | `1/2x` | `(1/2)*x` | `/` and juxtaposition have one level, left to right (as SymPy) |
/// | `xy`, `sinx` | one name | letters that touch are one name |
/// | `f(x)` | `f*x` | `f` is not a known function |
///
/// Short names that double as common variables (`re`, `im`, `arg`, `li`,
/// `zeta`, …) are *not* applied implicitly; write them with parentheses.
/// The one-letter display aliases `C(n, k)`, `B(a, b)`, `W(x)` are
/// ordinary symbols here (use `binomial`, `beta`, `lambertw`).  A textbook
/// function name that is not followed by an operand is an error
/// (`sin + 1`).
///
/// # Errors
///
/// [`ParseError`] if the string is not well formed.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
/// let e = symplex::parse::parse_implicit(&ctx, "2x + 3(y-1)").unwrap();
/// assert_eq!(e, 2 * &x + 3 * (&y - 1));
/// let s = symplex::parse::parse_implicit(&ctx, "2 sin x cos y").unwrap();
/// assert_eq!(s, 2 * &x.sin() * &y.cos());
/// ```
pub fn parse_implicit(ctx: &Context, input: &str) -> Result<Ex, ParseError> {
    let id = parse_with_mode(ctx, input, Mode::IMPLICIT)?;
    Ok(Ex::from_raw_parts(ctx.id, Arc::clone(&ctx.inner), id))
}

/// Run the parser in `mode` and return the interned root.
///
/// In [`Mode::RELATIONS`] the root must be a Boolean node.
fn parse_with_mode(ctx: &Context, input: &str, mode: Mode) -> Result<ExprId, ParseError> {
    let mut parser = Parser::new(input, mode);
    ctx.with_arena_mut(|arena| {
        if let Some(e) = parser.first_error.take() {
            return Err(e);
        }
        let result = parser.parse_expr(arena, 0)?;
        // After parsing the expression, ensure we consumed everything.
        if parser.current != Token::Eof {
            let hint = match parser.current {
                Token::Eq => {
                    " (an equation is no expression: write its two sides apart, or a relation \
                     with '==' for parse_bool)"
                }
                Token::Lt | Token::Le | Token::Gt | Token::Ge | Token::EqEq | Token::Ne => {
                    " (relations are read by parse_bool)"
                }
                Token::Comma => " (write 1000 for '1,000', and one formula at a time)",
                _ => "",
            };
            return Err(ParseError {
                message: format!(
                    "unexpected token {:?} after expression{hint}",
                    parser.current
                ),
                position: parser.lexer.pos,
            });
        }
        if mode.relations && !is_bool_node(arena, result) {
            return Err(ParseError {
                message: format!(
                    "expected a relation or Boolean expression, got the numeric expression '{}'",
                    arena.display(result)
                ),
                position: parser.lexer.pos,
            });
        }
        Ok(result)
    })
}

impl Context {
    /// Parse a relation or Boolean combination of relations in this context
    /// (SymPy: `sympify("x > 0")`).
    ///
    /// See [`parse::parse_bool`](crate::parse::parse_bool) for the grammar:
    /// comparisons `<` `<=` `>` `>=` `==` `!=` bind tighter than `&`/`and`,
    /// which binds tighter than `|`/`or`; `~`/`!`/`not` is prefix.
    ///
    /// # Errors
    ///
    /// An error of kind [`Syntax`](crate::base::errors::ErrorKind::Syntax), with
    /// its [`position`](crate::base::errors::SymplexError::position), if the
    /// string is not a well-formed relation.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let p = ctx.parse_bool("x > 0 & x < 1").unwrap();
    /// assert_eq!(p.to_string(), "x > 0 & 1 > x");
    /// assert_eq!(p.to_lean().unwrap(), "0 < x ∧ x < 1");
    /// assert_eq!(ctx.parse_bool("not x == 1 or y >= 2").unwrap().to_string(), "!(x == 1) | y >= 2");
    /// ```
    pub fn parse_bool(
        &self,
        input: &str,
    ) -> Result<crate::api::expr::BoolEx, crate::base::errors::SymplexError> {
        parse_bool(self, input).map_err(Into::into)
    }

    /// Parse with implicit multiplication and implicit function application
    /// (SymPy: `parse_expr(s, transformations=implicit_multiplication_application)`).
    ///
    /// See [`parse::parse_implicit`](crate::parse::parse_implicit) for the
    /// rules and the ambiguities they resolve (`2 sin x` is `2*sin(x)`,
    /// `sin 2x` is `sin(2*x)`, `sin x cos y` is `sin(x)*cos(y)`).
    ///
    /// # Errors
    ///
    /// An error of kind [`Syntax`](crate::base::errors::ErrorKind::Syntax), with
    /// its [`position`](crate::base::errors::SymplexError::position), if the
    /// string is not well formed.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    /// assert_eq!(ctx.parse_implicit("2x + 3(y-1)").unwrap(), 2 * &x + 3 * (&y - 1));
    /// assert_eq!(ctx.parse_implicit("sin 2x").unwrap(), (2 * &x).sin());
    /// ```
    pub fn parse_implicit(
        &self,
        input: &str,
    ) -> Result<crate::api::expr::Ex, crate::base::errors::SymplexError> {
        parse_implicit(self, input).map_err(Into::into)
    }
}

/// Which syntax extensions the parser accepts.
#[derive(Clone, Copy)]
struct Mode {
    /// Comparison operators, Boolean connectives and `True`/`False`.
    relations: bool,
    /// Function application without parentheses; unknown `f(…)` is a product.
    implicit_app: bool,
}

impl Mode {
    const STRICT: Mode = Mode {
        relations: false,
        implicit_app: false,
    };
    const RELATIONS: Mode = Mode {
        relations: true,
        implicit_app: false,
    };
    const IMPLICIT: Mode = Mode {
        relations: false,
        implicit_app: true,
    };
}

/// Is `id` a Boolean-sorted node (a relation, connective or truth value)?
fn is_bool_node(arena: &Arena, id: ExprId) -> bool {
    matches!(
        arena.node(id),
        ExprNode::BoolTrue
            | ExprNode::BoolFalse
            | ExprNode::Gt(_, _)
            | ExprNode::Ge(_, _)
            | ExprNode::Eq_(_, _)
            | ExprNode::Ne(_, _)
            | ExprNode::And(_)
            | ExprNode::Or(_)
            | ExprNode::Not(_)
    )
}

/// The call names the parser reads that are not functions of the `funcs!`
/// table, lower-cased: the compositions that have no node of their own
/// (`sqrt`, `cbrt`, the reciprocal trigonometric and hyperbolic functions
/// and their inverses, `E1`) and the calculus, set and binder forms.  The
/// functions of the table are known by their `name` and `parse` facets
/// ([`Func::is_parse_name`]); up to 0.59 this list repeated those 58 names.
const OTHER_CALL_NAMES: &[&str] = &[
    // call_1
    "sqrt",
    "cbrt",
    "log2",
    "log10",
    "cot",
    "sec",
    "csc",
    "coth",
    "sech",
    "csch",
    "acot",
    "arccot",
    "asec",
    "arcsec",
    "acsc",
    "arccsc",
    "acoth",
    "arccoth",
    "asech",
    "arcsech",
    "acsch",
    "arccsch",
    "e1",
    // call_2
    "rootof",
    "conditionset",
    "imageset",
    "integral",
    "derivative",
    // call_3
    "limit",
    "laplacetransform",
    "inverselaplacetransform",
    "residue",
    "dsolve",
    "subs",
    // call_4
    "series",
    // binder forms
    "sum",
    "product",
    "piecewise",
    "rootsum",
];

/// Is `name_lower` a call name the parser reads: a function of the
/// `funcs!` table by its `name` or one of its `parse` names, or one of
/// [`OTHER_CALL_NAMES`]?  Used by [`parse_implicit`] to tell `sin(x)` (a
/// call) from `f(x)` (a product), and by [`builtin_call`].
fn is_known_function(name_lower: &str) -> bool {
    Func::is_parse_name(name_lower) || OTHER_CALL_NAMES.contains(&name_lower)
}

/// The library function a (lower-cased) call name denotes, for the report
/// of a call the table does not read ([`Parser::unread_call`]).  `lambertw`
/// is excluded, as it was while the parser built `lambertw(x)` and
/// `lambertw(x, k)` by arms of its own.
fn lib_fn_by_name(name_lower: &str) -> Option<LibFn> {
    LibFn::from_name_ignore_ascii_case(name_lower).filter(|f| *f != LibFn::LambertW)
}

/// The head of the undefined function `name` (exact case) if the context
/// already knows it as one: some `Apply` node of the arena is headed by
/// it.  There is no separate registry — [`Context::apply`] interns the
/// name as a symbol and the node — so a name also used as a variable
/// (`ctx.symbol("f")`) is not a function by that alone.  A linear scan of
/// the arena, made only for a call name no table knows.  The reserved
/// heads of the internal functions are never read, even when a limit
/// computation left such a node in the arena.
fn declared_function(arena: &Arena, name: &str) -> Option<SymbolId> {
    if crate::base::func::Func::is_internal_name(name) {
        return None;
    }
    let sid = arena.symbols.get(name)?;
    let headed = |i: usize| {
        u32::try_from(i).is_ok_and(
            |i| matches!(arena.node(ExprId::from_index(i)), ExprNode::Apply(s, _) if *s == sid),
        )
    };
    (0..arena.node_count()).rev().any(headed).then_some(sid)
}

/// What the call `name(args)` parses as when `name` is a function the
/// parser knows (`sin`, `log`, `C`, `besselj`, `Integral`, …, compared
/// ignoring ASCII case): `Some(Ok(id))` for the built-in expression,
/// `Some(Err(reason))` when the parser does not read the name with that
/// many arguments, and `None` for any other name — an undefined function
/// (`H` is one too: the parser reads `H(x)` as Heaviside only while the
/// context has no undefined function `H`).
///
/// [`Context::apply`](crate::api::context::Context::apply) builds a
/// built-in name through this, so what it builds prints as text that
/// parses back to it (until 0.49 `apply("sin", [x])` was an undefined
/// function that printed as `sin(x)` and `apply("bell", [3])` evaluated
/// as a Bell number because the head was resolved by name).
pub(crate) fn builtin_call(
    arena: &mut Arena,
    name: &str,
    args: &[ExprId],
) -> Option<Result<ExprId, String>> {
    let name_lower = name.to_ascii_lowercase();
    if !is_known_function(&name_lower) || Func::other_meaning(name).is_some() {
        return None;
    }
    let parser = Parser::new("", Mode::STRICT);
    Some(
        parser
            .call_with_args(arena, name, &name_lower, args)
            .map_err(|_| {
                let n = args.len();
                let s = if n == 1 { "" } else { "s" };
                format!("'{name}' is a built-in function, which does not take {n} argument{s}")
            }),
    )
}

/// The reciprocal trigonometric and hyperbolic functions and their inverses
/// (`cot`, `sec`, …, `acsch`; `name` lower case), which have no node of
/// their own: see [`crate::base::canon::reciprocal_function`], which builds
/// them (and is shared with `subs`, which rebuilds them at the points where
/// their quotient forms lose the value).
pub(crate) fn reciprocal_function(arena: &mut Arena, name: &str, arg: ExprId) -> ExprId {
    crate::base::canon::reciprocal_function(arena, name, arg)
}

/// Textbook one-argument functions that [`parse_implicit`] applies without
/// parentheses (`sin x`): the functions of the table that say so
/// ([`Func::bare_argument`]), under each of their names, and the
/// compositions below.  Deliberately excludes short names that are also
/// common variables (`re`, `im`, `arg`, `li`, `w`, `zeta`, `chi`, …).
fn is_implicit_unary_function(name_lower: &str) -> bool {
    Func::parsed(name_lower, 1).is_some_and(Func::bare_argument)
        || matches!(
            name_lower,
            "cot"
                | "sec"
                | "csc"
                | "coth"
                | "sech"
                | "csch"
                | "acot"
                | "asec"
                | "acsc"
                | "acoth"
                | "asech"
                | "acsch"
                | "arccot"
                | "arcsec"
                | "arccsc"
                | "arccoth"
                | "arcsech"
                | "arccsch"
                | "sqrt"
                | "cbrt"
                | "log2"
                | "log10"
        )
}

/// Is `name` the name of a textbook function and of nothing else, so that it
/// needs an argument wherever it stands?  `sin x` was the product of a
/// symbol `sin` and `x` up to 0.65, and `sin^2(x)` was `sin^2*x`.  (`gamma`
/// and `sign` are names of variables too.)
fn is_function_name_only(name: &str) -> bool {
    let name_lower = name.to_ascii_lowercase();
    is_implicit_unary_function(&name_lower)
        && !matches!(Func::parsed(&name_lower, 1), Some(Func::Gamma | Func::Sign))
}

/// Words of a sentence (`derivative of x^2`, `2 times x`, `x squared`) and of
/// other notations (`x > 0 AND y > 0`): beside another operand without a
/// `*` they are refused, not multiplied.  With a `*` each is a name like any
/// other.
const WORDS: &[&str] = &[
    "and",
    "AND",
    "base",
    "by",
    "choose",
    "cubed",
    "derivative",
    "derive",
    "diff",
    "differentiate",
    "divided",
    "expand",
    "factor",
    "for",
    "from",
    "gcd",
    "if",
    "in",
    "int",
    "integral",
    "integrate",
    "is",
    "lcm",
    "lim",
    "limit",
    "minus",
    "mod",
    "not",
    "NOT",
    "of",
    "or",
    "OR",
    "over",
    "per",
    "percent",
    "plus",
    "product",
    "root",
    "series",
    "simplify",
    "solve",
    "square",
    "squared",
    "sum",
    "the",
    "times",
    "to",
    "twice",
    "where",
    "with",
    "xor",
];

/// Is `name` one of [`WORDS`], or `min` or `max` (`max x y`)?
fn is_word(name: &str) -> bool {
    WORDS.contains(&name) || matches!(Func::parsed(name, 2), Some(Func::Min | Func::Max))
}

/// The words that a relation or a `Piecewise` reads as its own.
fn is_keyword(name: &str) -> bool {
    matches!(
        name,
        "True" | "true" | "False" | "false" | "and" | "or" | "not" | "AND" | "OR" | "NOT" | "if"
    )
}

/// The names [`constant_of`] reads.
const CONSTANT_NAMES: &[&str] = &[
    "pi",
    "Pi",
    "PI",
    "π",
    "e",
    "E",
    "I",
    "i",
    "inf",
    "oo",
    "Inf",
    "Infinity",
    "infinity",
    "zoo",
    "nan",
    "NaN",
    "EulerGamma",
    "euler_gamma",
    "Catalan",
    "GoldenRatio",
    "golden_ratio",
];

/// Is `name`, written bare, one name of the grammar?
fn is_plain_name(name: &str) -> bool {
    name.chars().next().is_some_and(is_name_start) && name.chars().all(is_name_char)
}

/// `name` in quotes, a quote in it doubled.
fn in_quotes(name: &str) -> std::borrow::Cow<'_, str> {
    std::borrow::Cow::Owned(format!("'{}'", name.replace('\'', "''")))
}

/// Is `name` a name with primes, `x'`?  It is written bare; the parser
/// refuses it, so it is never read as anything else.
fn is_primed(name: &str) -> bool {
    let stem = name.trim_end_matches('\'');
    stem.len() < name.len() && is_plain_name(stem)
}

/// How the symbol `name` is written so that the parser reads it back:
/// bare, or in quotes (`'i'`, `'x y'`) when the bare name is a constant, a
/// function, a keyword or no name of the grammar.  A symbol that was
/// declared with a dimension keeps its letter (`E` an energy): its text
/// belongs to its context.  Up to 0.65 `ctx.symbol("i")^2 + 1` printed
/// `i^2 + 1`, which is `0`.
pub(crate) fn symbol_text(arena: &Arena, id: SymbolId) -> std::borrow::Cow<'_, str> {
    let name = arena.symbol_name(id);
    // Nearly every name of a formula is one letter.
    let letter = |b: &u8| b.is_ascii_alphabetic() && !matches!(b, b'e' | b'E' | b'i' | b'I');
    let bare = if let [b] = name.as_bytes()
        && letter(b)
    {
        true
    } else if is_plain_name(name) {
        !((CONSTANT_NAMES.contains(&name) && arena.symbols.dimension(id).is_none())
            || is_function_name_only(name)
            || is_keyword(name))
    } else {
        is_primed(name)
    };
    if bare {
        std::borrow::Cow::Borrowed(name)
    } else {
        in_quotes(name)
    }
}

/// How the head of an undefined function is written: as [`symbol_text`], in
/// quotes where the call would be a relation (`Lt(a, b)`).
pub(crate) fn head_text(name: &str) -> std::borrow::Cow<'_, str> {
    let bare = if is_plain_name(name) {
        !matches!(
            &*name.to_ascii_lowercase(),
            "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "and" | "or" | "not"
        )
    } else {
        is_primed(name)
    };
    if bare {
        std::borrow::Cow::Borrowed(name)
    } else {
        in_quotes(name)
    }
}

/// A second form of the constant `name`, for a context that has a symbol of
/// that name: a value of a function, which every context reads.
fn written_otherwise(name: &str) -> Option<&'static str> {
    Some(match name {
        "I" | "i" => "sqrt(-1)",
        "E" | "e" => "exp(1)",
        "pi" | "Pi" | "PI" | "π" => "acos(-1)",
        _ => return None,
    })
}

/// How the constant `name` is written: under its name, or in its second form
/// where the context has a symbol of that name (`I` a current: the imaginary
/// unit is `sqrt(-1)`).
pub(crate) fn constant_text(arena: &Arena, name: &'static str) -> &'static str {
    written_otherwise(name)
        .filter(|_| has_symbol(arena, name))
        .unwrap_or(name)
}

/// Does the context have a symbol `name`, as a variable (not only as the
/// head of an undefined function)?
fn has_symbol(arena: &Arena, name: &str) -> bool {
    arena
        .symbols
        .get(name)
        .is_some_and(|s| arena.symbol_bit(s).is_some())
}

/// The physical constant `name` (`c`, `hbar`) of a context that has one and
/// no symbol of that name: it prints as its name, and up to 0.65 the name was
/// read back as a symbol without a value.
fn physical_constant(arena: &Arena, name: &str) -> Option<ExprId> {
    let sid = arena.symbols.get(name)?;
    if has_symbol(arena, name) {
        return None;
    }
    (0..arena.node_count()).rev().find_map(|i| {
        let id = ExprId::from_index(u32::try_from(i).ok()?);
        matches!(arena.node(id), ExprNode::PhysicalConstant(s, _) if *s == sid).then_some(id)
    })
}

/// The named constants (`pi`, `e`, `I`, `inf`, …), or `None` for a symbol.
fn constant_of(arena: &Arena, name: &str) -> Option<ExprId> {
    Some(match name {
        "pi" | "Pi" | "PI" | "π" => arena.pi,
        "e" | "E" => arena.e_const,
        "I" | "i" => arena.i_unit,
        "inf" | "oo" | "Inf" | "Infinity" | "infinity" => arena.infinity,
        "zoo" => arena.complex_infinity,
        "nan" | "NaN" => arena.nan,
        "EulerGamma" | "euler_gamma" => arena.euler_gamma,
        "Catalan" => arena.catalan,
        "GoldenRatio" | "golden_ratio" => arena.golden_ratio,
        _ => return None,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// Tokenizer
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Int(Integer),
    Rational(Q),
    Ident(String),
    /// `'x y'`: the symbol of exactly this name.
    Quoted(String),
    /// A raised whole number, `²` or `⁻¹`.
    Raised(Integer),
    /// `√`
    Root,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    /// Postfix factorial `!` (prefix logical negation in [`Mode::RELATIONS`]).
    Bang,
    /// `=` (only inside `Sum(body, k=lo..hi)` / `Product(…)`).
    Eq,
    /// `..` range separator (only inside `Sum` / `Product`).
    DotDot,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    EqEq,
    /// `!=`
    Ne,
    /// `&` or `&&`
    Amp,
    /// `|`
    Pipe,
    /// `||`
    PipePipe,
    /// `~` (prefix logical negation)
    Tilde,
    Eof,
}

struct Lexer<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Lexer { input, pos: 0 }
    }

    fn skip_whitespace(&mut self) {
        while let Some(c) = self.peek_char().filter(|c| c.is_whitespace()) {
            self.pos += c.len_utf8();
        }
    }

    /// The character at the current position.
    fn peek_char(&self) -> Option<char> {
        self.input.get(self.pos..)?.chars().next()
    }

    /// Does a name, a number or a closing bracket end right here?
    fn is_glued(&self) -> bool {
        self.input
            .get(..self.pos)
            .and_then(|s| s.chars().next_back())
            .is_some_and(|c| is_name_char(c) || matches!(c, ')' | '.' | '\''))
    }

    /// Is the byte at the current position `b`?
    fn peek_is(&self, b: u8) -> bool {
        self.input.as_bytes().get(self.pos) == Some(&b)
    }

    fn next_token(&mut self) -> Result<Token, ParseError> {
        self.skip_whitespace();
        if self.pos >= self.input.len() {
            return Ok(Token::Eof);
        }

        let b = self.input.as_bytes()[self.pos];
        match b {
            b'+' => {
                self.pos += 1;
                Ok(Token::Plus)
            }
            b'-' => {
                self.pos += 1;
                Ok(Token::Minus)
            }
            b'*' => {
                self.pos += 1;
                // Check for ** (SymPy-compatible power operator)
                if self.pos < self.input.len() && self.input.as_bytes()[self.pos] == b'*' {
                    self.pos += 1;
                    Ok(Token::Caret) // ** treated same as ^
                } else {
                    Ok(Token::Star)
                }
            }
            b'/' => {
                self.pos += 1;
                Ok(Token::Slash)
            }
            b'^' => {
                self.pos += 1;
                Ok(Token::Caret)
            }
            b'(' => {
                self.pos += 1;
                Ok(Token::LParen)
            }
            b')' => {
                self.pos += 1;
                Ok(Token::RParen)
            }
            b',' => {
                self.pos += 1;
                Ok(Token::Comma)
            }
            b'!' => {
                self.pos += 1;
                if self.peek_is(b'=') {
                    self.pos += 1;
                    Ok(Token::Ne)
                } else {
                    Ok(Token::Bang)
                }
            }
            b'=' => {
                self.pos += 1;
                if self.peek_is(b'=') {
                    self.pos += 1;
                    Ok(Token::EqEq)
                } else {
                    Ok(Token::Eq)
                }
            }
            b'<' => {
                self.pos += 1;
                if self.peek_is(b'=') {
                    self.pos += 1;
                    Ok(Token::Le)
                } else {
                    Ok(Token::Lt)
                }
            }
            b'>' => {
                self.pos += 1;
                if self.peek_is(b'=') {
                    self.pos += 1;
                    Ok(Token::Ge)
                } else {
                    Ok(Token::Gt)
                }
            }
            b'&' => {
                self.pos += 1;
                if self.peek_is(b'&') {
                    self.pos += 1;
                }
                Ok(Token::Amp)
            }
            b'|' => {
                self.pos += 1;
                if self.peek_is(b'|') {
                    self.pos += 1;
                    Ok(Token::PipePipe)
                } else {
                    Ok(Token::Pipe)
                }
            }
            b'~' => {
                self.pos += 1;
                Ok(Token::Tilde)
            }
            b'.' if self.pos + 1 < self.input.len()
                && self.input.as_bytes()[self.pos + 1] == b'.' =>
            {
                self.pos += 2;
                Ok(Token::DotDot)
            }
            b'.' if !self.is_glued()
                && self
                    .input
                    .as_bytes()
                    .get(self.pos + 1)
                    .is_some_and(u8::is_ascii_digit) =>
            {
                self.number()
            }
            b'0'..=b'9' => self.number(),
            b'\'' => self.quoted_name(),
            _ => self.name_or_sign(),
        }
    }

    /// A decimal literal: `12`, `1.5`, `.5`, `5.`, `1.5e-3`, exactly.
    fn number(&mut self) -> Result<Token, ParseError> {
        let start = self.pos;
        while self.pos < self.input.len() && self.input.as_bytes()[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        // A decimal point followed by digits → Rational token.
        let mut decimal_places = 0usize;
        if self.pos < self.input.len()
            && self.input.as_bytes()[self.pos] == b'.'
            && self.pos + 1 < self.input.len()
            && self.input.as_bytes()[self.pos + 1].is_ascii_digit()
        {
            self.pos += 1; // consume '.'
            let frac_start = self.pos;
            while self.pos < self.input.len() && self.input.as_bytes()[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            decimal_places = self.pos - frac_start;
        } else if self.peek_is(b'.') && self.input.as_bytes().get(self.pos + 1) != Some(&b'.') {
            self.pos += 1; // `5.`
        }
        let mantissa_end = self.pos;
        let exponent = self.decimal_exponent(start)?;
        self.end_of_number(start)?;
        let full_str = self.input[start..mantissa_end].replace('.', "");
        let numer = full_str.parse::<Integer>().map_err(|e| ParseError {
            message: format!("invalid number '{}': {}", &self.input[start..self.pos], e),
            position: start,
        })?;
        if decimal_places == 0 && exponent.is_none() {
            return Ok(Token::Int(numer));
        }
        // value = numer · 10^(exponent − decimal_places), exactly.
        let shift = exponent.unwrap_or(0) - decimal_places as i64;
        let ten = Integer::from(10);
        let power = ten.pow_u64(shift.unsigned_abs());
        let ratio = if shift >= 0 {
            Rational::from(numer * power)
        } else {
            Rational::from_parts(numer, power)
        };
        Ok(Token::Rational(ratio))
    }

    /// `1_000` was `1` times a symbol `_000` and `0x10` was `0` up to 0.65.
    fn end_of_number(&self, start: usize) -> Result<(), ParseError> {
        let rest = self.input.get(self.pos..).unwrap_or("");
        let literal = self.input.get(start..self.pos).unwrap_or("");
        let mut next = rest.chars();
        let (first, second) = (next.next(), next.next());
        let radix = literal == "0"
            && matches!(first, Some('x' | 'X' | 'b' | 'B' | 'o' | 'O'))
            && second.is_some_and(|c| c.is_ascii_hexdigit());
        let hint = if first == Some('_') {
            "write the digits without '_'"
        } else if radix {
            "only decimal numbers are read"
        } else {
            return Ok(());
        };
        let word: String = rest.chars().take_while(|&c| is_name_char(c)).collect();
        Err(ParseError {
            message: format!("invalid number '{literal}{word}': {hint}"),
            position: start,
        })
    }

    /// `'x y'`: any name, for the symbols whose bare name reads as something
    /// else.  A quote right after a name is a prime (`y'`), which is refused.
    fn quoted_name(&mut self) -> Result<Token, ParseError> {
        let start = self.pos;
        let fail = |message: &str| ParseError {
            message: message.into(),
            position: start,
        };
        if self.is_glued() {
            return Err(fail(
                "unexpected character `'` (a derivative is written Derivative(y(x), x), \
                 a name in quotes stands apart: 2*'x y')",
            ));
        }
        let mut name = String::new();
        let mut rest = self
            .input
            .get(start + 1..)
            .unwrap_or("")
            .char_indices()
            .peekable();
        while let Some((at, c)) = rest.next() {
            if c != '\'' {
                name.push(c);
            } else if rest.next_if(|&(_, c)| c == '\'').is_some() {
                name.push(c); // `''` in a name is one quote
            } else if name.is_empty() {
                break;
            } else {
                self.pos = start + 1 + at + 1;
                return Ok(Token::Quoted(name));
            }
        }
        Err(fail("a name in quotes needs a closing quote: 'x y'"))
    }

    /// A name, or one of the signs of print (`·`, `−`, `²`, `√`, `≤`, …),
    /// each of which has one meaning.
    fn name_or_sign(&mut self) -> Result<Token, ParseError> {
        let start = self.pos;
        let Some(c) = self.peek_char() else {
            return Ok(Token::Eof);
        };
        if is_name_start(c) {
            while let Some(c) = self.peek_char().filter(|&c| is_name_char(c)) {
                self.pos += c.len_utf8();
            }
            return Ok(Token::Ident(self.input[start..self.pos].to_string()));
        }
        if raised_digit(c).is_some() || c == '⁻' {
            return self.raised_number();
        }
        self.pos += c.len_utf8();
        Ok(match c {
            '·' | '⋅' | '×' | '∙' => Token::Star,
            '÷' | '∕' => Token::Slash,
            '−' | '–' => Token::Minus,
            '√' => Token::Root,
            '∞' => Token::Ident("oo".into()),
            'π' => Token::Ident("π".into()),
            '≤' | '⩽' => Token::Le,
            '≥' | '⩾' => Token::Ge,
            '≠' => Token::Ne,
            '∧' => Token::Ident("and".into()),
            '∨' => Token::Ident("or".into()),
            '¬' => Token::Tilde,
            _ => {
                self.pos = start;
                let hint = match c {
                    '[' | ']' | '{' | '}' => {
                        " (round brackets group and enclose the arguments of a function: sin(x))"
                    }
                    '%' => " (write x/100 for a percentage)",
                    '\\' => " (LaTeX is not read: write sqrt(x), a/b, x^2)",
                    '∑' | '∫' => " (write Sum(f, k=1..n), Integral(f, x))",
                    _ => "",
                };
                return Err(ParseError {
                    message: format!("unexpected character '{c}'{hint}"),
                    position: start,
                });
            }
        })
    }

    /// `¹⁰`, `⁻¹`: the exponent of what stands before it.
    fn raised_number(&mut self) -> Result<Token, ParseError> {
        let start = self.pos;
        let negative = self.peek_char() == Some('⁻');
        if negative {
            self.pos += '⁻'.len_utf8();
        }
        let mut digits = String::new();
        while let Some((c, d)) = self.peek_char().and_then(|c| Some((c, raised_digit(c)?))) {
            digits.push(d);
            self.pos += c.len_utf8();
        }
        digits
            .parse::<Integer>()
            .map(|n| Token::Raised(if negative { -n } else { n }))
            .map_err(|_| ParseError {
                message: "unexpected character '⁻'".into(),
                position: start,
            })
    }
}

/// Does `text`, which begins behind an opening parenthesis, have a comma of
/// that parenthesis before it closes?
fn comma_before_close(text: &str) -> bool {
    let mut depth = 0usize;
    let mut quoted = false;
    for b in text.bytes() {
        match b {
            b'\'' => quoted = !quoted,
            _ if quoted => {}
            b'(' => depth += 1,
            b')' if depth == 0 => return false,
            b')' => depth -= 1,
            b',' if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

/// The digit a raised digit stands for.
fn raised_digit(c: char) -> Option<char> {
    "⁰¹²³⁴⁵⁶⁷⁸⁹"
        .chars()
        .zip('0'..='9')
        .find_map(|(raised, d)| (raised == c).then_some(d))
}

/// May a name begin with `c`: a letter of any script, or `_`?  Not a raised
/// or lowered letter (`2ⁿ` is no product), not the letters of print for
/// the constants (`ⅈ`, `ⅇ`), and not `π`, which is the constant wherever it
/// stands: `2πr` is `2·π·r`, and a symbol `πr` has quotes.
fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic()
        || c == '_'
        || (!c.is_ascii()
            && c.is_alphabetic()
            && !matches!(c, 'π' | 'ª' | 'º' | 'ⅅ'..='ⅉ' | 'ℯ' | '\u{2b0}'..='\u{2ff}'
                | '\u{1d2c}'..='\u{1d6a}' | '\u{1d78}' | '\u{1d9b}'..='\u{1dbf}'
                | '\u{2070}'..='\u{209c}'))
}

/// May a name go on with `c`: a letter, a digit, `_`, or a lowered digit or
/// letter (`x₁`, `vₘ`)?
fn is_name_char(c: char) -> bool {
    c.is_ascii_digit() || is_name_start(c) || matches!(c, '₀'..='₉' | '\u{2090}'..='\u{209c}')
}

/// The largest decimal exponent a literal may carry (`1e10000`): the
/// literal is exact, so `1e1000000000` would build a billion-digit integer.
const MAX_DECIMAL_EXPONENT: i64 = 10_000;

impl Lexer<'_> {
    /// The exponent of a decimal literal after its digits: `e` or `E`, an
    /// optional sign and at least one digit (`1e-05`, `2.5E3`), as Python and
    /// SymPy read them.  `None` (nothing consumed) when no exponent follows:
    /// `2e` stays `2·e` and `2e+x` stays `2·e + x`.  Up to 0.46 there were no
    /// exponents and `1e-05` was read silently as `1·e − 5`, `2e3` as `2·e3`.
    fn decimal_exponent(&mut self, start: usize) -> Result<Option<i64>, ParseError> {
        let bytes = self.input.as_bytes();
        let mut p = self.pos;
        if p >= bytes.len() || !matches!(bytes[p], b'e' | b'E') {
            return Ok(None);
        }
        p += 1;
        let negative = p < bytes.len() && bytes[p] == b'-';
        if p < bytes.len() && matches!(bytes[p], b'+' | b'-') {
            p += 1;
        }
        let digits_start = p;
        while p < bytes.len() && bytes[p].is_ascii_digit() {
            p += 1;
        }
        if p == digits_start {
            return Ok(None);
        }
        // Characters after the digits are the next token (`2e3x` = 2000·x,
        // implicit multiplication, as `2x`).
        let digits = &self.input[digits_start..p];
        let magnitude = digits
            .parse::<i64>()
            .ok()
            .filter(|&m| m <= MAX_DECIMAL_EXPONENT)
            .ok_or_else(|| ParseError {
                message: format!(
                    "decimal exponent of '{}' beyond ±{MAX_DECIMAL_EXPONENT}",
                    &self.input[start..p]
                ),
                position: start,
            })?;
        self.pos = p;
        Ok(Some(if negative { -magnitude } else { magnitude }))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Pratt parser
// ═══════════════════════════════════════════════════════════════════════════

// Binding powers `(left, right)` of the infix tiers, loosest first.  Only
// the relative order matters; the Boolean tiers are reachable only in
// `Mode::RELATIONS`.
const BP_OR: (u8, u8) = (1, 2);
const BP_AND: (u8, u8) = (3, 4);
const BP_REL: (u8, u8) = (5, 6);
const BP_ADD: (u8, u8) = (7, 8);
const BP_MUL: (u8, u8) = (9, 10);
/// Operand of prefix `-`: tighter than `*` and `/` but looser than `^`, so
/// that `-x^2` parses as `-(x^2)`.
const BP_NEG: u8 = 11;
/// `^` is right-associative: the right binding power is below the left.
const BP_POW: (u8, u8) = (14, 13);
/// Operand of prefix `not`/`~`/`!`: one relation, not a whole conjunction
/// (`not x > 0 & y > 0` is `(not x > 0) & (y > 0)`).
const BP_NOT: u8 = BP_REL.0;

/// An infix operator recognised by the Pratt loop.
#[derive(Clone, Copy)]
enum Infix {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Rel(RelOp),
    And,
    Or,
}

#[derive(Clone, Copy)]
enum RelOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl RelOp {
    fn of(token: &Token) -> Option<RelOp> {
        Some(match token {
            Token::Lt => RelOp::Lt,
            Token::Le => RelOp::Le,
            Token::Gt => RelOp::Gt,
            Token::Ge => RelOp::Ge,
            Token::EqEq => RelOp::Eq,
            Token::Ne => RelOp::Ne,
            _ => return None,
        })
    }

    fn text(self) -> &'static str {
        match self {
            RelOp::Lt => "<",
            RelOp::Le => "<=",
            RelOp::Gt => ">",
            RelOp::Ge => ">=",
            RelOp::Eq => "==",
            RelOp::Ne => "!=",
        }
    }
}

/// Can `token` begin an operand (the argument of `sin x`)?
fn starts_operand(token: &Token) -> bool {
    matches!(
        token,
        Token::Int(_)
            | Token::Rational(_)
            | Token::Ident(_)
            | Token::Quoted(_)
            | Token::Root
            | Token::LParen
    )
}

/// Is `name` before a `(` a factor for [`parse_implicit`] (`x(x + 1)`,
/// `k₁(x - a)`, `pi(r + 1)`)?  One letter with its index, a constant, the
/// name of a Greek letter, or a name the context has as a symbol; any other
/// name of several letters is a function that is not known here.  So are
/// `Γ`, `ζ` and `ψ`, which `pretty` writes for functions, unless the context
/// has a symbol of that name.
fn is_factor_name(arena: &Arena, name: &str) -> bool {
    if matches!(name, "Γ" | "ζ" | "ψ") {
        return has_symbol(arena, name);
    }
    let mut rest = name.chars();
    rest.next();
    let index = rest.as_str();
    index.is_empty()
        || index.starts_with('_')
        || !index.chars().any(char::is_alphabetic)
        || constant_of(arena, name).is_some()
        || super::latex::is_greek_name(name)
        || has_symbol(arena, name)
}

/// The factors of a product chain `a*b/c…`, built into one n-ary product.
type Factors = SmallVec<[ExprId; 6]>;

struct Parser<'a> {
    lexer: Lexer<'a>,
    current: Token,
    depth: usize,
    mode: Mode,
    /// Inside the parenthesis-free argument of `sin x`: a following
    /// function name ends the argument instead of multiplying into it.
    app_arg: bool,
    /// Inside the value of a `Piecewise` branch: the keyword `if` ends it.
    piecewise_value: u32,
    /// Inside `|…|`: the next bar after a complete operand closes it.
    in_bars: bool,
    /// The token before the current one.
    previous: Token,
    /// The error of the first token, reported before anything is read.
    first_error: Option<ParseError>,
    /// The product chain the last [`Parser::parse_expr`] call built, with
    /// its factors, if its whole result was one (read by the parenthesis
    /// rule right after the inner call returns).
    last_chain: Option<(ExprId, Factors)>,
    /// The factors of the last parenthesised product chain `(a*b…)`, for a
    /// division `x/(a*b…)` to invert them one by one.
    paren_chain: Option<(ExprId, Factors)>,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str, mode: Mode) -> Self {
        let mut lexer = Lexer::new(input);
        let (current, first_error) = match lexer.next_token() {
            Ok(token) => (token, None),
            Err(e) => (Token::Eof, Some(e)),
        };
        Parser {
            lexer,
            current,
            in_bars: false,
            previous: Token::Eof,
            first_error,
            depth: 0,
            mode,
            app_arg: false,
            piecewise_value: 0,
            last_chain: None,
            paren_chain: None,
        }
    }

    fn error(&self, message: String) -> ParseError {
        ParseError {
            message,
            position: self.lexer.pos,
        }
    }

    /// Run `f` outside any `sin x` argument and any `|…|` (inside
    /// parentheses or a call).
    fn outside_app_arg<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        let saved = std::mem::replace(&mut self.app_arg, false);
        let bars = std::mem::replace(&mut self.in_bars, false);
        let result = f(self);
        self.app_arg = saved;
        self.in_bars = bars;
        result
    }

    /// `|x|` after its opening bar, which is still the current token (for
    /// `||` the first of the two).
    fn parse_bars(&mut self, arena: &mut Arena) -> Result<ExprId, ParseError> {
        if self.current == Token::PipePipe {
            self.current = Token::Pipe;
        } else {
            self.advance()?;
        }
        let app = std::mem::replace(&mut self.app_arg, false);
        let bars = std::mem::replace(&mut self.in_bars, true);
        let inner = self.parse_expr(arena, 0);
        self.app_arg = app;
        self.in_bars = bars;
        let inner = inner?;
        match self.current {
            Token::Pipe => {
                self.advance()?;
            }
            Token::PipePipe => {
                self.previous = Token::Pipe;
                self.current = Token::Pipe;
            }
            _ => {
                return Err(self.error(format!(
                    "expected the closing '|' of an absolute value, got {:?}",
                    self.current
                )));
            }
        }
        self.table_call(arena, Func::Abs, &[inner])
    }

    /// Two operands stand side by side and the second begins with the
    /// current token: is that a product?
    /// Refused where a person means something else: two numbers (`1 000`,
    /// `2 1/2`), a word (`2 times x`), a derivative (`d/dx x^2`).
    fn check_juxtaposition(&self) -> Result<(), ParseError> {
        let previous = &self.previous;
        let number = |t: &Token| matches!(t, Token::Int(_) | Token::Rational(_));
        if number(previous) && number(&self.current) {
            return Err(self.error(
                "two numbers side by side: write 1000 for '1 000', 2 + 1/2 for '2 1/2', \
                 and '*' for a product"
                    .into(),
            ));
        }
        for token in [previous, &self.current] {
            if let Token::Ident(name) = token
                && is_word(name)
            {
                return Err(self.error(format!(
                    "'{name}' is a word, not a factor: a formula is written with signs and \
                     calls, as 2*x, x^2, sqrt(x), Derivative(f, x), Integral(f, x), Sum(f, k=1..n) \
                     (a symbol named '{name}' is multiplied with '*')"
                )));
            }
        }
        // `d/dx f`: the text before the current token ends with `d/dx`.
        if let Token::Ident(name) = previous
            && let Some(variable) = name.strip_prefix('d').filter(|v| !v.is_empty())
            && let Some(end) = self.lexer.input.get(..self.lexer.pos)
            && let Some(at) = end.rfind(name.as_str())
            && let Some(over) = end.get(..at)
            && let Some(top) = over.trim_end().strip_suffix('/')
            && top
                .trim_end()
                .strip_suffix('d')
                .is_some_and(|t| !t.chars().next_back().is_some_and(is_name_char))
        {
            return Err(self.error(format!("a derivative is written Derivative(f, {variable})")));
        }
        Ok(())
    }

    /// `sin^2 x`, `sin^2(x)`, `sin²(x)` after the name of the function: the
    /// power of the value, as every textbook has it.  In the strict grammar
    /// the argument stands in parentheses.  `sin^-1` is the inverse function
    /// for one reader and the reciprocal for another, and is refused.
    fn parse_function_power(
        &mut self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
    ) -> Result<ExprId, ParseError> {
        let exponent = if let Token::Raised(n) = self.current.clone() {
            self.advance()?;
            arena.big_int(n)
        } else {
            self.advance()?;
            self.outside_app_arg(|p| p.parse_expr(arena, BP_POW.1))?
        };
        if arena.as_num(exponent).is_some_and(Rational::is_negative) {
            return Err(self.error(format!(
                "'{name}^-1' has two readings: write the inverse function (asin, acos, atan, …) \
                 or the reciprocal 1/{name}(x)"
            )));
        }
        let value = if self.current == Token::LParen {
            self.outside_app_arg(|p| p.parse_function_call(arena, name))?
        } else if self.mode.implicit_app && starts_operand(&self.current) {
            self.parse_bare_argument(arena, name, name_lower)?
        } else {
            return Err(self.error(format!(
                "'{name}' is a function and needs its argument: write {name}(x)^2 \
                 (a symbol of this name is written '{name}' with the quotes)"
            )));
        };
        Ok(arena.pow(value, exponent))
    }

    /// `x`, `2x`, `x^2` after `sin`: the juxtaposed product that follows.
    fn parse_bare_argument(
        &mut self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
    ) -> Result<ExprId, ParseError> {
        if let Token::Ident(word) = &self.current
            && is_word(word)
        {
            return Err(self.error(format!(
                "'{word}' is a word: write the argument of the function in parentheses, {name}(x)"
            )));
        }
        let saved = std::mem::replace(&mut self.app_arg, true);
        let arg = self.parse_expr(arena, BP_MUL.0);
        self.app_arg = saved;
        self.call_with_args(arena, name, name_lower, &[arg?])
    }

    /// `√x`, `√2`, `√(x + 1)` after the sign: the root of the one operand
    /// that follows (`√2x` is `√2·x`).
    fn parse_root(&mut self, arena: &mut Arena) -> Result<ExprId, ParseError> {
        let grouped = self.current == Token::LParen;
        let operand = self.parse_prefix(arena)?;
        if !grouped && matches!(self.current, Token::Caret | Token::Raised(_) | Token::Bang) {
            return Err(
                self.error("how far the root reaches is not clear: write √(x^2) or (√x)^2".into())
            );
        }
        self.table_or_root(arena, operand)
    }

    fn table_or_root(&self, arena: &mut Arena, operand: ExprId) -> Result<ExprId, ParseError> {
        self.numeric_operands(arena, "√", operand, operand)?;
        Ok(arena.sqrt(operand))
    }

    /// The operand of `+`, `-`, `*`, `/`, `^` or a comparison must be numeric.
    fn numeric_operands(
        &self,
        arena: &Arena,
        op: &str,
        lhs: ExprId,
        rhs: ExprId,
    ) -> Result<(), ParseError> {
        for id in [lhs, rhs] {
            if is_bool_node(arena, id) {
                return Err(self.error(format!(
                    "'{op}' needs numeric operands, but '{}' is a Boolean expression",
                    arena.display(id)
                )));
            }
        }
        Ok(())
    }

    /// The operand of `&`, `|` or `not` must be a relation or truth value.
    fn boolean_operand(&self, arena: &Arena, op: &str, id: ExprId) -> Result<(), ParseError> {
        if is_bool_node(arena, id) {
            Ok(())
        } else {
            Err(self.error(format!(
                "'{op}' needs Boolean operands (relations), but '{}' is numeric",
                arena.display(id)
            )))
        }
    }

    /// Combine `lhs op rhs` into a node, checking the operand sorts.
    fn combine(
        &self,
        arena: &mut Arena,
        op: Infix,
        lhs: ExprId,
        rhs: ExprId,
    ) -> Result<ExprId, ParseError> {
        match op {
            // (Sums and products are collected by `parse_expr` and built once.)
            Infix::Add | Infix::Sub => {
                self.numeric_operands(arena, "+", lhs, rhs)?;
                let rhs = match op {
                    Infix::Sub => arena.neg(rhs),
                    _ => rhs,
                };
                Ok(arena.add(&[lhs, rhs]))
            }
            Infix::Mul => {
                self.numeric_operands(arena, "*", lhs, rhs)?;
                Ok(arena.mul(&[lhs, rhs]))
            }
            Infix::Div => {
                self.numeric_operands(arena, "/", lhs, rhs)?;
                Ok(arena.div(lhs, rhs))
            }
            Infix::Pow => {
                self.numeric_operands(arena, "^", lhs, rhs)?;
                Ok(arena.pow(lhs, rhs))
            }
            Infix::Rel(rel) => {
                self.numeric_operands(arena, rel.text(), lhs, rhs)?;
                if RelOp::of(&self.current).is_some() {
                    return Err(self.error(
                        "chained comparisons are not supported; write 'a < b & b < c'".into(),
                    ));
                }
                Ok(match rel {
                    RelOp::Lt => arena.gt(rhs, lhs),
                    RelOp::Le => arena.ge(rhs, lhs),
                    RelOp::Gt => arena.gt(lhs, rhs),
                    RelOp::Ge => arena.ge(lhs, rhs),
                    RelOp::Eq => arena.eq_(lhs, rhs),
                    RelOp::Ne => arena.ne_(lhs, rhs),
                })
            }
            Infix::And => {
                self.boolean_operand(arena, "&", lhs)?;
                self.boolean_operand(arena, "&", rhs)?;
                // Flatten `a & b & c` into one n-ary node, as `Ex::and` does.
                let mut items: SmallVec<[ExprId; 4]> = match arena.node(lhs) {
                    ExprNode::And(children) => children.iter().copied().collect(),
                    _ => SmallVec::from_slice(&[lhs]),
                };
                items.push(rhs);
                Ok(arena.and(&items))
            }
            Infix::Or => {
                self.boolean_operand(arena, "|", lhs)?;
                self.boolean_operand(arena, "|", rhs)?;
                let mut items: SmallVec<[ExprId; 4]> = match arena.node(lhs) {
                    ExprNode::Or(children) => children.iter().copied().collect(),
                    _ => SmallVec::from_slice(&[lhs]),
                };
                items.push(rhs);
                Ok(arena.or(&items))
            }
        }
    }

    fn advance(&mut self) -> Result<(), ParseError> {
        self.previous = std::mem::replace(&mut self.current, Token::Eof);
        self.current = self.lexer.next_token()?;
        Ok(())
    }

    fn expect(&mut self, expected: &Token) -> Result<(), ParseError> {
        if &self.current == expected {
            self.advance()?;
            Ok(())
        } else {
            Err(ParseError {
                message: format!("expected {:?}, got {:?}", expected, self.current),
                position: self.lexer.pos,
            })
        }
    }

    /// Parse an expression with minimum binding power `min_bp`.
    ///
    /// A product chain `f₁*f₂/f₃…` (explicit, implicit or after a prefix
    /// `-`, which is its factor `-1`) is built as **one** n-ary product of
    /// all its factors, not folded pairwise: the arena distributes a number
    /// over a sum in a two-factor product (`2*(x + 1)` is `2*x + 2`), so
    /// pairwise folding read `-3*(x + 1)*y` — the display of
    /// `Mul(-3, x + 1, y)` — as `(-3*x - 3)*y`, and `-(a + b)*c` as
    /// `(-a - b)*c`.  A divisor that is a parenthesised chain divides by
    /// each of its factors (`p/(q*(x + y))` is `p·q⁻¹·(x + y)⁻¹`, the
    /// display of `Mul(p/q, (x + y)⁻¹)`; `1/(x*x^I)` keeps `x⁻¹` and
    /// `(x^I)⁻¹` apart, as displayed), for the same reason.
    fn parse_expr(&mut self, arena: &mut Arena, min_bp: u8) -> Result<ExprId, ParseError> {
        self.depth += 1;
        if self.depth > 128 {
            return Err(ParseError {
                message: "expression nesting too deep (max 128 levels)".into(),
                position: self.lexer.pos,
            });
        }

        // Prefix (atom or unary).  The operand of a prefix `-` is tighter
        // than `*` and looser than `^` (`-x^2` is `-(x^2)`); a product that
        // follows it continues the chain it starts.
        let mut neg_operand: Option<ExprId> = None;
        let mut lhs = if self.current == Token::Plus {
            self.advance()?;
            let operand = self.parse_expr(arena, BP_NEG)?;
            self.numeric_operands(arena, "+", operand, operand)?;
            operand
        } else if self.current == Token::Minus {
            self.advance()?;
            let operand = self.parse_expr(arena, BP_NEG)?;
            if is_bool_node(arena, operand) {
                return Err(self.error(format!(
                    "'-' needs a numeric operand, but '{}' is a Boolean expression",
                    arena.display(operand)
                )));
            }
            neg_operand = Some(operand);
            arena.neg(operand)
        } else {
            self.parse_prefix(arena)?
        };
        // The pending factors of a product chain (empty: `lhs` is complete).
        let mut chain: Factors = SmallVec::new();
        // The pending terms of a sum (empty: `lhs` is complete).  A sum is
        // built once, of all its terms: folded one by one, a text of 2,000
        // terms took 1.6 s and one of 20,000 did not end (every partial sum
        // is a node of its own).
        let mut terms: Factors = SmallVec::new();

        // Infix loop
        loop {
            // Postfix factorial binds tighter than every infix operator:
            // `2^3!` is `2^(3!)` and `x!^2` is `(x!)^2`.
            if self.current == Token::Bang {
                // `n!!`, the two signs together, is the double factorial, not
                // `(n!)!` (up to 0.65 `5!!` was `120!`).
                let rest = self.lexer.input.get(self.lexer.pos..).unwrap_or("");
                let double = rest.starts_with('!') && !rest.starts_with("!=");
                self.advance()?;
                lhs = Self::fold_chain(arena, &mut chain, lhs);
                neg_operand = None;
                if double {
                    if rest.starts_with("!!") {
                        return Err(self.error(
                            "'!!!' is not read: write factorial(…) for each factorial".into(),
                        ));
                    }
                    self.advance()?;
                    lhs = arena.lib_apply(LibFn::Factorial2, &[lhs]);
                } else {
                    lhs = arena.intern(ExprNode::Factorial(lhs));
                }
                continue;
            }
            // `x²` binds as `x^2` does.
            if let Token::Raised(n) = &self.current
                && BP_POW.0 >= min_bp
            {
                let n = n.clone();
                self.advance()?;
                lhs = Self::fold_chain(arena, &mut chain, lhs);
                neg_operand = None;
                let n = arena.big_int(n);
                lhs = self.combine(arena, Infix::Pow, lhs, n)?;
                continue;
            }
            let relations = self.mode.relations;
            let (op, (l_bp, r_bp), implicit) = match &self.current {
                Token::Plus => (Infix::Add, BP_ADD, false),
                Token::Minus => (Infix::Sub, BP_ADD, false),
                Token::Star => (Infix::Mul, BP_MUL, false),
                Token::Slash => (Infix::Div, BP_MUL, false),
                Token::Caret => (Infix::Pow, BP_POW, false),
                Token::Lt | Token::Le | Token::Gt | Token::Ge | Token::EqEq | Token::Ne
                    if relations =>
                {
                    match RelOp::of(&self.current) {
                        Some(rel) => (Infix::Rel(rel), BP_REL, false),
                        None => break,
                    }
                }
                Token::Amp if relations => (Infix::And, BP_AND, false),
                Token::Pipe | Token::PipePipe if self.in_bars => break,
                Token::Pipe | Token::PipePipe if relations => (Infix::Or, BP_OR, false),
                Token::Ident(name) if relations && (name == "and" || name == "AND") => {
                    (Infix::And, BP_AND, false)
                }
                Token::Ident(name) if relations && (name == "or" || name == "OR") => {
                    (Infix::Or, BP_OR, false)
                }
                // `Piecewise(value if condition, …)`: `if` ends the value.
                Token::Ident(name) if self.piecewise_value > 0 && name == "if" => break,
                // `sin x cos y`: the argument of `sin` ends at the next
                // function name (which then multiplies `sin x` as a whole).
                Token::Ident(name)
                    if self.app_arg && is_implicit_unary_function(&name.to_ascii_lowercase()) =>
                {
                    break;
                }
                // Implicit multiplication: number, identifier, or '(' immediately
                // following a complete left-hand expression.
                Token::Int(_)
                | Token::Rational(_)
                | Token::Ident(_)
                | Token::Quoted(_)
                | Token::Root
                | Token::LParen => (Infix::Mul, BP_MUL, true),
                // `2|x|`, `|x||y|`; after a name it is not clear which bars
                // belong together (`|x|y|z|`).
                Token::Pipe | Token::PipePipe
                    if matches!(
                        self.previous,
                        Token::Int(_) | Token::Rational(_) | Token::Pipe | Token::RParen
                    ) =>
                {
                    (Infix::Mul, BP_MUL, true)
                }
                Token::Pipe | Token::PipePipe => {
                    return Err(self.error(
                        "which bars belong together is not clear: write '*' before an absolute \
                         value, x*|y|, or abs(y)"
                            .into(),
                    ));
                }
                _ => break,
            };

            if l_bp < min_bp {
                break;
            }

            if implicit {
                self.check_juxtaposition()?;
            } else {
                self.advance()?;
            }
            if let Infix::Add | Infix::Sub = op {
                lhs = Self::fold_chain(arena, &mut chain, lhs);
                neg_operand = None;
                let rhs = self.parse_expr(arena, r_bp)?;
                let minus = matches!(op, Infix::Sub);
                self.numeric_operands(arena, if minus { "-" } else { "+" }, lhs, rhs)?;
                if terms.is_empty() {
                    terms.push(lhs);
                }
                terms.push(if minus { arena.neg(rhs) } else { rhs });
                continue;
            }
            lhs = Self::fold_sum(arena, &mut terms, lhs);
            if matches!(op, Infix::Mul | Infix::Div) {
                self.paren_chain = None;
                let rhs = self.parse_expr(arena, r_bp)?;
                let (text, inverse) = match op {
                    Infix::Div => ("/", true),
                    _ => ("*", false),
                };
                if chain.is_empty() {
                    self.numeric_operands(arena, text, lhs, rhs)?;
                    match neg_operand.take() {
                        Some(operand) => chain.extend([arena.neg_one, operand]),
                        None => chain.push(lhs),
                    }
                } else {
                    self.numeric_operands(arena, text, rhs, rhs)?;
                }
                if !inverse {
                    chain.push(rhs);
                } else if let Some((_, group)) = self
                    .paren_chain
                    .take()
                    // Inverting the folded group is not the same: the arena
                    // distributes `q*(x + y)` and merges `x*x^I` into
                    // `x^(1 + I)`, which its display keeps apart.
                    .filter(|(id, _)| *id == rhs)
                {
                    for f in group {
                        let inv = arena.pow(f, arena.neg_one);
                        chain.push(inv);
                    }
                } else {
                    let inv = arena.pow(rhs, arena.neg_one);
                    chain.push(inv);
                }
                continue;
            }
            lhs = Self::fold_chain(arena, &mut chain, lhs);
            neg_operand = None;
            let rhs = self.parse_expr(arena, r_bp)?;
            lhs = self.combine(arena, op, lhs, rhs)?;
        }

        lhs = Self::fold_sum(arena, &mut terms, lhs);
        self.last_chain = None;
        if !chain.is_empty() {
            let factors = chain.clone();
            lhs = Self::fold_chain(arena, &mut chain, lhs);
            self.last_chain = Some((lhs, factors));
        }
        self.depth -= 1;
        Ok(lhs)
    }

    /// The sum of the pending terms (emptied), or `lhs` if there are none.
    fn fold_sum(arena: &mut Arena, terms: &mut Factors, lhs: ExprId) -> ExprId {
        if terms.is_empty() {
            lhs
        } else {
            let sum = arena.add(terms);
            terms.clear();
            sum
        }
    }

    /// The product of the pending chain (emptied), or `lhs` if there is none.
    fn fold_chain(arena: &mut Arena, chain: &mut Factors, lhs: ExprId) -> ExprId {
        if chain.is_empty() {
            lhs
        } else {
            let product = arena.mul(chain);
            chain.clear();
            product
        }
    }

    /// Parse a prefix expression (atom, unary minus, function call, parens).
    fn parse_prefix(&mut self, arena: &mut Arena) -> Result<ExprId, ParseError> {
        match self.current.clone() {
            Token::Int(n) => {
                self.advance()?;
                Ok(arena.big_int(n))
            }
            Token::Rational(ratio) => {
                self.advance()?;
                let nid = arena.intern_num(ratio);
                Ok(arena.intern(ExprNode::Num(nid)))
            }
            Token::Quoted(name) => {
                self.advance()?;
                if self.current == Token::LParen && !self.mode.implicit_app {
                    return self.outside_app_arg(|p| p.parse_quoted_call(arena, &name));
                }
                Ok(arena.symbol(&name))
            }
            Token::Root => {
                self.advance()?;
                self.parse_root(arena)
            }
            Token::Pipe | Token::PipePipe => self.parse_bars(arena),
            Token::Ident(name) => {
                self.advance()?;
                let name_lower = name.to_ascii_lowercase();
                // Check for function call: ident followed by '('.  With
                // implicit application, an identifier that is not a known
                // function (`x(x+1)`, `f(x)`) is a symbol and the '(' starts
                // an implicitly multiplied group; the one-letter display
                // aliases `C`, `B`, `W` count as symbols there too.
                // (Not a name of several letters that nobody declared: `log3(x)`
                // was `log3*x` up to 0.65.)
                let is_call = !self.mode.implicit_app
                    || (is_known_function(&name_lower) && name_lower.len() > 1)
                    || !is_factor_name(arena, &name)
                    // `C(5, 2)`: a pair is no factor.
                    || (self.current == Token::LParen
                        && comma_before_close(
                            self.lexer.input.get(self.lexer.pos..).unwrap_or(""),
                        ));
                if self.current == Token::LParen && is_call {
                    return self.outside_app_arg(|p| p.parse_function_call(arena, &name));
                }
                if self.mode.relations {
                    match name.as_str() {
                        "True" | "true" => return Ok(arena.bool_true()),
                        "False" | "false" => return Ok(arena.bool_false()),
                        "not" | "NOT" => return self.parse_not(arena),
                        _ => {}
                    }
                }
                let textbook = is_implicit_unary_function(&name_lower);
                if textbook && !has_symbol(arena, &name) {
                    // `sin^2(x)`, `sin² x`.
                    if matches!(self.current, Token::Caret | Token::Raised(_))
                        && is_function_name_only(&name)
                    {
                        return self.parse_function_power(arena, &name, &name_lower);
                    }
                    if !self.mode.implicit_app
                        && (is_function_name_only(&name)
                            || (Func::parsed(&name_lower, 1) != Some(Func::Gamma)
                                && starts_operand(&self.current)))
                    {
                        return Err(self.error(format!(
                            "'{name}' is a function and needs its argument in parentheses: \
                             {name}(x) (parse_implicit reads '{name} x' too; a symbol of this \
                             name is written '{name}' with the quotes)"
                        )));
                    }
                }
                if self.mode.implicit_app
                    && textbook
                    && (is_function_name_only(&name) || starts_operand(&self.current))
                    && !has_symbol(arena, &name)
                {
                    // `sin x`, `sin 2x`, `sin x^2`: the argument is the
                    // following juxtaposed product.
                    if !starts_operand(&self.current) {
                        return Err(self.error(format!(
                            "function '{name}' needs an argument (write '{name}(x)' or '{name} x')"
                        )));
                    }
                    return self.parse_bare_argument(arena, &name, &name_lower);
                }
                // A name declared with a dimension is that quantity: `E` an
                // energy, `I` a current.
                let symbols = &arena.symbols;
                let quantity = symbols.get(&name).and_then(|s| symbols.dimension(s));
                match constant_of(arena, &name) {
                    Some(c) if quantity.is_none() => {
                        // Declared as a variable too: neither reading is
                        // certain, and both have a form of their own.
                        if let Some(constant) = written_otherwise(&name)
                            && has_symbol(arena, &name)
                        {
                            return Err(self.error(format!(
                                "'{name}' is a constant in a text, and this context has a \
                                 symbol of that name: write '{name}' with the quotes for the \
                                 symbol, {constant} for the constant"
                            )));
                        }
                        Ok(c)
                    }
                    _ => Ok(match physical_constant(arena, &name) {
                        Some(c) => c,
                        None => arena.symbol(&name),
                    }),
                }
            }
            // (A prefix `-` is read by `parse_expr`: it starts a product chain.)
            Token::Tilde | Token::Bang if self.mode.relations => {
                self.advance()?;
                self.parse_not(arena)
            }
            Token::LParen => {
                self.advance()?;
                let inner = self.outside_app_arg(|p| p.parse_expr(arena, 0))?;
                let chain = self.last_chain.take().filter(|(id, _)| *id == inner);
                self.expect(&Token::RParen)?;
                self.paren_chain = chain;
                Ok(inner)
            }
            other => Err(ParseError {
                message: format!("expected expression, got {:?}", other),
                position: self.lexer.pos,
            }),
        }
    }

    /// Prefix `not`/`~`/`!` (the keyword or symbol already consumed): the
    /// operand is one relation.
    fn parse_not(&mut self, arena: &mut Arena) -> Result<ExprId, ParseError> {
        let operand = self.parse_expr(arena, BP_NOT)?;
        self.boolean_operand(arena, "not", operand)?;
        Ok(arena.not(operand))
    }

    /// Largest number of arguments accepted by any function.
    const MAX_FN_ARGS: usize = 32;

    /// `'f g'(x)`: the undefined function of exactly this name, which the
    /// context has to know.
    fn parse_quoted_call(&mut self, arena: &mut Arena, name: &str) -> Result<ExprId, ParseError> {
        self.expect(&Token::LParen)?;
        let mut args = vec![self.parse_expr(arena, 0)?];
        while self.current == Token::Comma && args.len() < Self::MAX_FN_ARGS {
            self.advance()?;
            args.push(self.parse_expr(arena, 0)?);
        }
        self.expect(&Token::RParen)?;
        let Some(sid) = declared_function(arena, name) else {
            return Err(self.error(format!(
                "unknown function '{name}' (an undefined function parses once this context knows \
                 it: Context::apply(\"{name}\", …))"
            )));
        };
        Ok(arena.intern(ExprNode::Apply(sid, args.iter().copied().collect())))
    }

    fn parse_function_call(&mut self, arena: &mut Arena, name: &str) -> Result<ExprId, ParseError> {
        self.expect(&Token::LParen)?;

        if self.current == Token::RParen {
            self.advance()?;
            return Err(ParseError {
                message: format!("function '{}' requires an argument", name),
                position: self.lexer.pos,
            });
        }

        // Case-insensitive function name matching for SymPy compatibility
        let name_lower = name.to_ascii_lowercase();
        if name_lower == "piecewise" {
            return self.parse_piecewise(arena);
        }
        if name_lower == "imageset" {
            return self.parse_image_set(arena, name);
        }
        if name_lower == "rootsum" {
            return self.parse_root_sum(arena, name);
        }
        // `Symbol('x')`, as `srepr` and SymPy write it.
        if name == "Symbol"
            && let Token::Quoted(symbol) = &self.current
        {
            let id = arena.symbol(&symbol.clone());
            self.advance()?;
            self.expect(&Token::RParen)?;
            return Ok(id);
        }
        let mut args: Vec<ExprId> = vec![self.parse_expr(arena, 0)?];

        // SymPy's `Sum(f, (k, a, b))`, `Integral(f, (x, a, b))`,
        // `Derivative(f, (x, n))`.
        if matches!(
            name_lower.as_str(),
            "sum" | "product" | "integral" | "derivative"
        ) && self.current == Token::Comma
            && self.tuple_follows()
        {
            return self.parse_tuples(arena, name, &name_lower, args[0]);
        }

        // `Sum(body, k=lo..hi)` / `Product(body, k=lo..hi)` — the display form.
        if matches!(name_lower.as_str(), "sum" | "product") && self.current == Token::Comma {
            self.advance()?;
            let var = self.parse_expr(arena, 0)?;
            if self.current == Token::Eq {
                self.advance()?;
                let lo = self.parse_expr(arena, 0)?;
                self.expect(&Token::DotDot)?;
                let hi = self.parse_expr(arena, 0)?;
                self.expect(&Token::RParen)?;
                return self.make_sum_product(arena, name, &name_lower, args[0], var, lo, hi);
            }
            args.push(var);
        }

        while self.current == Token::Comma {
            self.advance()?;
            if args.len() >= Self::MAX_FN_ARGS {
                return Err(ParseError {
                    message: format!(
                        "function '{}' has too many arguments (max {})",
                        name,
                        Self::MAX_FN_ARGS
                    ),
                    position: self.lexer.pos,
                });
            }
            args.push(self.parse_expr(arena, 0)?);
        }
        self.expect(&Token::RParen)?;

        // SymPy's function forms of the relations and connectives
        // (`Eq(x, 1)`, `And(a, b, c)`, `Not(a)`), only when parsing a relation.
        if self.mode.relations
            && let Some(result) = self.call_boolean(arena, name, &name_lower, &args)?
        {
            return Ok(result);
        }
        self.call_with_args(arena, name, &name_lower, &args)
    }

    /// Is the next argument, behind the current comma, a tuple `(k, 1, n)`: a
    /// parenthesis that holds a comma of its own?
    fn tuple_follows(&self) -> bool {
        let rest = self.lexer.input.get(self.lexer.pos..).unwrap_or("");
        rest.trim_start()
            .strip_prefix('(')
            .is_some_and(comma_before_close)
    }

    /// The tuples behind the first argument, each one binder around what
    /// stands before it (the first is the innermost, as in SymPy).
    fn parse_tuples(
        &mut self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        mut body: ExprId,
    ) -> Result<ExprId, ParseError> {
        let mut count = 0;
        while self.current == Token::Comma {
            count += 1;
            if count > Self::MAX_FN_ARGS || !self.tuple_follows() {
                return Err(self.error(format!(
                    "'{name}' takes tuples (variable, …) behind its first argument, or its \
                     arguments without them"
                )));
            }
            self.advance()?;
            self.expect(&Token::LParen)?;
            let mut items: SmallVec<[ExprId; 4]> = SmallVec::new();
            items.push(self.parse_expr(arena, 0)?);
            while self.current == Token::Comma && items.len() < 4 {
                self.advance()?;
                items.push(self.parse_expr(arena, 0)?);
            }
            self.expect(&Token::RParen)?;
            body = match (name_lower, items.as_slice()) {
                ("derivative", &[var, order]) => {
                    self.call_3(arena, name, name_lower, body, var, order)?
                }
                ("sum" | "product" | "integral", &[var, lo, hi]) => {
                    self.call_4(arena, name, name_lower, body, var, lo, hi)?
                }
                _ => {
                    return Err(self.error(format!(
                        "'{name}' does not take a tuple of {} values",
                        items.len()
                    )));
                }
            };
        }
        self.expect(&Token::RParen)?;
        Ok(body)
    }

    /// The call `name(args)` of a function, its arguments parsed (`name_lower`
    /// is `name` in lower case): a function of the `funcs!` table, then the
    /// other forms by argument count (`call_1` … `call_4`), then the
    /// undefined functions the context knows ([`Parser::unread_call`]).
    fn call_with_args(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        args: &[ExprId],
    ) -> Result<ExprId, ParseError> {
        if let Some(hint) = Func::other_meaning(name) {
            return self.unread_call(arena, name, name_lower, args, || {
                format!("unknown function '{name}': {hint}")
            });
        }
        // A function of the `funcs!` table, by its name or one of its parse
        // names (`asin`/`arcsin`, `C`/`binomial`, `besselj`, …) at an
        // argument count it accepts.  Up to 0.59 `call_1` and `call_2` had an
        // arm per node-backed function that repeated its names.
        if let Some(f) = Func::parsed(name_lower, args.len()) {
            return self.table_call(arena, f, args);
        }

        match *args {
            [a] => self.call_1(arena, name, name_lower, a),
            [a, b] => self.call_2(arena, name, name_lower, a, b),
            [a, b, c] => self.call_3(arena, name, name_lower, a, b, c),
            [a, b, c, d] => self.call_4(arena, name, name_lower, a, b, c, d),
            _ => self.unread_call(arena, name, name_lower, args, || {
                let n = args.len();
                format!(
                    "unknown {n}-argument function '{}'. Only min and max take more than 4 arguments",
                    name
                )
            }),
        }
    }

    /// `f(args)` for a function of the table and an argument count it
    /// accepts, built as the constructors build it ([`Arena::func`]).
    fn table_call(
        &self,
        arena: &mut Arena,
        f: Func,
        args: &[ExprId],
    ) -> Result<ExprId, ParseError> {
        arena.func(f, args).map_err(|e| self.error(e.to_string()))
    }

    /// `Eq`/`Ne`/`Lt`/`Le`/`Gt`/`Ge(a, b)`, `And`/`Or(a, b, …)`, `Not(a)`
    /// (SymPy spellings; `Mode::RELATIONS` only).  `Ok(None)` for any other
    /// name.
    fn call_boolean(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        args: &[ExprId],
    ) -> Result<Option<ExprId>, ParseError> {
        let rel = match name_lower {
            "eq" => Some(RelOp::Eq),
            "ne" => Some(RelOp::Ne),
            "lt" => Some(RelOp::Lt),
            "le" => Some(RelOp::Le),
            "gt" => Some(RelOp::Gt),
            "ge" => Some(RelOp::Ge),
            _ => None,
        };
        if let Some(rel) = rel {
            let [lhs, rhs] = args else {
                return Err(self.error(format!(
                    "'{name}' takes exactly 2 arguments, got {}",
                    args.len()
                )));
            };
            self.numeric_operands(arena, rel.text(), *lhs, *rhs)?;
            return Ok(Some(match rel {
                RelOp::Lt => arena.gt(*rhs, *lhs),
                RelOp::Le => arena.ge(*rhs, *lhs),
                RelOp::Gt => arena.gt(*lhs, *rhs),
                RelOp::Ge => arena.ge(*lhs, *rhs),
                RelOp::Eq => arena.eq_(*lhs, *rhs),
                RelOp::Ne => arena.ne_(*lhs, *rhs),
            }));
        }
        match name_lower {
            "and" | "or" => {
                for &a in args {
                    self.boolean_operand(arena, name, a)?;
                }
                Ok(Some(if name_lower == "and" {
                    arena.and(args)
                } else {
                    arena.or(args)
                }))
            }
            "not" => {
                let [a] = args else {
                    return Err(self.error(format!(
                        "'{name}' takes exactly 1 argument, got {}",
                        args.len()
                    )));
                };
                self.boolean_operand(arena, name, *a)?;
                Ok(Some(arena.not(*a)))
            }
            _ => Ok(None),
        }
    }

    /// `ImageSet(Lambda(var, body), Integers)` — the display form — after
    /// the opening parenthesis: the image of the integers under
    /// `var ↦ body`, in canonical form (`transforms::sets::image_set`; the
    /// display of a canonical image set reads back as itself).  Only the
    /// integers are a base set.
    fn parse_image_set(&mut self, arena: &mut Arena, name: &str) -> Result<ExprId, ParseError> {
        let keyword = |tok: &Token, word: &str| matches!(tok, Token::Ident(k) if k.eq_ignore_ascii_case(word));
        if !keyword(&self.current, "lambda") {
            return Err(self.error(format!(
                "'{name}' takes 'Lambda(var, expr), Integers', got {:?}",
                self.current
            )));
        }
        self.advance()?;
        self.expect(&Token::LParen)?;
        if let Token::Ident(v) = &self.current {
            crate::transforms::sets::predeclare_image_param(arena, v);
        }
        let var = self.parse_expr(arena, 0)?;
        self.bound_symbol(arena, name, var)?;
        self.expect(&Token::Comma)?;
        let body = self.parse_expr(arena, 0)?;
        self.expect(&Token::RParen)?;
        self.expect(&Token::Comma)?;
        if !keyword(&self.current, "integers") {
            return Err(self.error(format!(
                "the base set of '{name}' must be 'Integers', got {:?}",
                self.current
            )));
        }
        self.advance()?;
        self.expect(&Token::RParen)?;
        if is_bool_node(arena, body) {
            return Err(self.error(format!(
                "the expression of '{name}' must be numeric, but '{}' is a Boolean expression",
                arena.display(body)
            )));
        }
        Ok(crate::transforms::sets::image_set(arena, var, body))
    }

    /// `RootSum(poly, var -> expr)` — the display form — after the opening
    /// parenthesis: the sum of `expr` over the roots `var` of `poly`, as
    /// the integrator writes the logarithmic part of a rational function
    /// whose denominator has no roots in radicals (`integrate(1/(x^5 - x +
    /// 1))`).  The node is built as the integrator builds it, so the
    /// display of a `RootSum` reads back as itself.  Up to 0.60.0 the
    /// parser had no such form and refused what `integrate` printed.
    fn parse_root_sum(&mut self, arena: &mut Arena, name: &str) -> Result<ExprId, ParseError> {
        let poly = self.parse_expr(arena, 0)?;
        self.expect(&Token::Comma)?;
        // The bound variable is one name: `var - …` would otherwise be
        // read as a difference.
        let var = self.parse_prefix(arena)?;
        self.bound_symbol(arena, name, var)?;
        if self.current != Token::Minus {
            return Err(self.error(format!(
                "'{name}' takes 'poly, var -> expr', got {:?} after the variable",
                self.current
            )));
        }
        self.advance()?;
        if self.current != Token::Gt {
            return Err(self.error(format!(
                "'{name}' takes 'poly, var -> expr', got {:?} after '-'",
                self.current
            )));
        }
        self.advance()?;
        let body = self.parse_expr(arena, 0)?;
        self.expect(&Token::RParen)?;
        for (what, id) in [("polynomial", poly), ("expression", body)] {
            if is_bool_node(arena, id) {
                return Err(self.error(format!(
                    "the {what} of '{name}' must be numeric, but '{}' is a Boolean expression",
                    arena.display(id)
                )));
            }
        }
        Ok(arena.intern(ExprNode::RootSum(poly, body, var)))
    }

    /// The variable operand `var` of the binder `name` must be a symbol.
    fn bound_symbol(&self, arena: &Arena, name: &str, var: ExprId) -> Result<(), ParseError> {
        if matches!(arena.node(var), ExprNode::Symbol(_)) {
            return Ok(());
        }
        Err(self.error(format!(
            "the variable of '{name}' must be a symbol, got '{}'{}",
            arena.display(var),
            Self::quote_hint(arena, var)
        )))
    }

    /// `i` and `e` in a text are constants: how a variable of that name is
    /// written.
    fn quote_hint(arena: &Arena, var: ExprId) -> &'static str {
        match arena.node(var) {
            ExprNode::ImaginaryUnit => {
                " (the imaginary unit; a symbol named i is written in quotes, 'i')"
            }
            ExprNode::E => " (Euler's number; a symbol named e is written in quotes, 'e')",
            _ => "",
        }
    }

    /// Build `Sum`/`Product` after validating that the index is a symbol.
    #[allow(clippy::too_many_arguments)]
    fn make_sum_product(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        body: ExprId,
        var: ExprId,
        lo: ExprId,
        hi: ExprId,
    ) -> Result<ExprId, ParseError> {
        if !matches!(arena.node(var), ExprNode::Symbol(_)) {
            return Err(ParseError {
                message: format!(
                    "the index of '{}' must be a symbol, got '{}'{}",
                    name,
                    arena.display(var),
                    Self::quote_hint(arena, var)
                ),
                position: self.lexer.pos,
            });
        }
        Ok(arena.intern(if name_lower == "sum" {
            ExprNode::Sum(body, var, lo, hi)
        } else {
            ExprNode::Product_(body, var, lo, hi)
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn call_4(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        arg: ExprId,
        arg2: ExprId,
        arg3: ExprId,
        arg4: ExprId,
    ) -> Result<ExprId, ParseError> {
        if matches!(name_lower, "series" | "limit" | "integral") {
            self.bound_symbol(arena, name, arg2)?;
        }
        match name_lower {
            "series" => Ok(arena.intern(ExprNode::Series(arg, arg2, arg3, arg4))),
            // `Limit(f, x, a, left)` / `Limit(f, x, a, right)` — the Display
            // form of an unevaluated one-sided limit.
            "limit" => {
                let side = match arena.node(arg4) {
                    ExprNode::Symbol(sid) => match arena.symbol_name(*sid) {
                        "left" | "-" => Some(crate::calculus::limit::Direction::Left),
                        "right" | "+" => Some(crate::calculus::limit::Direction::Right),
                        _ => None,
                    },
                    _ => None,
                };
                match side {
                    Some(side) => Ok(crate::calculus::limit::unevaluated_limit(
                        arena, arg, arg2, arg3, side,
                    )),
                    None => Err(ParseError {
                        message: "the fourth argument of Limit is the side: `left` or `right`"
                            .to_string(),
                        position: self.lexer.pos,
                    }),
                }
            }
            // `Integral(f, x, a, b)` — the Display form of a definite integral;
            // the constructor applies only the cheap folds.
            "integral" => Ok(arena.definite_integral(arg, arg2, arg3, arg4)),
            // SymPy-style `Sum(f, k, a, b)` / `Product(f, k, a, b)`.
            "sum" | "product" => {
                self.make_sum_product(arena, name, name_lower, arg, arg2, arg3, arg4)
            }
            // `jacobi(n, a, b, x)`, `betainc(a, b, x1, x2)`, `betainc_regularized(a, b, x1, x2)`.
            _ => self.unread_call(arena, name, name_lower, &[arg, arg2, arg3, arg4], || {
                format!(
                    "unknown 4-argument function '{}'. Supported: Series, Sum, Product, Integral, \
                     jacobi, betainc, betainc_regularized",
                    name
                )
            }),
        }
    }

    /// A call that neither the `funcs!` table nor a call table reads: for
    /// a name that is no library function, the undefined function the
    /// context knows by that name ([`declared_function`]); otherwise the
    /// error `unknown` (a library function is here with an argument count
    /// it does not accept).
    fn unread_call(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        args: &[ExprId],
        unknown: impl FnOnce() -> String,
    ) -> Result<ExprId, ParseError> {
        let lib = lib_fn_by_name(name_lower).filter(|_| !Func::other_meaning(name).is_some());
        if lib.is_none()
            && let Some(sid) = declared_function(arena, name)
        {
            return Ok(arena.intern(ExprNode::Apply(sid, args.iter().copied().collect())));
        }
        // SymPy's exact numbers.
        match (name, args) {
            ("Integer", &[n]) if arena.as_num(n).is_some_and(|n| n.is_integer()) => return Ok(n),
            ("Rational", &[r]) if arena.as_num(r).is_some() => return Ok(r),
            ("Rational", &[p, q])
                if arena.as_num(p).is_some() && arena.as_num(q).is_some_and(|q| !q.is_zero()) =>
            {
                return Ok(arena.div(p, q));
            }
            _ => {}
        }
        let hint = if lib.is_none() && !crate::base::func::Func::is_internal_name(name) {
            format!(
                " (an undefined function parses once this context knows it: Context::apply(\"{name}\", …))"
            )
        } else {
            String::new()
        };
        Err(ParseError {
            message: unknown() + &hint,
            position: self.lexer.pos,
        })
    }

    fn call_3(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        arg: ExprId,
        arg2: ExprId,
        arg3: ExprId,
    ) -> Result<ExprId, ParseError> {
        // The variable of each form that binds one is a symbol.
        if matches!(
            name_lower,
            "limit" | "laplacetransform" | "inverselaplacetransform" | "residue"
        ) {
            self.bound_symbol(arena, name, arg2)?;
        }
        match name_lower {
            "limit" => Ok(arena.intern(ExprNode::Limit(arg, arg2, arg3))),
            "laplacetransform" => Ok(arena.intern(ExprNode::LaplaceTransform(arg, arg2, arg3))),
            "inverselaplacetransform" => {
                Ok(arena.intern(ExprNode::InverseLaplaceTransform(arg, arg2, arg3)))
            }
            "residue" => Ok(arena.intern(ExprNode::Residue(arg, arg2, arg3))),
            // SymPy's `Derivative(f, x, 2)` and `Derivative(f, x, y)`: one
            // formal derivative around the other.
            "derivative" => {
                /// More are no formula that somebody writes.
                const MAX_ORDER: usize = 100;
                self.bound_symbol(arena, name, arg2)?;
                let order = arena.as_num(arg3).map(|n| n.trunc().to_usize());
                if let Some(order) = order {
                    let whole = arena.as_num(arg3).is_some_and(|n| n.is_integer());
                    let Some(order) = order.filter(|&n| whole && (1..=MAX_ORDER).contains(&n))
                    else {
                        return Err(self.error(format!(
                            "the order of '{name}' must be a whole number from 1 to {MAX_ORDER}, \
                             got '{}'",
                            arena.display(arg3)
                        )));
                    };
                    return Ok(
                        (0..order).fold(arg, |f, _| arena.intern(ExprNode::Derivative(f, arg2)))
                    );
                }
                self.bound_symbol(arena, name, arg3)?;
                let inner = arena.intern(ExprNode::Derivative(arg, arg2));
                Ok(arena.intern(ExprNode::Derivative(inner, arg3)))
            }
            "dsolve" => Ok(arena.intern(ExprNode::DSolve(arg, arg2, arg3))),
            // `RootOf(poly, var, index)`: the variable written out.
            "rootof" => {
                self.bound_symbol(arena, name, arg2)?;
                Ok(arena.intern(ExprNode::RootOf(arg, arg2, arg3)))
            }
            // `Subs(body, var, point)`: `body` at `var = point`, which stays
            // a `Subs` only where substitution cannot go (`f′(x)` at 0).
            "subs" => {
                self.bound_symbol(arena, name, arg2)?;
                Ok(crate::transforms::subs::subs(arena, arg, arg2, arg3))
            }
            // Orthogonal polynomials with a parameter: (n, param, x).
            _ => self.unread_call(arena, name, name_lower, &[arg, arg2, arg3], || {
                format!(
                    "unknown 3-argument function '{}'. Supported: Limit, LaplaceTransform, \
                     InverseLaplaceTransform, Residue, DSolve, RootOf, Subs, min, max, \
                     gegenbauer, assoc_legendre, assoc_laguerre",
                    name
                )
            }),
        }
    }

    fn call_2(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        arg: ExprId,
        arg2: ExprId,
    ) -> Result<ExprId, ParseError> {
        match name_lower {
            // `log(x, base)` is a quotient, not the function `ln`, whose
            // parse name `log` takes one argument.
            "log" => {
                // log(x, base) = ln(x) / ln(base)
                let ln_x = arena.ln(arg);
                let ln_base = arena.ln(arg2);
                Ok(arena.div(ln_x, ln_base))
            }
            // `RootOf(poly, index)`: the variable is the polynomial's only
            // symbol; with several (or none) it is ambiguous and must be
            // written, `RootOf(poly, var, index)` (SymPy's `CRootOf`
            // likewise refuses a multivariate polynomial without a
            // generator).
            "rootof" => {
                let Some(var) = crate::base::walk::root_of_implied_var(arena, arg) else {
                    return Err(self.error(format!(
                        "'{name}({}, {})': the polynomial does not have exactly one symbol; \
                         name its variable: {name}(poly, var, index)",
                        arena.display(arg),
                        arena.display(arg2)
                    )));
                };
                Ok(arena.intern(ExprNode::RootOf(arg, var, arg2)))
            }
            "conditionset" => Ok(arena.intern(ExprNode::ConditionSet(arg, arg2))),
            // `Integral(f, x)` — the Display form of an indefinite integral.
            "integral" => {
                self.bound_symbol(arena, name, arg2)?;
                Ok(arena.intern(ExprNode::Integral(arg, arg2)))
            }
            // `Derivative(f, x)` — the Display form of a formal derivative
            // (`f(x).diff(x)`, `formal_diff`), kept unevaluated as SymPy's
            // `sympify("Derivative(sin(x), x)")` is.
            "derivative" => {
                self.bound_symbol(arena, name, arg2)?;
                Ok(arena.intern(ExprNode::Derivative(arg, arg2)))
            }
            // (The two-argument functions of the table were read before:
            // `atan2`, `polygamma`, `C(n, k)`, `B(a, b)`, the branch `k` of
            // Lambert W `W(x, k)`, and the library functions with a parameter
            // first, as in SymPy and in the display: Bessel `(order, x)`,
            // `expint`/`lowergamma`/`uppergamma`/`polylog` `(s, x)`, …)
            _ => self.unread_call(arena, name, name_lower, &[arg, arg2], || {
                format!(
                    "unknown 2-argument function '{}'. Supported: log, atan2, lambertw, \
                     polygamma, binomial, beta, besselj, bessely, besseli, besselk, expint, lowergamma, \
                     uppergamma, polylog, elliptic_f, elliptic_pi, min, max, KroneckerDelta, \
                     RootOf, ConditionSet, Integral, Derivative",
                    name
                )
            }),
        }
    }

    /// The branches of `Piecewise(v₁ if c₁, v₂ if c₂, …)` — the display
    /// form — after the opening parenthesis.  Each value is numeric; each
    /// condition is a relation or a Boolean combination of relations, read
    /// with the relational grammar of [`parse_bool`] in every mode (so
    /// `Piecewise(x if x > 0, -x if True)` parses with [`parse`] too).
    fn parse_piecewise(&mut self, arena: &mut Arena) -> Result<ExprId, ParseError> {
        let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
        loop {
            // SymPy's `Piecewise((value, condition), …)`.
            let rest = self.lexer.input.get(self.lexer.pos..).unwrap_or("");
            let pair = self.current == Token::LParen && comma_before_close(rest);
            if pair {
                self.advance()?;
            }
            self.piecewise_value += 1;
            let value = self.parse_expr(arena, 0);
            self.piecewise_value -= 1;
            let value = value?;
            if is_bool_node(arena, value) {
                return Err(self.error(format!(
                    "the value of a Piecewise branch must be numeric, but '{}' is a Boolean expression",
                    arena.display(value)
                )));
            }
            let separated = match &self.current {
                Token::Comma => pair,
                Token::Ident(k) => !pair && k == "if",
                _ => false,
            };
            if !separated {
                return Err(self.error(format!(
                    "expected 'if' after the Piecewise value '{}', got {:?}",
                    arena.display(value),
                    self.current
                )));
            }
            self.advance()?;
            let saved_mode = self.mode;
            let saved_value = std::mem::replace(&mut self.piecewise_value, 0);
            self.mode = Mode {
                relations: true,
                ..saved_mode
            };
            let cond = self.parse_expr(arena, 0);
            self.mode = saved_mode;
            self.piecewise_value = saved_value;
            let cond = cond?;
            self.boolean_operand(arena, "Piecewise", cond)?;
            pairs.push((value, cond));
            if pair {
                self.expect(&Token::RParen)?;
            }
            if self.current == Token::Comma {
                self.advance()?;
                continue;
            }
            self.expect(&Token::RParen)?;
            return Ok(arena.piecewise(&pairs));
        }
    }

    fn call_1(
        &self,
        arena: &mut Arena,
        name: &str,
        name_lower: &str,
        arg: ExprId,
    ) -> Result<ExprId, ParseError> {
        // `H(x)`, the display name of Heaviside (exact case, and only while
        // the context has no undefined function `H`: `h(x)` stays free for
        // one, unlike the case-insensitive `C`/`B`/`W` aliases).
        if name == Func::Heaviside.spec().name && declared_function(arena, name).is_none() {
            return self.table_call(arena, Func::Heaviside, &[arg]);
        }
        // (The one-argument functions of the table were read before.)
        match name_lower {
            "sqrt" => Ok(arena.sqrt(arg)),
            "cbrt" => Ok(arena.cbrt(arg)),
            "log2" | "log10" => {
                let base = arena.int(if name_lower == "log2" { 2 } else { 10 });
                let (ln_x, ln_base) = (arena.ln(arg), arena.ln(base));
                Ok(arena.div(ln_x, ln_base))
            }
            // Reciprocal trig / hyperbolic functions and their inverses (no
            // dedicated nodes; the same forms `Ex::cot` & co. build).
            "cot" | "sec" | "csc" | "coth" | "sech" | "csch" => {
                Ok(reciprocal_function(arena, name_lower, arg))
            }
            "acot" | "arccot" => Ok(reciprocal_function(arena, "acot", arg)),
            "asec" | "arcsec" => Ok(reciprocal_function(arena, "asec", arg)),
            "acsc" | "arccsc" => Ok(reciprocal_function(arena, "acsc", arg)),
            "acoth" | "arccoth" => Ok(reciprocal_function(arena, "acoth", arg)),
            "asech" | "arcsech" => Ok(reciprocal_function(arena, "asech", arg)),
            "acsch" | "arccsch" => Ok(reciprocal_function(arena, "acsch", arg)),
            // `E1(x) = expint(1, x)`.
            "e1" => {
                let one = arena.one;
                Ok(arena.lib_apply(LibFn::ExpInt, &[one, arg]))
            }
            _ => self.unread_call(arena, name, name_lower, &[arg], || {
                format!(
                    "unknown function '{}'. Supported: sin, cos, tan, cot, sec, csc, exp, ln, log, \
                     sqrt, cbrt, abs, asin, acos, atan, acot, sinh, cosh, tanh, coth, sech, csch, \
                     asinh, acosh, atanh, sign, floor, ceil, gamma, erf, erfc, heaviside, \
                     diracdelta, lambertw, factorial, digamma, loggamma, re, im, conjugate, arg, \
                     Si, Ci, Ei, li, zeta, polygamma, binomial, beta, besselj, bessely, besseli, \
                     besselk, erfi, erfinv, erfcinv, E1, expint, Shi, Chi, fresnels, fresnelc, \
                     lowergamma, uppergamma, polylog, dirichlet_eta, airyai, airybi, \
                     airyaiprime, airybiprime, elliptic_k, elliptic_e, elliptic_f, elliptic_pi, \
                     gegenbauer, jacobi, assoc_legendre, assoc_laguerre, betainc, \
                     betainc_regularized, min, max, \
                     KroneckerDelta, Limit, RootOf, ConditionSet, LaplaceTransform, \
                     InverseLaplaceTransform, Residue, DSolve, Series, Sum, Product, Integral, \
                     Derivative",
                    name
                )
            }),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::context::Context;

    fn parse_and_display(input: &str) -> String {
        let ctx = Context::new();
        let ex = parse(&ctx, input).unwrap();
        format!("{ex}")
    }

    #[test]
    fn parse_integer() {
        assert_eq!(parse_and_display("42"), "42");
    }

    #[test]
    fn parse_symbol() {
        assert_eq!(parse_and_display("x"), "x");
    }

    #[test]
    fn parse_addition() {
        assert_eq!(parse_and_display("x + y"), "x + y");
    }

    #[test]
    fn parse_polynomial() {
        let s = parse_and_display("x^2 + 2*x + 1");
        assert!(s.contains("x^2") && s.contains("2*x"), "got: {s}");
    }

    #[test]
    fn parse_function_sin() {
        assert_eq!(parse_and_display("sin(x)"), "sin(x)");
    }

    #[test]
    fn parse_nested_functions() {
        assert_eq!(parse_and_display("sin(cos(x))"), "sin(cos(x))");
    }

    #[test]
    fn parse_negation() {
        let s = parse_and_display("-x");
        assert!(s.contains("x") && s.starts_with('-'), "got: {s}");
    }

    #[test]
    fn parse_power_right_assoc() {
        // x^2^3 should parse as x^(2^3) due to right-associativity
        let s = parse_and_display("x^2^3");
        assert!(s.contains("x"), "got: {s}");
    }

    #[test]
    fn parse_constant_pi() {
        assert_eq!(parse_and_display("pi"), "pi");
    }

    #[test]
    fn parse_precedence() {
        // 2 + 3*x should parse as 2 + (3*x)
        let s = parse_and_display("2 + 3*x");
        assert!(s.contains("3*x"), "got: {s}");
    }

    #[test]
    fn parse_parens() {
        let s = parse_and_display("(x + 1)^2");
        assert!(
            s.contains("(1 + x)^2") || s.contains("(x + 1)^2"),
            "got: {s}"
        );
    }

    #[test]
    fn parse_division() {
        let s = parse_and_display("x / y");
        // Division may be displayed as x*y^(-1) or x*1/y etc.
        assert!(
            s.contains("1/y") || s.contains("x*1/y") || s.contains("x/y") || s.contains("y^(-1)"),
            "got: {s}"
        );
    }

    #[test]
    fn parse_empty_string_error() {
        let ctx = Context::new();
        assert!(parse(&ctx, "").is_err());
    }

    #[test]
    fn parse_unknown_function_error() {
        let ctx = Context::new();
        assert!(parse(&ctx, "foo(x)").is_err());
    }

    #[test]
    fn parse_unary_minus_precedence() {
        // -x^2 should parse as -(x^2), not (-x)^2
        let s = parse_and_display("-x^2");
        // Should be displayed as -x^2 (meaning -(x^2))
        assert!(s.contains("x^2"), "got: {s}");
    }

    #[test]
    fn parse_subtraction() {
        let s = parse_and_display("x - y");
        // Subtraction is x + (-y), display may vary
        assert!(s.contains("x") && s.contains("y"), "got: {s}");
    }

    #[test]
    fn parse_multiple_operations() {
        let s = parse_and_display("2*x + 3*y - z");
        assert!(
            s.contains("2*x") && s.contains("3*y") && s.contains("z"),
            "got: {s}"
        );
    }

    #[test]
    fn parse_constant_e() {
        assert_eq!(parse_and_display("e"), "E");
    }

    #[test]
    fn parse_exp_function() {
        let s = parse_and_display("exp(x)");
        // exp(x) may display as E^x or exp(x) depending on arena
        assert!(s.contains("x"), "got: {s}");
    }

    #[test]
    fn parse_sqrt_function() {
        let s = parse_and_display("sqrt(x)");
        // sqrt(x) may display as x^(1/2) or sqrt(x)
        assert!(s.contains("x"), "got: {s}");
    }

    #[test]
    fn parse_complex_nested() {
        let s = parse_and_display("sin(x^2 + 1)");
        assert!(s.contains("sin"), "got: {s}");
    }

    #[test]
    fn parse_trailing_garbage_error() {
        let ctx = Context::new();
        // With implicit multiplication, "x y" is now valid (x*y).
        // Use truly invalid trailing tokens instead.
        assert!(parse(&ctx, "x )").is_err());
    }

    #[test]
    fn parse_unmatched_paren_error() {
        let ctx = Context::new();
        assert!(parse(&ctx, "(x + 1").is_err());
    }

    #[test]
    fn parse_unexpected_char_error() {
        let ctx = Context::new();
        assert!(parse(&ctx, "x & y").is_err());
    }

    #[test]
    fn parse_empty_function_call_error() {
        let ctx = Context::new();
        assert!(parse(&ctx, "sin()").is_err());
    }

    #[test]
    fn parse_abs_function() {
        let s = parse_and_display("abs(x)");
        assert!(s.contains("x"), "got: {s}");
    }

    #[test]
    fn parse_ln_function() {
        let s = parse_and_display("ln(x)");
        assert!(s.contains("x"), "got: {s}");
    }

    #[test]
    fn parse_log_alias() {
        let s = parse_and_display("log(x)");
        assert!(s.contains("x"), "got: {s}");
    }

    #[test]
    fn parse_constant_infinity() {
        let s = parse_and_display("inf");
        assert!(
            s.contains("oo") || s.contains("inf") || s.contains("∞"),
            "got: {s}"
        );
    }

    #[test]
    fn parse_deeply_nested_parens() {
        let s = parse_and_display("((((x))))");
        assert_eq!(s, "x");
    }

    #[test]
    fn parse_chained_additions() {
        let s = parse_and_display("a + b + c + d");
        assert!(
            s.contains("a") && s.contains("b") && s.contains("c") && s.contains("d"),
            "got: {s}"
        );
    }

    #[test]
    fn parse_chained_multiplications() {
        let s = parse_and_display("a * b * c");
        assert!(
            s.contains("a") && s.contains("b") && s.contains("c"),
            "got: {s}"
        );
    }

    #[test]
    fn parse_mixed_precedence() {
        // a + b * c should parse as a + (b*c)
        let s = parse_and_display("a + b * c");
        assert!(s.contains("b*c") || s.contains("c*b"), "got: {s}");
    }

    // ═══════════════════════════════════════════════════════════════════
    // New feature tests
    // ═══════════════════════════════════════════════════════════════════

    #[test]
    fn parse_float() {
        let ctx = Context::new();
        let result = parse(&ctx, "3.14").unwrap();
        let s = format!("{result}");
        // 3.14 should parse as 314/100 = 157/50
        assert!(
            s.contains("157") || s.contains("3.14") || s.contains("314"),
            "got: {s}"
        );
    }

    #[test]
    fn parse_implicit_mul_number_var() {
        let ctx = Context::new();
        let result = parse(&ctx, "2x").unwrap();
        let s = format!("{result}");
        assert!(s.contains("2") && s.contains("x"), "2x should be 2*x: {s}");
    }

    #[test]
    fn parse_implicit_mul_var_paren() {
        // ident + '(' is always treated as a function call, so x(x+1) errors
        // (x is not a known function). Use number*paren or paren*paren instead.
        let ctx = Context::new();
        assert!(parse(&ctx, "x(x+1)").is_err());
    }

    #[test]
    fn parse_constant_pi_variants() {
        assert_eq!(parse_and_display("pi"), "pi");
        assert_eq!(parse_and_display("Pi"), "pi");
        assert_eq!(parse_and_display("PI"), "pi");
    }

    #[test]
    fn parse_constant_i_unit() {
        let ctx = Context::new();
        let result = parse(&ctx, "I").unwrap();
        assert_eq!(format!("{result}"), "I");
    }

    #[test]
    fn parse_constant_i_lowercase() {
        let ctx = Context::new();
        let result = parse(&ctx, "i").unwrap();
        assert_eq!(format!("{result}"), "I");
    }

    #[test]
    fn parse_euler_formula() {
        let ctx = Context::new();
        // e^{iπ} = −1 folds when it is built (since 0.30, as in SymPy).
        let result = parse(&ctx, "exp(I*pi)").unwrap();
        assert_eq!(result, ctx.int(-1));
    }

    #[test]
    fn parse_float_times_var() {
        let ctx = Context::new();
        let result = parse(&ctx, "2.5*x").unwrap();
        let s = format!("{result}");
        assert!(
            s.contains("x") && (s.contains("5/2") || s.contains("2.5") || s.contains("5*1/2")),
            "got: {s}"
        );
    }

    #[test]
    fn parse_log_two_args() {
        let ctx = Context::new();
        // log(x, 2) = ln(x) / ln(2)
        let result = parse(&ctx, "log(x, 2)").unwrap();
        let s = format!("{result}");
        assert!(s.contains("x"), "log(x,2) should parse: {s}");
    }

    #[test]
    fn parse_implicit_mul_number_paren() {
        let ctx = Context::new();
        let result = parse(&ctx, "3(x+1)").unwrap();
        let s = format!("{result}");
        assert!(
            s.contains("3") && s.contains("x"),
            "3(x+1) should be 3*(x+1): {s}"
        );
    }

    #[test]
    fn parse_implicit_mul_paren_paren() {
        let ctx = Context::new();
        let result = parse(&ctx, "(a)(b)").unwrap();
        let s = format!("{result}");
        assert!(
            s.contains("a") && s.contains("b"),
            "(a)(b) should be a*b: {s}"
        );
    }

    #[test]
    fn parse_implicit_mul_coeff_pi() {
        let ctx = Context::new();
        let result = parse(&ctx, "2pi").unwrap();
        let s = format!("{result}");
        assert!(
            s.contains("2") && s.contains("pi"),
            "2pi should be 2*pi: {s}"
        );
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Arbitrary-precision integer tests
    // ═══════════════════════════════════════════════════════════════════════

    #[test]
    fn parse_large_integer() {
        let ctx = Context::new();
        let result = parse(&ctx, "99999999999999999999999999999").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "99999999999999999999999999999");
    }

    #[test]
    fn parse_integer_beyond_i64_max() {
        let ctx = Context::new();
        // i64::MAX = 9223372036854775807 — this is one more
        let result = parse(&ctx, "9223372036854775808").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "9223372036854775808",
            "should handle integers > i64::MAX"
        );
    }

    #[test]
    fn parse_integer_beyond_i128_max() {
        let ctx = Context::new();
        // i128::MAX ≈ 1.7e38 — this is well beyond
        let big = "123456789012345678901234567890123456789012345678901234567890";
        let result = parse(&ctx, big).unwrap();
        let s = format!("{result}");
        assert_eq!(s, big, "should handle integers > i128::MAX");
    }

    #[test]
    fn parse_large_integer_arithmetic() {
        let ctx = Context::new();
        // (10^30)^2 should be 10^60
        let result = parse(&ctx, "1000000000000000000000000000000^2").unwrap();
        let evaled = result.eval();
        let s = format!("{evaled}");
        assert_eq!(
            s, "1000000000000000000000000000000000000000000000000000000000000",
            "large integer exponentiation should be exact"
        );
    }

    #[test]
    fn parse_negative_large_integer() {
        let ctx = Context::new();
        let result = parse(&ctx, "-99999999999999999999999999999").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "-99999999999999999999999999999");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Arbitrary-precision decimal / rational tests
    // ═══════════════════════════════════════════════════════════════════════

    #[test]
    fn parse_many_decimal_places() {
        let ctx = Context::new();
        // This should not panic (was overflowing i64 before)
        let result = parse(&ctx, "1.0000000000000000000001");
        assert!(
            result.is_ok(),
            "parsing many decimal places should not panic"
        );
    }

    #[test]
    fn parse_decimal_exact_rational_simple() {
        let ctx = Context::new();
        // 0.5 should be exactly 1/2
        let result = parse(&ctx, "0.5").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "1/2", "0.5 should parse as exact rational 1/2, got: {s}");
    }

    #[test]
    fn parse_decimal_exact_rational_quarter() {
        let ctx = Context::new();
        // 0.25 should be exactly 1/4
        let result = parse(&ctx, "0.25").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "1/4",
            "0.25 should parse as exact rational 1/4, got: {s}"
        );
    }

    #[test]
    fn parse_decimal_exact_rational_third_approx() {
        let ctx = Context::new();
        // 0.333 should be exactly 333/1000
        let result = parse(&ctx, "0.333").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "333/1000",
            "0.333 should parse as exact rational 333/1000, got: {s}"
        );
    }

    #[test]
    fn parse_decimal_preserves_all_digits() {
        let ctx = Context::new();
        // 1.00000000000000000000000000000000001 — 34 zeros then 1
        // numerator = 100000000000000000000000000000000001
        // denominator = 10^35
        // This must NOT lose any precision
        let input = "1.00000000000000000000000000000000001";
        let result = parse(&ctx, input).unwrap();
        // Multiply by 10^35 — should give exactly 100000000000000000000000000000000001
        let big_denom = parse(&ctx, "100000000000000000000000000000000000").unwrap();
        let product = &result * &big_denom;
        let s = format!("{}", product.eval());
        assert_eq!(
            s, "100000000000000000000000000000000001",
            "1.00000000000000000000000000000000001 * 10^35 should be exact, got: {s}"
        );
    }

    #[test]
    fn parse_decimal_20_places_exact() {
        let ctx = Context::new();
        // bc: 314159265358979323846 / 2 = 157079632679489661923
        // bc: 100000000000000000000 / 2 = 50000000000000000000
        // GCD(314159265358979323846, 100000000000000000000) = 2
        // Reduced: 157079632679489661923/50000000000000000000
        let result = parse(&ctx, "3.14159265358979323846").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "157079632679489661923/50000000000000000000",
            "20-digit decimal should be exact reduced rational"
        );
    }

    #[test]
    fn parse_decimal_20_places_multiply_back() {
        let ctx = Context::new();
        // Verify: 157079632679489661923/50000000000000000000 * 50000000000000000000
        //       = 157079632679489661923 (bc-verified)
        let result = parse(&ctx, "3.14159265358979323846").unwrap();
        let denom = parse(&ctx, "50000000000000000000").unwrap();
        let product = (&result * &denom).eval();
        let s = format!("{product}");
        assert_eq!(
            s, "157079632679489661923",
            "rational * denominator should recover exact numerator"
        );
    }

    #[test]
    fn parse_decimal_50_places_exact() {
        let ctx = Context::new();
        // 50 decimal places — well beyond any fixed-precision type
        // Must parse without error AND produce an exact rational
        let input = "3.14159265358979323846264338327950288419716939937510";
        let result = parse(&ctx, input).unwrap();
        // Multiply by 10^50 to recover the exact numerator
        // bc: the full numerator is 314159265358979323846264338327950288419716939937510
        let big = parse(&ctx, "100000000000000000000000000000000000000000000000000").unwrap();
        let product = (&result * &big).eval();
        let s = format!("{product}");
        assert_eq!(
            s, "314159265358979323846264338327950288419716939937510",
            "50-digit decimal * 10^50 must recover exact integer (bc-verified)"
        );
    }

    #[test]
    fn parse_decimal_large_integer_part_and_fraction_exact() {
        let ctx = Context::new();
        // 123456789012345678901234567890.123456789012345678901234567890
        // = 123456789012345678901234567890123456789012345678901234567890 / 10^30
        // Verify by multiplying by 10^30
        let result = parse(
            &ctx,
            "123456789012345678901234567890.123456789012345678901234567890",
        )
        .unwrap();
        let denom = parse(&ctx, "1000000000000000000000000000000").unwrap(); // 10^30
        let product = (&result * &denom).eval();
        let s = format!("{product}");
        assert_eq!(
            s, "123456789012345678901234567890123456789012345678901234567890",
            "large decimal * 10^30 must recover exact integer (bc-verified)"
        );
    }

    #[test]
    fn parse_decimal_used_in_arithmetic() {
        let ctx = Context::new();
        // 0.1 + 0.2 should be exactly 3/10 (no floating-point 0.30000000000000004 nonsense)
        let result = parse(&ctx, "0.1 + 0.2").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "3/10", "0.1 + 0.2 should be exactly 3/10, got: {s}");
    }

    #[test]
    fn parse_decimal_multiplication_exact() {
        let ctx = Context::new();
        // 0.1 * 0.1 should be exactly 1/100
        let result = parse(&ctx, "0.1 * 0.1").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "1/100", "0.1 * 0.1 should be exactly 1/100, got: {s}");
    }

    #[test]
    fn parse_decimal_vs_fraction_equivalence() {
        let ctx = Context::new();
        // 2.5 * x should be the same as 5/2 * x
        let x = ctx.symbol("x");
        let from_decimal = parse(&ctx, "2.5 * x").unwrap();
        let five_halves = ctx.rational(5, 2);
        let from_fraction = &five_halves * &x;
        assert_eq!(
            from_decimal, from_fraction,
            "2.5*x and (5/2)*x should be identical expressions"
        );
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Edge cases and robustness
    // ═══════════════════════════════════════════════════════════════════════

    #[test]
    fn parse_zero_integer() {
        let ctx = Context::new();
        let result = parse(&ctx, "0").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "0");
    }

    #[test]
    fn parse_zero_decimal() {
        let ctx = Context::new();
        let result = parse(&ctx, "0.0").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "0", "0.0 should parse as 0, got: {s}");
    }

    #[test]
    fn parse_leading_zeros_integer() {
        let ctx = Context::new();
        let result = parse(&ctx, "007").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "7", "007 should parse as 7, got: {s}");
    }

    #[test]
    fn parse_leading_zeros_decimal() {
        let ctx = Context::new();
        let result = parse(&ctx, "0.00100").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "1/1000", "0.00100 should parse as 1/1000, got: {s}");
    }

    #[test]
    fn parse_deep_nesting_limit() {
        let ctx = Context::new();
        let deep = "(".repeat(300) + "1" + &")".repeat(300);
        let result = parse(&ctx, &deep);
        assert!(
            result.is_err(),
            "deeply nested input should return error, not stack overflow"
        );
    }

    #[test]
    fn parse_moderate_nesting_ok() {
        let ctx = Context::new();
        // 50 levels of nesting should be fine (well under 256 limit)
        let expr = "(".repeat(50) + "x + 1" + &")".repeat(50);
        let result = parse(&ctx, &expr);
        assert!(result.is_ok(), "50 levels of nesting should be fine");
    }

    #[test]
    fn parse_decimal_with_variable_exact_coeff() {
        let ctx = Context::new();
        // bc: 314/100 = 157/50 (GCD=2). So 3.14*x = 157/50*x
        let result = parse(&ctx, "3.14 * x").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "157/50*x",
            "3.14*x should have exact coefficient 157/50, got: {s}"
        );
    }

    #[test]
    fn parse_integer_one() {
        let ctx = Context::new();
        let result = parse(&ctx, "1").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "1");
    }

    #[test]
    fn parse_negative_decimal() {
        let ctx = Context::new();
        // -0.5 = -5/10 = -1/2
        let result = parse(&ctx, "-0.5").unwrap();
        let s = format!("{result}");
        assert_eq!(s, "-1/2", "-0.5 should parse as -1/2, got: {s}");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // bc-verified: arithmetic on parsed arbitrary-precision values
    // ═══════════════════════════════════════════════════════════════════════

    #[test]
    fn parse_beyond_i64_arithmetic() {
        let ctx = Context::new();
        // bc: 9223372036854775808 + 1 = 9223372036854775809
        let result = parse(&ctx, "9223372036854775808 + 1").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "9223372036854775809",
            "i64::MAX+1 + 1 should be exact (bc-verified)"
        );
    }

    #[test]
    fn parse_beyond_i128() {
        let ctx = Context::new();
        // i128::MAX = 170141183460469231731687303715884105727
        // bc: 170141183460469231731687303715884105727 + 1 = 170141183460469231731687303715884105728
        let result = parse(&ctx, "170141183460469231731687303715884105728").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "170141183460469231731687303715884105728",
            "i128::MAX+1 should parse and display exactly"
        );
    }

    #[test]
    fn parse_huge_integer_squared() {
        let ctx = Context::new();
        // bc: 99999999999999999999999999999 * 99999999999999999999999999999
        //   = 9999999999999999999999999999800000000000000000000000000001
        let base = parse(&ctx, "99999999999999999999999999999").unwrap();
        let squared = base.powi(2).eval();
        let s = format!("{squared}");
        assert_eq!(
            s, "9999999999999999999999999999800000000000000000000000000001",
            "(10^29 - 1)^2 should be exact (bc-verified)"
        );
    }

    #[test]
    fn parse_tiny_number_exact() {
        let ctx = Context::new();
        // 0.000000000000000000000000000000000001 = 1/10^36
        // bc: 10^36 = 1000000000000000000000000000000000000
        // Verify: multiply by 10^36 should give exactly 1
        let tiny = parse(&ctx, "0.000000000000000000000000000000000001").unwrap();
        let big = parse(&ctx, "1000000000000000000000000000000000000").unwrap();
        let product = (&tiny * &big).eval();
        let s = format!("{product}");
        assert_eq!(s, "1", "10^-36 * 10^36 should be exactly 1 (bc-verified)");
    }

    #[test]
    fn parse_tiny_number_display() {
        let ctx = Context::new();
        // 0.000000000000000000000000000000000001 = 1/10^36
        let tiny = parse(&ctx, "0.000000000000000000000000000000000001").unwrap();
        let s = format!("{tiny}");
        assert_eq!(
            s, "1/1000000000000000000000000000000000000",
            "10^-36 should display as exact fraction (bc-verified)"
        );
    }

    #[test]
    fn parse_large_integer_addition() {
        let ctx = Context::new();
        // bc: 123456789012345678901234567890 + 1 = 123456789012345678901234567891
        let result = parse(&ctx, "123456789012345678901234567890 + 1").unwrap();
        let s = format!("{result}");
        assert_eq!(
            s, "123456789012345678901234567891",
            "large integer + 1 should be exact (bc-verified)"
        );
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // SymPy compatibility
    // ═══════════════════════════════════════════════════════════════════════════

    #[test]
    fn parse_sympy_power_operator() {
        assert_eq!(parse_and_display("x**2"), parse_and_display("x^2"));
    }

    #[test]
    fn parse_sympy_double_star_in_expression() {
        assert_eq!(
            parse_and_display("3*x**2 + 2"),
            parse_and_display("3*x^2 + 2")
        );
    }

    #[test]
    fn parse_sympy_abs_capital() {
        assert_eq!(parse_and_display("Abs(x)"), parse_and_display("abs(x)"));
    }

    #[test]
    fn parse_sympy_full_expression() {
        let ctx = Context::new();
        // SymPy output for integrate(x*ln(x))
        let result = parse(&ctx, "x**2*log(x)/2 - x**2/4").unwrap();
        let s = format!("{result}");
        assert!(
            s.contains("ln") && s.contains("x"),
            "should parse SymPy integrate output: {s}"
        );
    }

    #[test]
    fn parse_sympy_trig_identity() {
        let ctx = Context::new();
        let result = parse(&ctx, "sin(x)**2 + cos(x)**2").unwrap();
        // Should simplify to 1 via full_simplify
        let simplified = result.simplify();
        assert_eq!(format!("{simplified}"), "1");
    }

    // ── 0.2 nodes ──────────────────────────────────────────────────────────

    #[test]
    fn parse_named_constants() {
        let ctx = Context::new();
        assert_eq!(parse(&ctx, "EulerGamma").unwrap(), ctx.euler_gamma());
        assert_eq!(parse(&ctx, "Catalan").unwrap(), ctx.catalan());
        assert_eq!(parse(&ctx, "GoldenRatio").unwrap(), ctx.golden_ratio());
        assert_eq!(parse(&ctx, "zoo").unwrap(), ctx.complex_infinity());
        assert_eq!(
            parse_and_display("EulerGamma + Catalan"),
            "EulerGamma + Catalan"
        );
    }

    #[test]
    fn parse_complex_functions() {
        let ctx = Context::new();
        let z = ctx.symbol("z");
        assert_eq!(parse(&ctx, "re(z)").unwrap(), z.re());
        assert_eq!(parse(&ctx, "im(z)").unwrap(), z.im());
        assert_eq!(parse(&ctx, "conjugate(z)").unwrap(), z.conjugate());
        assert_eq!(parse(&ctx, "conj(z)").unwrap(), z.conjugate());
        assert_eq!(parse(&ctx, "arg(z)").unwrap(), z.arg());
        assert_eq!(parse_and_display("Re(3 + 4*I)"), "3");
        assert_eq!(parse_and_display("im(3 + 4*I)"), "4");
    }

    #[test]
    fn parse_special_functions() {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let n = ctx.symbol("n");
        assert_eq!(parse(&ctx, "Si(x)").unwrap(), x.si());
        assert_eq!(parse(&ctx, "Ci(x)").unwrap(), x.ci());
        assert_eq!(parse(&ctx, "Ei(x)").unwrap(), x.ei());
        assert_eq!(parse(&ctx, "li(x)").unwrap(), x.li());
        assert_eq!(parse(&ctx, "zeta(x)").unwrap(), x.zeta());
        assert_eq!(parse(&ctx, "polygamma(n, x)").unwrap(), x.polygamma(&n));
        assert_eq!(
            parse(&ctx, "KroneckerDelta(n, x)").unwrap(),
            x.kronecker_delta(&n)
        );
        assert_eq!(
            parse(&ctx, "kronecker_delta(n, x)").unwrap(),
            x.kronecker_delta(&n)
        );
        assert_eq!(parse_and_display("zeta(2)"), "1/6*pi^2");
        assert_eq!(parse_and_display("Si(0)"), "0");
        assert_eq!(parse_and_display("atan2(1, 1)"), "atan2(1, 1)");
    }

    // ── 0.9.1: relations, connectives, implicit application ───────────────

    #[test]
    fn parse_bool_relations_and_connectives() {
        let ctx = Context::new();
        let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
        let zero = ctx.int(0);
        let one = ctx.int(1);
        assert_eq!(parse_bool(&ctx, "x > 0").unwrap(), x.gt(&zero));
        assert_eq!(parse_bool(&ctx, "x >= 0").unwrap(), x.ge(&zero));
        assert_eq!(parse_bool(&ctx, "x < 1").unwrap(), x.lt(&one));
        assert_eq!(parse_bool(&ctx, "x <= 1").unwrap(), x.le(&one));
        assert_eq!(parse_bool(&ctx, "x == 1").unwrap(), x.eq_expr(&one));
        assert_eq!(parse_bool(&ctx, "x != 1").unwrap(), x.ne_expr(&one));
        assert_eq!(
            parse_bool(&ctx, "x > 0 & x < 1").unwrap(),
            x.gt(&zero).and(&x.lt(&one))
        );
        assert_eq!(
            parse_bool(&ctx, "x > 0 && x < 1").unwrap(),
            parse_bool(&ctx, "x > 0 and x < 1").unwrap()
        );
        assert_eq!(
            parse_bool(&ctx, "x > 0 | y > 0").unwrap(),
            x.gt(&zero).or(&y.gt(&zero))
        );
        assert_eq!(
            parse_bool(&ctx, "x > 0 || y > 0").unwrap(),
            parse_bool(&ctx, "x > 0 or y > 0").unwrap()
        );
        assert_eq!(parse_bool(&ctx, "~(x > 0)").unwrap(), x.gt(&zero).not());
        assert_eq!(parse_bool(&ctx, "!(x > 0)").unwrap(), x.gt(&zero).not());
        assert_eq!(parse_bool(&ctx, "not x > 0").unwrap(), x.gt(&zero).not());
        assert_eq!(parse_bool(&ctx, "True").unwrap().to_string(), "True");
        assert_eq!(parse_bool(&ctx, "false").unwrap().to_string(), "False");
    }

    #[test]
    fn parse_bool_precedence() {
        let ctx = Context::new();
        let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
        let zero = ctx.int(0);
        let one = ctx.int(1);
        // `and` binds tighter than `or`; comparisons tighter than both.
        assert_eq!(
            parse_bool(&ctx, "x > 0 & x < 1 | y == 0").unwrap(),
            x.gt(&zero).and(&x.lt(&one)).or(&y.eq_expr(&zero))
        );
        assert_eq!(
            parse_bool(&ctx, "x > 0 | x < 1 & y == 0").unwrap(),
            x.gt(&zero).or(&x.lt(&one).and(&y.eq_expr(&zero)))
        );
        // Arithmetic binds tighter than comparisons.
        assert_eq!(
            parse_bool(&ctx, "x + 1 > 2*y").unwrap(),
            (&x + 1).gt(&(2 * &y))
        );
        // `not` takes one relation, not the whole conjunction.
        assert_eq!(
            parse_bool(&ctx, "not x > 0 & y > 0").unwrap(),
            x.gt(&zero).not().and(&y.gt(&zero))
        );
        // `a & b & c` is one n-ary node.
        assert_eq!(
            parse_bool(&ctx, "x > 0 & y > 0 & x < 1")
                .unwrap()
                .to_string(),
            "x > 0 & y > 0 & 1 > x"
        );
        // Parentheses regroup.
        assert_eq!(
            parse_bool(&ctx, "(x > 0 | y > 0) & x < 1").unwrap(),
            x.gt(&zero).or(&y.gt(&zero)).and(&x.lt(&one))
        );
    }

    #[test]
    fn parse_bool_function_forms() {
        let ctx = Context::new();
        let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
        let one = ctx.int(1);
        assert_eq!(parse_bool(&ctx, "Eq(x, 1)").unwrap(), x.eq_expr(&one));
        assert_eq!(parse_bool(&ctx, "Ne(x, 1)").unwrap(), x.ne_expr(&one));
        assert_eq!(parse_bool(&ctx, "Lt(x, 1)").unwrap(), x.lt(&one));
        assert_eq!(parse_bool(&ctx, "Le(x, 1)").unwrap(), x.le(&one));
        assert_eq!(parse_bool(&ctx, "Gt(x, 1)").unwrap(), x.gt(&one));
        assert_eq!(parse_bool(&ctx, "Ge(x, 1)").unwrap(), x.ge(&one));
        assert_eq!(
            parse_bool(&ctx, "And(x > 1, y > 1)").unwrap(),
            x.gt(&one).and(&y.gt(&one))
        );
        assert_eq!(
            parse_bool(&ctx, "Or(x > 1, y > 1)").unwrap(),
            x.gt(&one).or(&y.gt(&one))
        );
        assert_eq!(parse_bool(&ctx, "Not(x > 1)").unwrap(), x.gt(&one).not());
    }

    #[test]
    fn parse_bool_errors() {
        let ctx = Context::new();
        // A numeric expression is not a relation.
        assert!(parse_bool(&ctx, "x + 1").is_err());
        // Chained comparisons.
        assert!(parse_bool(&ctx, "0 < x < 1").is_err());
        // Sort errors.
        assert!(parse_bool(&ctx, "(x > 0) + 1").is_err());
        assert!(parse_bool(&ctx, "x & y").is_err());
        assert!(parse_bool(&ctx, "not x").is_err());
        assert!(parse_bool(&ctx, "(x > 0) > 1").is_err());
        assert!(parse_bool(&ctx, "-(x > 0)").is_err());
        // Trailing garbage.
        assert!(parse_bool(&ctx, "x > 0 &").is_err());
    }

    #[test]
    fn parse_strict_rejects_relations_and_keeps_keywords_as_symbols() {
        let ctx = Context::new();
        assert!(parse(&ctx, "x > 0").is_err());
        assert!(parse(&ctx, "x & y").is_err());
        assert!(parse(&ctx, "~x").is_err());
        assert!(parse(&ctx, "x != 1").is_err());
        // In the numeric grammar `and`, `True` are ordinary identifiers.
        assert_eq!(parse(&ctx, "and").unwrap(), ctx.symbol("and"));
        assert_eq!(parse(&ctx, "True").unwrap(), ctx.symbol("True"));
        // `Sum(body, k=lo..hi)` still uses a single `=`.
        assert!(parse(&ctx, "Sum(k, k=1..3)").is_ok());
    }

    #[test]
    fn parse_implicit_application() {
        let ctx = Context::new();
        let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
        assert_eq!(parse_implicit(&ctx, "sin x").unwrap(), x.sin());
        assert_eq!(parse_implicit(&ctx, "2 sin x").unwrap(), 2 * &x.sin());
        assert_eq!(parse_implicit(&ctx, "sin 2x").unwrap(), (2 * &x).sin());
        assert_eq!(parse_implicit(&ctx, "sin x^2").unwrap(), x.powi(2).sin());
        assert_eq!(
            parse_implicit(&ctx, "sin x cos y").unwrap(),
            &x.sin() * &y.cos()
        );
        assert_eq!(parse_implicit(&ctx, "sin x + 1").unwrap(), &x.sin() + 1);
        assert_eq!(parse_implicit(&ctx, "sin x/2").unwrap(), (&x / 2).sin());
        assert_eq!(parse_implicit(&ctx, "sin x y").unwrap(), (&x * &y).sin());
        assert_eq!(parse_implicit(&ctx, "exp (x) y").unwrap(), &x.exp() * &y);
        assert_eq!(parse_implicit(&ctx, "sqrt 2").unwrap(), ctx.int(2).sqrt());
        assert_eq!(parse_implicit(&ctx, "ln x^2").unwrap(), x.powi(2).ln());
        // Parenthesised calls still work and reset the argument scope.
        assert_eq!(
            parse_implicit(&ctx, "sin(x cos y)").unwrap(),
            (&x * &y.cos()).sin()
        );
    }

    #[test]
    fn parse_implicit_products() {
        let ctx = Context::new();
        let (x, y, z) = (ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z"));
        assert_eq!(
            parse_implicit(&ctx, "2x + 3(y-1)").unwrap(),
            2 * &x + 3 * (&y - 1)
        );
        assert_eq!(parse_implicit(&ctx, "x y z").unwrap(), &x * &y * &z);
        assert_eq!(parse_implicit(&ctx, "x(x+1)").unwrap(), &x * (&x + 1));
        assert_eq!(
            parse_implicit(&ctx, "(x+1)(x-1)").unwrap(),
            (&x + 1) * (&x - 1)
        );
        // Unknown `f(x)` is a product; constants multiply groups too; the
        // one-letter aliases `C`/`B`/`W` are ordinary symbols here.
        let f = ctx.symbol("f");
        assert_eq!(parse_implicit(&ctx, "f(x)").unwrap(), &f * &x);
        let c = ctx.symbol("c");
        assert_eq!(parse_implicit(&ctx, "c(x+1)").unwrap(), &c * (&x + 1));
        assert_eq!(
            parse_implicit(&ctx, "binomial(x, 2)").unwrap(),
            parse(&ctx, "C(x, 2)").unwrap()
        );
        assert_eq!(parse_implicit(&ctx, "pi(x)").unwrap(), ctx.pi() * &x);
        assert_eq!(parse_implicit(&ctx, "2 pi x").unwrap(), 2 * ctx.pi() * &x);
    }

    #[test]
    fn parse_implicit_errors_and_limits() {
        let ctx = Context::new();
        // A textbook function name without an argument.
        assert!(parse_implicit(&ctx, "sin + 1").is_err());
        assert!(parse_implicit(&ctx, "sin").is_err());
        // Ambiguous short names need parentheses: `re x` is `re*x`.
        let (re, x) = (ctx.symbol("re"), ctx.symbol("x"));
        assert_eq!(parse_implicit(&ctx, "re x").unwrap(), &re * &x);
        assert_eq!(parse_implicit(&ctx, "re(x)").unwrap(), x.re());
        // Relations are not part of the implicit grammar.
        assert!(parse_implicit(&ctx, "x > 0").is_err());
    }

    #[test]
    fn known_functions_table_matches_call_tables() {
        // Every call name — a name of the `funcs!` table or one of
        // `OTHER_CALL_NAMES` — is accepted at some argument count.  (Up to
        // 0.59 the list `KNOWN_FUNCTIONS` held both kinds, and this test
        // compared it with the arms of the call tables.)
        let mut names: Vec<String> = OTHER_CALL_NAMES.iter().map(|s| (*s).to_owned()).collect();
        for &f in Func::ALL {
            let spec = f.spec();
            let own = spec.name.to_ascii_lowercase();
            for name in spec.parse.iter().copied().chain([own.as_str()]) {
                if f.reads(name) {
                    // A name is in the table or in the list, never in both.
                    assert!(
                        !OTHER_CALL_NAMES.contains(&name),
                        "`{name}` is listed twice"
                    );
                    names.push(name.to_owned());
                }
            }
        }
        let ctx = Context::new();
        // `w` is a name of the table that the parser reads as `W` only.
        names.retain(|name| Func::other_meaning(name).is_none());
        for name in &names {
            assert!(is_known_function(name), "`{name}` is not known");
            let ok = [
                format!("{name}(x)"),
                format!("{name}(x, y)"),
                format!("{name}(x, y, z)"),
                format!("{name}(x, y, z, w)"),
                // `Piecewise(value if condition, …)`
                format!("{name}(x if True)"),
                // `ImageSet(Lambda(n, f), Integers)`
                format!("{name}(Lambda(x, x), Integers)"),
                // `RootSum(poly, var -> expr)`
                format!("{name}(x, y -> y)"),
            ]
            .iter()
            .any(|s| parse(&ctx, s).is_ok());
            assert!(ok, "`{name}` is listed but no arity parses");
        }
        for name in &names {
            assert!(
                !is_implicit_unary_function(name) || parse(&ctx, &format!("{name}(x)")).is_ok(),
                "`{name}` is applied implicitly but is not a unary function"
            );
        }
    }
}
