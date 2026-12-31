//! Proc macros for the symplex symbolic mathematics library.
//!
//! This crate provides these proc macros:
//!
//! - [`expr!`] — build symbolic expressions with natural math syntax.
//! - [`dim!`] — the same syntax for quantities with units.
//! - [`rule!`] — define rewrite rules with pattern/template syntax.
//!
//! This crate should not be used directly.  Instead, depend on `symplex`
//! which re-exports these macros.

#![forbid(unsafe_code)]

mod node_shape;
mod parse;

use parse::{
    BinOp, DimMacroInput, EqMacroInput, ExprMacroInput, MathExpr, MatrixMacroInput, RuleMacroInput,
};
use parse::{KNOWN_FUNCTIONS, is_known_constant, is_known_function};

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use proc_macro2::{Literal, Span};
use quote::{format_ident, quote, quote_spanned};
use syn::Ident;
use syn::spanned::Spanned;

// ═══════════════════════════════════════════════════════════════════════════
// #[derive(NodeShape)] (symplex-internal)
// ═══════════════════════════════════════════════════════════════════════════

/// Generates the shape-dependent methods of symplex's expression node enum
/// (children, child count, rebuilding with new children, remapping ids,
/// the binder tables) from its declaration.  Internal to symplex: see
/// the `node_shape` module of this crate for the field roles and the
/// `#[binder(..)]`, `#[var_slot(..)]` and `#[payload]` attributes.
#[doc(hidden)]
#[proc_macro_derive(NodeShape, attributes(binder, var_slot, payload))]
pub fn derive_node_shape(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    node_shape::derive(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

// ═══════════════════════════════════════════════════════════════════════════
// expr! macro
// ═══════════════════════════════════════════════════════════════════════════

/// Build a symbolic expression using natural math syntax.
///
/// Every identifier is the Rust variable of that name, of type `Ex` (or
/// `&Ex`), whatever the name is.  It is automatically borrowed with `&`.
///
/// # Syntax
///
/// - Operators: `+`, `-`, `*`, `/`, `^` (power)
/// - Functions: `sin(x)`, `cos(x)`, `tan(x)`, `asin(x)`, `acos(x)`, `atan(x)`,
///   `sinh(x)`, `cosh(x)`, `tanh(x)`, `exp(x)`, `ln(x)`, `sqrt(x)`, `abs(x)`
/// - Parentheses for grouping
/// - Integer literals
/// - Unary minus: `-x`
///
/// # Constants
///
/// No name is reserved: `E - I*R` with a voltage `E` and a current `I` is
/// made of those two variables.  A constant is a variable like any other;
/// bind it before the macro:
///
/// ```ignore
/// let pi = ctx.pi();
/// let e = ctx.e();
/// let i = ctx.i_unit();
/// let oo = ctx.infinity();
/// let euler = expr!(ctx, exp(i*pi) + 1);
/// ```
///
/// Without the binding the program does not compile ("cannot find value
/// `pi` in this scope").  Up to symplex 0.61 the names `pi`, `Pi`, `PI`,
/// `E`, `I`, `oo` and `inf` were the constants even where a variable of
/// that name was in scope.  An imported `std::f64::consts::PI` is that
/// `f64`, not the exact π.
///
/// # Rationals
///
/// `1/2`, `3/4`, etc. produce exact rational numbers (not Rust integer division).
///
/// # Multi-argument functions
///
/// - `log(x, base)` → logarithm of x with given base
/// - `diff(f, x)` → formal derivative of f with respect to x (unevaluated)
/// - `factorial(n)` → n!
/// - `binomial(n, k)` or `C(n, k)` → binomial coefficient C(n,k)
///
/// # Examples
///
/// ```ignore
/// use symplex::prelude::*;
/// use symplex::expr;
///
/// let ctx = Context::new();
/// syms!(ctx; x, y);
/// let e = expr!(ctx, x^2 + 2*x + 1);
/// let f = expr!(ctx, sin(x)^2 + cos(x)^2);
/// ```
///
/// # Limitations
///
/// - Implicit multiplication (`2x`) is not supported.  Write `2*x`.
/// - Only the listed built-in functions are recognised.
#[proc_macro]
pub fn expr(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as ExprMacroInput);
    // A purely numeric expression (`2^10`, `-3`, `2 + 3`) must still be an
    // `Ex`, not an `i64`.
    let result = if input.expr.is_numeric_only() {
        generate_expr_as_ex(&input.ctx, &input.expr)
    } else {
        generate_expr(&input.ctx, &input.expr)
    };
    match result {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Generate Rust code for an `expr!` invocation.
///
/// Every identifier is emitted as `(&ident)`.  Integer literals stay
/// as `i64` (the `Ex` operator impls accept them), except that in a
/// binary operation whose operands are *both* numeric-only the left
/// operand is promoted to an `Ex` so that `2^10` or `2 + 3` build an
/// expression instead of `i64` arithmetic (`i64` has no `powi`).
/// `^` becomes `.powi(n)` for integer RHS or `.pow(&rhs)` for expression
/// RHS.  Known function names become method calls.
fn generate_expr(ctx: &Ident, expr: &MathExpr) -> syn::Result<TokenStream2> {
    match expr {
        MathExpr::Int(n, _span) => Ok(quote! { #n }),

        // No reserved names: `E`, `I`, `pi` are the caller's variables.
        MathExpr::Ident(id) => Ok(quote! { (&#id) }),

        MathExpr::Neg(inner) => {
            let inner_code = generate_expr(ctx, inner)?;
            Ok(quote! { (-(#inner_code)) })
        }

        MathExpr::LogicalNot(inner) => {
            let inner_code = generate_expr(ctx, inner)?;
            Ok(quote! { (#inner_code).not() })
        }

        MathExpr::BinOp { op, lhs, rhs, .. } => {
            // `2 ^ 10`, `2 + 3`, `(2*3) - 1`: lift the left operand to an
            // `Ex` so the arithmetic is symbolic (exact `i64` folding would
            // otherwise happen in Rust, or fail to compile for `^`).
            let numeric_binop = lhs.is_numeric_only()
                && rhs.is_numeric_only()
                && matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow
                );
            let gen_lhs = |ctx: &Ident, lhs: &MathExpr| -> syn::Result<TokenStream2> {
                if numeric_binop {
                    generate_expr_as_ex(ctx, lhs)
                } else {
                    generate_expr(ctx, lhs)
                }
            };
            match op {
                BinOp::Pow => {
                    let lhs_code = gen_lhs(ctx, lhs)?;
                    // If RHS is an integer literal, use .powi(n).
                    // If RHS is Neg(Int), use .powi(-n).
                    if let Some(n) = rhs.as_int() {
                        Ok(quote! { (#lhs_code).powi(#n) })
                    } else if let MathExpr::Neg(inner) = rhs.as_ref() {
                        if let Some(n) = inner.as_int() {
                            let neg_n = -n;
                            Ok(quote! { (#lhs_code).powi(#neg_n) })
                        } else {
                            let rhs_code = generate_expr(ctx, rhs)?;
                            Ok(quote! { (#lhs_code).pow(&(#rhs_code)) })
                        }
                    } else {
                        let rhs_code = generate_expr(ctx, rhs)?;
                        Ok(quote! { (#lhs_code).pow(&(#rhs_code)) })
                    }
                }
                BinOp::Div => {
                    if let (Some(p), Some(q)) = (lhs.as_int(), rhs.as_int()) {
                        if q == 0 {
                            return Err(syn::Error::new(
                                Span::call_site(),
                                "division by zero in expr!()",
                            ));
                        }
                        return Ok(quote! { #ctx.rational(#p, #q) });
                    }
                    // Handle -Int / Int → rational(-n, q).
                    // Due to precedence, `-1/2` parses as `Neg(1) / 2`.
                    // Without this, the codegen emits `(-(1)) / (2)` which
                    // is Rust integer division yielding 0.
                    if let MathExpr::Neg(inner_lhs) = lhs.as_ref()
                        && let (Some(p), Some(q)) = (inner_lhs.as_int(), rhs.as_int())
                    {
                        if q == 0 {
                            return Err(syn::Error::new(
                                Span::call_site(),
                                "division by zero in expr!()",
                            ));
                        }
                        let neg_p = -p;
                        return Ok(quote! { #ctx.rational(#neg_p, #q) });
                    }
                    let lhs_code = gen_lhs(ctx, lhs)?;
                    let rhs_code = generate_expr(ctx, rhs)?;
                    Ok(quote! { ((#lhs_code) / (#rhs_code)) })
                }
                BinOp::Gt => {
                    let lhs_code = generate_expr_as_ex(ctx, lhs)?;
                    let rhs_code = generate_expr_as_ex(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).gt(&(#rhs_code)) })
                }
                BinOp::Lt => {
                    let lhs_code = generate_expr_as_ex(ctx, lhs)?;
                    let rhs_code = generate_expr_as_ex(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).lt(&(#rhs_code)) })
                }
                BinOp::Ge => {
                    let lhs_code = generate_expr_as_ex(ctx, lhs)?;
                    let rhs_code = generate_expr_as_ex(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).ge(&(#rhs_code)) })
                }
                BinOp::Le => {
                    let lhs_code = generate_expr_as_ex(ctx, lhs)?;
                    let rhs_code = generate_expr_as_ex(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).le(&(#rhs_code)) })
                }
                BinOp::EqEq => {
                    let lhs_code = generate_expr_as_ex(ctx, lhs)?;
                    let rhs_code = generate_expr_as_ex(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).eq_expr(&(#rhs_code)) })
                }
                BinOp::Ne => {
                    let lhs_code = generate_expr_as_ex(ctx, lhs)?;
                    let rhs_code = generate_expr_as_ex(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).ne_expr(&(#rhs_code)) })
                }
                BinOp::AndAnd => {
                    let lhs_code = generate_expr(ctx, lhs)?;
                    let rhs_code = generate_expr(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).and(&(#rhs_code)) })
                }
                BinOp::OrOr => {
                    let lhs_code = generate_expr(ctx, lhs)?;
                    let rhs_code = generate_expr(ctx, rhs)?;
                    Ok(quote! { (#lhs_code).or(&(#rhs_code)) })
                }
                _ => {
                    let lhs_code = gen_lhs(ctx, lhs)?;
                    let rhs_code = generate_expr(ctx, rhs)?;
                    let op_token = match op {
                        BinOp::Add => quote! { + },
                        BinOp::Sub => quote! { - },
                        BinOp::Mul => quote! { * },
                        _ => unreachable!(),
                    };
                    Ok(quote! { ((#lhs_code) #op_token (#rhs_code)) })
                }
            }
        }

        MathExpr::Func { name, span, args } => {
            // Multi-argument functions
            if name == "log" && args.len() == 2 {
                let arg_code = generate_expr(ctx, &args[0])?;
                // The base must be an Ex; bare integer literals from
                // generate_expr would be i64, so promote them.
                let base_code = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#arg_code).log(&(#base_code)) });
            }

            // diff(f, x) → formal derivative node (unevaluated)
            if name == "diff" && args.len() == 2 {
                let f_code = generate_expr(ctx, &args[0])?;
                let var_code = generate_expr(ctx, &args[1])?;
                return Ok(quote! { (#f_code).formal_diff(&(#var_code)) });
            }

            // factorial(n) → n.factorial()
            if name == "factorial" && args.len() == 1 {
                let arg_code = generate_expr_as_ex(ctx, &args[0])?;
                return Ok(quote! { (#arg_code).factorial() });
            }

            // binomial(n, k) or C(n, k) → n.binomial(&k)
            if (name == "binomial" || name == "C") && args.len() == 2 {
                let n_code = generate_expr_as_ex(ctx, &args[0])?;
                let k_code = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#n_code).binomial(&(#k_code)) });
            }

            // atan2(y, x) → y.atan2(&x)
            if name == "atan2" && args.len() == 2 {
                let y_code = generate_expr_as_ex(ctx, &args[0])?;
                let x_code = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#y_code).atan2(&(#x_code)) });
            }

            // rising_factorial(x, n) → x.rising_factorial(&n)
            if name == "rising_factorial" && args.len() == 2 {
                let x_code = generate_expr_as_ex(ctx, &args[0])?;
                let n_code = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#x_code).rising_factorial(&(#n_code)) });
            }

            // falling_factorial(x, n) → x.falling_factorial(&n)
            if name == "falling_factorial" && args.len() == 2 {
                let x_code = generate_expr_as_ex(ctx, &args[0])?;
                let n_code = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#x_code).falling_factorial(&(#n_code)) });
            }

            // beta(a, b) → a.beta(&b)
            if name == "beta" && args.len() == 2 {
                let a_code = generate_expr_as_ex(ctx, &args[0])?;
                let b_code = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#a_code).beta(&(#b_code)) });
            }

            // min(a, b) → a.min_with(&b)
            if name == "min" && args.len() == 2 {
                let a = generate_expr_as_ex(ctx, &args[0])?;
                let b = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#a).min_with(&(#b)) });
            }

            // max(a, b) → a.max_with(&b)
            if name == "max" && args.len() == 2 {
                let a = generate_expr_as_ex(ctx, &args[0])?;
                let b = generate_expr_as_ex(ctx, &args[1])?;
                return Ok(quote! { (#a).max_with(&(#b)) });
            }

            // 0.9 special functions with parameters, in SymPy's argument
            // order `f(params…, x)`; the `Ex` method lives on `x` and takes
            // the parameters after it: `expint(n, x)` → `x.expint(&n)`.
            // Likewise `betainc(a, b, x1, x2)` → `x2.betainc(&a, &b, &x1)`.
            if let Some((method, nparams)) = match name.as_str() {
                "expint" => Some(("expint", 1)),
                "lowergamma" => Some(("lowergamma", 1)),
                "uppergamma" => Some(("uppergamma", 1)),
                "polylog" => Some(("polylog", 1)),
                "elliptic_f" => Some(("elliptic_f", 1)),
                "elliptic_pi" => Some(("elliptic_pi", 1)),
                "gegenbauer" => Some(("gegenbauer", 2)),
                "assoc_legendre" => Some(("assoc_legendre", 2)),
                "assoc_laguerre" => Some(("assoc_laguerre", 2)),
                "jacobi" => Some(("jacobi", 3)),
                "betainc" => Some(("betainc", 3)),
                "betainc_regularized" => Some(("betainc_regularized", 3)),
                _ => None,
            } {
                if args.len() != nparams + 1 {
                    return Err(syn::Error::new(
                        *span,
                        format!(
                            "{name}() takes exactly {} arguments in expr!()",
                            nparams + 1
                        ),
                    ));
                }
                let x = generate_expr_as_ex(ctx, &args[nparams])?;
                let params = args[..nparams]
                    .iter()
                    .map(|a| generate_expr_as_ex(ctx, a))
                    .collect::<syn::Result<Vec<_>>>()?;
                let method = format_ident!("{method}");
                return Ok(quote! { (#x).#method(#(&(#params)),*) });
            }

            if !is_known_function(name)
                && ![
                    "log",
                    "diff",
                    "factorial",
                    "binomial",
                    "C",
                    "atan2",
                    "rising_factorial",
                    "falling_factorial",
                    "beta",
                    "min",
                    "max",
                    "expint",
                    "lowergamma",
                    "uppergamma",
                    "polylog",
                    "elliptic_f",
                    "elliptic_pi",
                    "gegenbauer",
                    "assoc_legendre",
                    "assoc_laguerre",
                    "jacobi",
                    "betainc",
                    "betainc_regularized",
                ]
                .contains(&name.as_str())
            {
                return Err(syn::Error::new(
                    *span,
                    format!(
                        "unknown function '{}' in expr!(). Supported: {}, log, diff, factorial, binomial, C, atan2, rising_factorial, falling_factorial, beta, min, max",
                        name,
                        KNOWN_FUNCTIONS.join(", ")
                    ),
                ));
            }
            if args.len() != 1 {
                return Err(syn::Error::new(
                    *span,
                    format!("{}() takes exactly 1 argument in expr!()", name),
                ));
            }
            let arg_code = generate_expr_as_ex(ctx, &args[0])?;
            let method = match name.as_str() {
                "sin" => quote! { sin },
                "cos" => quote! { cos },
                "tan" => quote! { tan },
                "asin" => quote! { asin },
                "acos" => quote! { acos },
                "atan" => quote! { atan },
                "sinh" => quote! { sinh },
                "cosh" => quote! { cosh },
                "tanh" => quote! { tanh },
                "asinh" => quote! { asinh },
                "acosh" => quote! { acosh },
                "atanh" => quote! { atanh },
                "exp" => quote! { exp },
                "ln" => quote! { ln },
                "sqrt" => quote! { sqrt },
                "cbrt" => quote! { cbrt },
                "abs" => quote! { abs },
                "sign" => quote! { sign },
                "floor" => quote! { floor },
                "ceiling" => quote! { ceiling },
                // Wave A: reciprocal trig/hyp
                "sec" => quote! { sec },
                "csc" => quote! { csc },
                "cot" => quote! { cot },
                "acot" => quote! { acot },
                "asec" => quote! { asec },
                "acsc" => quote! { acsc },
                "coth" => quote! { coth },
                "sech" => quote! { sech },
                "csch" => quote! { csch },
                "acoth" => quote! { acoth },
                "asech" => quote! { asech },
                "acsch" => quote! { acsch },
                "sinc" => quote! { sinc },
                // Wave O: complex
                "arg" => quote! { arg },
                "conjugate" => quote! { conjugate },
                // Wave R: combinatorial (1-arg)
                "fibonacci" => quote! { fibonacci },
                "lucas" => quote! { lucas },
                "catalan_number" => quote! { catalan_number },
                "bell" => quote! { bell },
                "euler_number" => quote! { euler_number },
                "harmonic" => quote! { harmonic },
                "subfactorial" => quote! { subfactorial },
                "factorial2" => quote! { factorial2 },
                "bernoulli_number" => quote! { bernoulli_number },
                // Wave S: special elementary
                "heaviside" => quote! { heaviside },
                "dirac_delta" => quote! { dirac_delta },
                "lambertw" => quote! { lambertw },
                // Wave J: special functions (1-arg)
                "gamma" => quote! { gamma },
                "log_gamma" => quote! { log_gamma },
                "digamma" => quote! { digamma },
                "erf" => quote! { erf },
                "erfc" => quote! { erfc },
                // 0.9: more special functions (1-arg); the method name is
                // the SymPy name in lower case.
                "erfi" | "erfinv" | "erfcinv" | "e1" | "shi" | "chi" | "fresnels" | "fresnelc"
                | "dirichlet_eta" | "airyai" | "airybi" | "airyaiprime" | "airybiprime"
                | "elliptic_k" | "elliptic_e" => {
                    let m = format_ident!("{}", name.as_str());
                    quote! { #m }
                }
                other => {
                    return Err(syn::Error::new(
                        *span,
                        format!("function '{other}' is not supported in expr!()"),
                    ));
                }
            };
            Ok(quote! { (#arg_code).#method() })
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// dim! macro
// ═══════════════════════════════════════════════════════════════════════════

/// A formula with units, in the notation of mathematics, checked by the
/// compiler.
///
/// ```ignore
/// dim!(ctx, Energy: m * v^2 / 2)      // exact, with a `Context`
/// dim!(Energy: m * v^2 / 2)           // `f64`
/// ```
///
/// It is another way of writing the ordinary operators and methods of
/// [`symplex::quantities`](https://docs.rs/symplex/latest/symplex/quantities/),
/// and has no rules of its own: what they refuse, it refuses, with the same
/// words.  `T: formula` is `T::of(formula)`, and in the formula
///
/// - a name is the variable of that name, borrowed and not moved.  No name is
///   reserved: `pi` and `E` are what you bind to them.  It is a quantity; for
///   `f64` a plain `f64` will do as well.  An exact π is
///   `let pi = Ratio::from_si(ctx.pi());`.
/// - an integer, a decimal and a quotient of the two is one exact number:
///   `1/2` is a half (in Rust it is 0), `9.81` is 981/100.
/// - `x^3`, `x^(-1/2)`, `x^2.5` are powers, whole and half, from −12 to 12.  A
///   pure number may have any power: `re^0.8`, `2^(t / t0)`.
/// - `sqrt`, `abs`, `exp`, `ln`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
///   `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` and `atan2(y, x)` are the
///   methods of these names.
///
/// A 1/s is a choice, here as everywhere: write
/// `AngularVelocity::radians(1 / &t)` or `Frequency::cycles(1 / &t)`.
///
/// # Examples
///
/// ```ignore
/// use symplex::dim;
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// let ctx = Context::new();
/// quantities!(ctx; m: Mass, v: Velocity, g: Acceleration, h: Length);
/// let e = dim!(ctx, Energy: 1/2 * m * v^2 + m * g * h);
///
/// let (m, v) = (2.0 * KILOGRAM, 3.0 * (METER / SECOND));
/// assert_eq!(dim!(Energy: 1/2 * m * v^2), 9.0 * JOULE);
/// ```
#[proc_macro]
pub fn dim(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as DimMacroInput);
    let formula = Formula {
        ctx: input.ctx.as_ref(),
    };
    formula
        .named(&input.output_type, &input.expr)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// A part of a formula, as code.
enum Part {
    /// A number, `p/q`: it stands beside an operator as a plain number does,
    /// so that `2 * w` is an angular velocity if `w` is one.
    Number(i64, i64, Span),
    /// An expression of a type `Quantity<_, _>`: a call.
    Quantity(TokenStream2),
    /// The same with an operator outermost: in parentheses wherever something
    /// stands beside it, and without where nothing does, because the compiler
    /// warns of parentheses that are not needed.
    Operation(TokenStream2, Span),
}

/// The largest whole power, and the largest count of halves, that
/// `Quantity::pow` takes.
const MAX_POWER: i64 = 12;

/// How a formula is translated: with a context for the exact storage, without
/// one for `f64`.
struct Formula<'a> {
    ctx: Option<&'a Ident>,
}

impl Formula<'_> {
    fn named(&self, output: &syn::Type, formula: &MathExpr) -> syn::Result<TokenStream2> {
        let value = match self.part(formula)? {
            Part::Operation(code, _) => code,
            part => self.lifted(part),
        };
        Ok(match self.ctx {
            Some(ctx) => {
                let of = quote_spanned! {output.span()=> <#output>::of };
                // A formula without a number does not use the context.
                let context = quote_spanned! {ctx.span()=>
                    let _: &::symplex::prelude::Context = &#ctx;
                };
                quote! { { #context #of(#value) } }
            }
            None => {
                let of = quote_spanned! {output.span()=>
                    ::symplex::quantities::Quantity::<
                        ::symplex::quantities::__private::formula::KindOf<#output>, f64
                    >::of
                };
                quote! { #of(#value) }
            }
        })
    }

    /// `p/q` as an `Ex` or an `f64`.
    fn number(&self, p: i64, q: i64, span: Span) -> TokenStream2 {
        // The compiler marks an expression from its first to its last token.
        let ctx = self.ctx.map(|ctx| {
            let mut ctx = ctx.clone();
            ctx.set_span(ctx.span().located_at(span));
            ctx
        });
        match (ctx, q) {
            (Some(ctx), 1) => quote_spanned! {span=> #ctx.int(#p) },
            (Some(ctx), _) => quote_spanned! {span=> #ctx.rational(#p, #q) },
            (None, _) => {
                let mut size = Literal::f64_suffixed(nearest_f64(p.unsigned_abs(), q));
                size.set_span(span);
                if p < 0 {
                    quote_spanned! {span=> (-#size) }
                } else {
                    quote! { #size }
                }
            }
        }
    }

    /// The part as an expression of a type `Quantity<_, _>`.
    fn quantity(&self, expr: &MathExpr) -> syn::Result<TokenStream2> {
        let part = self.part(expr)?;
        Ok(self.lifted(part))
    }

    fn lifted(&self, part: Part) -> TokenStream2 {
        match part {
            Part::Quantity(code) => code,
            Part::Operation(code, span) => quote_spanned! {span=> (#code) },
            Part::Number(p, q, span) => {
                let number = self.number(p, q, span);
                quote_spanned! {span=> ::symplex::quantities::Ratio::from_si(#number) }
            }
        }
    }

    fn part(&self, expr: &MathExpr) -> syn::Result<Part> {
        if let Some((p, q)) = literal_number(expr) {
            return Ok(Part::Number(p, q, leading_span(expr)));
        }
        let code = match expr {
            // An integer is a literal number.
            MathExpr::Int(n, span) => return Ok(Part::Number(*n, 1, *span)),
            MathExpr::Ident(id) => {
                let name = match self.ctx {
                    Some(_) => Ident::new("exact_name", id.span()),
                    None => Ident::new("fast_name", id.span()),
                };
                quote_spanned! {id.span()=>
                    ::symplex::quantities::__private::formula::#name(&#id)
                }
            }
            MathExpr::Neg(inner) => {
                let (code, span) = (self.quantity(inner)?, leading_span(inner));
                return Ok(Part::Operation(quote_spanned! {span=> -#code }, span));
            }
            MathExpr::LogicalNot(inner) => return Err(no_condition(leading_span(inner))),
            MathExpr::BinOp { op, span, lhs, rhs } => match op {
                BinOp::Pow => self.power(lhs, rhs, *span)?,
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                    return self.operation(*op, *span, lhs, rhs);
                }
                _ => return Err(no_condition(*span)),
            },
            MathExpr::Func { name, span, args } => self.function(name, *span, args)?,
        };
        Ok(Part::Quantity(code))
    }

    /// `+`, `-`, `*` and `/`: the ordinary operators.
    fn operation(
        &self,
        op: BinOp,
        span: Span,
        lhs: &MathExpr,
        rhs: &MathExpr,
    ) -> syn::Result<Part> {
        let (l, r) = (self.part(lhs)?, self.part(rhs)?);
        if op == BinOp::Div && matches!(r, Part::Number(0, ..)) {
            return Err(syn::Error::new(span, "a division by zero"));
        }
        let scaled = |part: Part, p: i64, q: i64, at: Span| {
            let (code, number) = (self.lifted(part), self.number(p, q, at));
            Part::Quantity(quote_spanned! {span=> #code.scaled(&#number) })
        };
        let (l, r) = match (op, l, r) {
            // Exact numbers that are no integers have no `*` with a quantity.
            (
                BinOp::Mul,
                Part::Number(p, q, at),
                part @ (Part::Quantity(_) | Part::Operation(..)),
            )
            | (BinOp::Mul, part, Part::Number(p, q, at)) => return Ok(scaled(part, p, q, at)),
            (BinOp::Div, part, Part::Number(p, q, at)) if self.ctx.is_some() => {
                return Ok(scaled(part, if p < 0 { -q } else { q }, p.abs(), at));
            }
            (_, l, Part::Number(p, q, at)) => (self.lifted(l), self.number(p, q, at)),
            (_, l, r) => (self.lifted(l), self.lifted(r)),
        };
        let code = match op {
            BinOp::Add => quote_spanned! {span=> #l + #r },
            BinOp::Sub => quote_spanned! {span=> #l - #r },
            BinOp::Mul => quote_spanned! {span=> #l * #r },
            _ => quote_spanned! {span=> #l / #r },
        };
        Ok(Part::Operation(code, span))
    }

    /// `base ^ exponent`.  A half power is the root first and then the whole
    /// power, `(√x)³`, which is right for a negative base too: `√(x³)` has
    /// the other sign there.
    fn power(&self, base: &MathExpr, exponent: &MathExpr, span: Span) -> syn::Result<TokenStream2> {
        let code = self.quantity(base)?;
        if let Some((p, q @ (1 | 2))) = literal_number(exponent)
            && p.abs() <= MAX_POWER
        {
            let mut n = Literal::i8_suffixed(p.unsigned_abs() as i8);
            n.set_span(span);
            let minus = (p < 0).then(|| quote_spanned! {span=> - });
            return Ok(match (p, q) {
                (1, 2) => quote_spanned! {span=> #code.sqrt() },
                (_, 2) => quote_spanned! {span=> #code.sqrt().pow::<{ #minus #n }>() },
                _ => quote_spanned! {span=> #code.pow::<{ #minus #n }>() },
            });
        }
        let exponent = self.quantity(exponent)?;
        Ok(quote_spanned! {span=>
            ::symplex::quantities::__private::formula::power(&#code, &#exponent)
        })
    }

    fn function(&self, name: &str, span: Span, args: &[MathExpr]) -> syn::Result<TokenStream2> {
        match (name, args) {
            (
                "sqrt" | "abs" | "exp" | "ln" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan"
                | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh",
                [x],
            ) => {
                let (x, method) = (self.quantity(x)?, Ident::new(name, span));
                Ok(quote_spanned! {span=> #x.#method() })
            }
            ("atan2", [y, x]) => {
                let (y, x) = (self.quantity(y)?, self.quantity(x)?);
                Ok(quote_spanned! {span=> #y.atan2(&#x) })
            }
            _ => Err(syn::Error::new(
                span,
                format!(
                    "`dim!` has no function `{name}` of {} argument{}: it has sqrt, abs, sin, \
                     cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh, exp and \
                     ln of one, and atan2 of two; compute the value before the formula and bind \
                     it to a name",
                    args.len(),
                    if args.len() == 1 { "" } else { "s" }
                ),
            )),
        }
    }
}

fn no_condition(span: Span) -> syn::Error {
    syn::Error::new(
        span,
        "a formula in `dim!` has a value and is no condition: compare the finished quantities, \
         with `is_less_than` or `equals`",
    )
}

/// The `f64` nearest to `p/q`, as the compiler reads a decimal; `q > 0`.
fn nearest_f64(p: u64, q: i64) -> f64 {
    let q = u128::from(q.unsigned_abs());
    let mut rest = u128::from(p);
    let mut text = format!("{}.", rest / q);
    // The quotient, and the halfway point of two `f64` that is closest to it,
    // differ by more than 10⁻⁵⁵ if they differ: q is below 2⁶³, and the
    // halfway points of numbers from 2⁻⁶³ on are multiples of 2⁻¹¹⁷.
    for _ in 0..60 {
        rest = rest % q * 10;
        text.push_str(&(rest / q).to_string());
    }
    if rest % q != 0 {
        text.push('1');
    }
    text.parse().unwrap_or(f64::NAN)
}

/// The number `p/q` in lowest terms, `q > 0`, of a part of a formula written
/// as an integer or a fraction of integers (`3`, `-2`, `(1/2)`, `(-3/2)`);
/// `parse` has made a fraction of each decimal.  `None` for anything else.
fn literal_number(expr: &MathExpr) -> Option<(i64, i64)> {
    let (p, q) = match expr {
        MathExpr::Int(n, _) => (*n, 1),
        MathExpr::Neg(inner) => {
            let (p, q) = literal_number(inner)?;
            (p.checked_neg()?, q)
        }
        MathExpr::BinOp {
            op: BinOp::Div,
            lhs,
            rhs,
            ..
        } => {
            let (p1, q1) = literal_number(lhs)?;
            let (p2, q2) = literal_number(rhs)?;
            let (p, q) = (p1.checked_mul(q2)?, q1.checked_mul(p2)?);
            if q < 0 {
                (p.checked_neg()?, q.checked_neg()?)
            } else {
                (p, q)
            }
        }
        _ => return None,
    };
    let (mut a, mut b) = (p.unsigned_abs(), q.unsigned_abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let gcd = i64::try_from(a).ok()?;
    // `q == 0` is a division by zero, reported where the quotient is written.
    (q != 0).then(|| (p / gcd, q / gcd))
}

/// The source position of the first token of a formula, for error messages.
fn leading_span(expr: &MathExpr) -> Span {
    let mut e = expr;
    loop {
        e = match e {
            MathExpr::Int(_, span) | MathExpr::Func { span, .. } => return *span,
            MathExpr::Ident(id) => return id.span(),
            MathExpr::BinOp { lhs, .. } => lhs,
            MathExpr::Neg(inner) | MathExpr::LogicalNot(inner) => inner,
        };
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// rule! macro
// ═══════════════════════════════════════════════════════════════════════════

/// Define a rewrite rule with pattern/template syntax.
///
/// # Syntax
///
/// ```ignore
/// rule!(arena, "rule_name", LHS_PATTERN => RHS_TEMPLATE)
/// rule!(arena, "rule_name", LHS_PATTERN => RHS_TEMPLATE if condition_expr)
/// ```
///
/// - `arena` — an expression of type `&mut Arena`.
/// - `"rule_name"` — a string literal used for tracing.
/// - Identifiers ending in `_` are **wilds** (pattern variables):
///   they match any sub-expression and bind it.
/// - Known constants: `pi`, `E`, `I`, `oo`, `nan`, `zoo`.  A rule has no
///   variables besides its wilds, so these names are always the constants
///   (in `expr!`, `eq!` and `matrix!` they are the caller's variables).
/// - Integer literals: `0`, `1`, `2`, `-3`, etc.
/// - Functions: `sin`, `cos`, `tan`, `exp`, `ln`, `sqrt`, `abs`.
/// - `=>` separates the pattern (LHS) from the template (RHS).
/// - An optional `if <expr>` after the RHS specifies a condition
///   function: `fn(&Arena, &Substitution) -> bool`.
///
/// # Examples
///
/// ```ignore
/// use symplex::prelude::*;
/// use symplex::rule;
///
/// let rules = vec![
///     rule!(arena, "pythagorean", sin(w_)^2 + cos(w_)^2 => 1),
///     rule!(arena, "exp_ln", exp(ln(w_)) => w_),
///     rule!(arena, "ln_exp", ln(exp(w_)) => w_),
/// ];
/// ```
///
/// # Limitations
///
/// - Only wilds (`w_`), integers, known constants, and known functions
///   are allowed.  Bare identifiers that are not wilds or constants
///   produce a compile error.
#[proc_macro]
pub fn rule(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as RuleMacroInput);
    match generate_rule(&input) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Generate Rust code for a `rule!` invocation.
///
/// All sub-expressions are bound to flat `let __tN = arena.method(...)`
/// temporaries to avoid double-mutable-borrow errors.
fn generate_rule(input: &RuleMacroInput) -> syn::Result<TokenStream2> {
    let arena = &input.arena;
    let name = &input.name;

    // Collect wilds from LHS.
    let lhs_wilds = input.lhs.collect_wilds();

    // Validate that all RHS wilds also appear in LHS.
    for w in input.rhs.collect_wilds() {
        if !lhs_wilds.iter().any(|existing| existing == &w) {
            return Err(syn::Error::new_spanned(
                &input.name,
                format!(
                    "wild '{}' appears in RHS but not in LHS — it will never be bound by matching",
                    w
                ),
            ));
        }
    }

    let all_wilds = lhs_wilds;

    let mut codegen = RuleCodeGen {
        arena: arena.clone(),
        temp_counter: 0,
        bindings: Vec::new(),
        wild_expr_idents: Vec::new(),
        wild_wid_idents: Vec::new(),
        wild_names: Vec::new(),
    };

    // Generate wild declarations.
    for wild in &all_wilds {
        let wild_name = wild.to_string();
        let expr_ident = format_ident!("__wild_expr_{}", wild_name);
        let wid_ident = format_ident!("__wild_wid_{}", wild_name);
        codegen.bindings.push(quote! {
            let (#expr_ident, #wid_ident) = #arena.wild();
        });
        codegen.wild_expr_idents.push(expr_ident);
        codegen.wild_wid_idents.push(wid_ident);
        codegen.wild_names.push(wild.clone());
    }

    // Generate LHS expression tree.
    let lhs_temp = codegen.generate_arena_expr(&input.lhs)?;

    // Generate RHS expression tree.
    let rhs_temp = codegen.generate_arena_expr(&input.rhs)?;

    // Build the wilds map.
    let wild_inserts: Vec<TokenStream2> = codegen
        .wild_names
        .iter()
        .zip(
            codegen
                .wild_expr_idents
                .iter()
                .zip(codegen.wild_wid_idents.iter()),
        )
        .map(|(_, (expr_id, wid_id))| {
            quote! { __wilds.insert(#expr_id, #wid_id); }
        })
        .collect();

    let bindings = &codegen.bindings;

    let condition_code = if let Some(cond) = &input.condition {
        quote! { Some(#cond) }
    } else {
        quote! { None }
    };

    Ok(quote! {
        {
            #(#bindings)*

            let mut __wilds = ::symplex::__macro_support::FxHashMap::default();
            #(#wild_inserts)*

            ::symplex::__macro_support::Rule {
                name: #name,
                pattern: ::symplex::__macro_support::Pattern {
                    root: #lhs_temp,
                    wilds: __wilds,
                },
                template: #rhs_temp,
                condition: #condition_code,
            }
        }
    })
}

/// Code generator for `rule!` that emits flat let-bindings for every
/// sub-expression, avoiding double-mutable-borrow issues.
struct RuleCodeGen {
    arena: Ident,
    temp_counter: usize,
    bindings: Vec<TokenStream2>,
    wild_expr_idents: Vec<Ident>,
    wild_wid_idents: Vec<Ident>,
    wild_names: Vec<Ident>,
}

impl RuleCodeGen {
    /// Allocate a fresh temporary name.
    fn fresh_temp(&mut self) -> Ident {
        let id = format_ident!("__t{}", self.temp_counter);
        self.temp_counter += 1;
        id
    }

    /// Generate arena method calls for a MathExpr, returning the
    /// identifier of the temporary holding the final ExprId.
    fn generate_arena_expr(&mut self, expr: &MathExpr) -> syn::Result<Ident> {
        let arena = self.arena.clone();

        match expr {
            MathExpr::Int(n, _) => {
                let temp = self.fresh_temp();
                match *n {
                    0 => {
                        self.bindings.push(quote! { let #temp = #arena.zero(); });
                    }
                    1 => {
                        self.bindings.push(quote! { let #temp = #arena.one(); });
                    }
                    -1 => {
                        self.bindings.push(quote! { let #temp = #arena.neg_one(); });
                    }
                    _ => {
                        self.bindings.push(quote! { let #temp = #arena.int(#n); });
                    }
                }
                Ok(temp)
            }

            MathExpr::Ident(id) => {
                let name = id.to_string();

                // Wild: return the pre-declared wild expression id.
                if name.ends_with('_') {
                    for (i, wn) in self.wild_names.iter().enumerate() {
                        if wn == id {
                            return Ok(self.wild_expr_idents[i].clone());
                        }
                    }
                    return Err(syn::Error::new(id.span(), format!("unknown wild '{name}'")));
                }

                // Known constant.
                if is_known_constant(&name) {
                    let temp = self.fresh_temp();
                    let access = match name.as_str() {
                        "pi" => quote! { #arena.pi() },
                        "E" => quote! { #arena.e_const() },
                        "I" => quote! { #arena.i_unit() },
                        "oo" => quote! { #arena.infinity() },
                        "nan" => quote! { #arena.nan() },
                        "zoo" => quote! { #arena.complex_infinity() },
                        _ => unreachable!(),
                    };
                    self.bindings.push(quote! { let #temp = #access; });
                    return Ok(temp);
                }

                // Unknown identifier — error.
                Err(syn::Error::new(
                    id.span(),
                    format!(
                        "unknown identifier '{name}' in rule!(). \
                         Use '{name}_' for a wild, or a known constant (pi, E, I, oo, nan, zoo), \
                         or an integer literal."
                    ),
                ))
            }

            MathExpr::Neg(inner) => {
                let inner_temp = self.generate_arena_expr(inner)?;
                let temp = self.fresh_temp();
                self.bindings
                    .push(quote! { let #temp = #arena.neg(#inner_temp); });
                Ok(temp)
            }

            MathExpr::LogicalNot(inner) => {
                let inner_temp = self.generate_arena_expr(inner)?;
                let temp = self.fresh_temp();
                self.bindings
                    .push(quote! { let #temp = #arena.not(#inner_temp); });
                Ok(temp)
            }

            MathExpr::BinOp { op, lhs, rhs, .. } => {
                let lhs_temp = self.generate_arena_expr(lhs)?;
                let rhs_temp = self.generate_arena_expr(rhs)?;
                let temp = self.fresh_temp();

                let call = match op {
                    BinOp::Add => quote! { #arena.add(&[#lhs_temp, #rhs_temp]) },
                    BinOp::Sub => quote! { #arena.sub(#lhs_temp, #rhs_temp) },
                    BinOp::Mul => quote! { #arena.mul(&[#lhs_temp, #rhs_temp]) },
                    BinOp::Div => quote! { #arena.div(#lhs_temp, #rhs_temp) },
                    BinOp::Pow => quote! { #arena.pow(#lhs_temp, #rhs_temp) },
                    BinOp::Gt => quote! { #arena.gt(#lhs_temp, #rhs_temp) },
                    BinOp::Lt => quote! { #arena.gt(#rhs_temp, #lhs_temp) },
                    BinOp::Ge => quote! { #arena.ge(#lhs_temp, #rhs_temp) },
                    BinOp::Le => quote! { #arena.ge(#rhs_temp, #lhs_temp) },
                    BinOp::EqEq => quote! { #arena.eq_(#lhs_temp, #rhs_temp) },
                    BinOp::Ne => quote! { #arena.ne_(#lhs_temp, #rhs_temp) },
                    BinOp::AndAnd => quote! { #arena.and(&[#lhs_temp, #rhs_temp]) },
                    BinOp::OrOr => quote! { #arena.or(&[#lhs_temp, #rhs_temp]) },
                };

                self.bindings.push(quote! { let #temp = #call; });
                Ok(temp)
            }

            MathExpr::Func { name, span, args } => {
                if !is_known_function(name) {
                    return Err(syn::Error::new(
                        *span,
                        format!(
                            "unknown function '{}' in rule!(). Supported: {}",
                            name,
                            KNOWN_FUNCTIONS.join(", ")
                        ),
                    ));
                }

                // Binary functions: beta(a, b), atan2(y, x)
                if name == "beta" && args.len() == 2 {
                    let a_temp = self.generate_arena_expr(&args[0])?;
                    let b_temp = self.generate_arena_expr(&args[1])?;
                    let temp = self.fresh_temp();
                    self.bindings
                        .push(quote! { let #temp = #arena.beta(#a_temp, #b_temp); });
                    return Ok(temp);
                }
                if name == "atan2" && args.len() == 2 {
                    let y_temp = self.generate_arena_expr(&args[0])?;
                    let x_temp = self.generate_arena_expr(&args[1])?;
                    let temp = self.fresh_temp();
                    self.bindings
                        .push(quote! { let #temp = #arena.atan2(#y_temp, #x_temp); });
                    return Ok(temp);
                }

                if args.len() != 1 {
                    return Err(syn::Error::new(
                        *span,
                        format!("{}() takes exactly 1 argument in rule!()", name),
                    ));
                }

                let arg_temp = self.generate_arena_expr(&args[0])?;
                let temp = self.fresh_temp();

                let call = match name.as_str() {
                    // Core trig
                    "sin" => quote! { #arena.sin(#arg_temp) },
                    "cos" => quote! { #arena.cos(#arg_temp) },
                    "tan" => quote! { #arena.tan(#arg_temp) },
                    "asin" => quote! { #arena.asin(#arg_temp) },
                    "acos" => quote! { #arena.acos(#arg_temp) },
                    "atan" => quote! { #arena.atan(#arg_temp) },
                    "sinh" => quote! { #arena.sinh(#arg_temp) },
                    "cosh" => quote! { #arena.cosh(#arg_temp) },
                    "tanh" => quote! { #arena.tanh(#arg_temp) },
                    "asinh" => quote! { #arena.asinh(#arg_temp) },
                    "acosh" => quote! { #arena.acosh(#arg_temp) },
                    "atanh" => quote! { #arena.atanh(#arg_temp) },
                    // Exp/log/root
                    "exp" => quote! { #arena.exp(#arg_temp) },
                    "ln" => quote! { #arena.ln(#arg_temp) },
                    "sqrt" => quote! { #arena.sqrt(#arg_temp) },
                    "cbrt" => quote! { #arena.cbrt(#arg_temp) },
                    "abs" => quote! { #arena.abs(#arg_temp) },
                    "sign" => quote! { #arena.sign(#arg_temp) },
                    // Wave B: Floor, Ceiling
                    "floor" => quote! { #arena.floor(#arg_temp) },
                    "ceiling" => quote! { #arena.ceiling(#arg_temp) },
                    // Wave J: Special functions
                    "gamma" => quote! { #arena.gamma(#arg_temp) },
                    "log_gamma" => quote! { #arena.log_gamma(#arg_temp) },
                    "digamma" => quote! { #arena.digamma(#arg_temp) },
                    "erf" => quote! { #arena.erf(#arg_temp) },
                    "erfc" => quote! { #arena.erfc(#arg_temp) },
                    // Wave S/δ: Heaviside, DiracDelta, LambertW
                    "heaviside" => quote! { #arena.heaviside(#arg_temp) },
                    "dirac_delta" => quote! { #arena.dirac_delta(#arg_temp) },
                    "lambertw" => quote! { #arena.lambertw(#arg_temp) },
                    // Wave R: Combinatorial (1-arg, Apply-based but have arena methods)
                    "fibonacci" => quote! { #arena.fibonacci(#arg_temp) },
                    "lucas" => quote! { #arena.lucas(#arg_temp) },
                    "catalan_number" => quote! { #arena.catalan_number(#arg_temp) },
                    "bell" => quote! { #arena.bell(#arg_temp) },
                    "euler_number" => quote! { #arena.euler_number(#arg_temp) },
                    "harmonic" => quote! { #arena.harmonic(#arg_temp) },
                    "subfactorial" => quote! { #arena.subfactorial(#arg_temp) },
                    "factorial2" => quote! { #arena.factorial2(#arg_temp) },
                    "bernoulli_number" => quote! { #arena.bernoulli_number(#arg_temp) },
                    other => {
                        return Err(syn::Error::new(
                            *span,
                            format!(
                                "function '{}' is recognised but not yet supported in rule!()",
                                other
                            ),
                        ));
                    }
                };

                self.bindings.push(quote! { let #temp = #call; });
                Ok(temp)
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// matrix! macro
// ═══════════════════════════════════════════════════════════════════════════

/// Build a symbolic matrix using natural math syntax.
///
/// The entries are written as in [`expr!`]: every identifier is the Rust
/// variable of that name, and a constant is bound first
/// (`let pi = ctx.pi();`).
///
/// # Examples
///
/// ```ignore
/// use symplex::prelude::*;
/// use symplex::matrix;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let m = matrix![ctx, [x, 1], [0, x]];
/// ```
#[proc_macro]
pub fn matrix(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as MatrixMacroInput);
    match generate_matrix(&input.ctx, &input) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn generate_matrix(ctx: &Ident, input: &MatrixMacroInput) -> syn::Result<TokenStream2> {
    let mut row_codes = Vec::new();
    for row in &input.rows {
        let mut cell_codes = Vec::new();
        for cell in row {
            let cell_expr = generate_expr_as_ex(ctx, cell)?;
            cell_codes.push(quote! { #cell_expr });
        }
        row_codes.push(quote! { [#(#cell_codes),*] });
    }
    // The parser has checked the shape (non-empty, rectangular), and the
    // nested array type keeps it rectangular, so the literal is valid by
    // construction: build it with the infallible hidden constructor (the
    // public constructors return `Result`).
    Ok(quote! {
        ::symplex::matrix::Matrix::__from_literal([#(#row_codes),*])
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// eq! macro
// ═══════════════════════════════════════════════════════════════════════════

/// Build a symbolic equation using natural math syntax.
///
/// The two sides are written as in [`expr!`]: every identifier is the Rust
/// variable of that name, and a constant is bound first
/// (`let pi = ctx.pi();`).
///
/// # Examples
///
/// ```ignore
/// use symplex::prelude::*;
/// use symplex::eq;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let equation = eq!(ctx, x^2 + x = 6);
/// ```
#[proc_macro]
pub fn eq(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as EqMacroInput);
    match generate_eq(&input.ctx, &input) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn generate_eq(ctx: &Ident, input: &EqMacroInput) -> syn::Result<TokenStream2> {
    let lhs_code = generate_expr_as_ex(ctx, &input.lhs)?;
    let rhs_code = generate_expr_as_ex(ctx, &input.rhs)?;
    Ok(quote! {
        ::symplex::eq::Equation::new(#lhs_code, #rhs_code)
    })
}

/// Like [`generate_expr`] but guarantees the result is an `Ex`, even for
/// bare integer literals (which `generate_expr` emits as plain `i64`).
///
/// Function calls (including `diff`, `factorial`, `binomial`, `C`, `log`,
/// and all single-arg functions) always return `Ex`, so we delegate
/// directly to [`generate_expr`] for those.
///
/// The rest is coerced to `&Ex` and cloned: the coercion follows `Deref`, so
/// a variable may hold an `Ex`, a `&Ex` or a `Symbol`, and a units quantity
/// (which has no `Deref`) is refused.
fn generate_expr_as_ex(ctx: &Ident, expr: &MathExpr) -> syn::Result<TokenStream2> {
    match expr {
        MathExpr::Int(n, _) => Ok(quote! { #ctx.int(#n) }),
        MathExpr::Neg(inner) => {
            if let Some(n) = inner.as_int() {
                let neg_n = -n;
                Ok(quote! { #ctx.int(#neg_n) })
            } else {
                let code = generate_expr(ctx, expr)?;
                Ok(
                    quote! { { let __v: &::symplex::expr::Ex = &(#code); ::core::clone::Clone::clone(__v) } },
                )
            }
        }
        MathExpr::Func { .. } => generate_expr(ctx, expr),
        _ => {
            let code = generate_expr(ctx, expr)?;
            Ok(
                quote! { { let __v: &::symplex::expr::Ex = &(#code); ::core::clone::Clone::clone(__v) } },
            )
        }
    }
}
