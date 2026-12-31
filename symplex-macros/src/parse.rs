//! Pratt parser for math expressions over `syn::ParseStream`.
//!
//! This module provides [`MathExpr`], a simple AST for mathematical
//! expressions, and [`parse_math_expr`], a precedence-climbing parser
//! that builds a `MathExpr` from a `syn` token stream.
//!
//! The grammar handled:
//!
//! ```text
//! expr    := logic_or
//! logic_or  := logic_and (('||') logic_and)*
//! logic_and := comparison (('&&') comparison)*
//! comparison := addition (('>' | '<' | '>=' | '<=' | '==' | '!=') addition)*
//! addition  := term (('+' | '-') term)*
//! term      := unary (('*' | '/') unary)*
//! unary     := '-' unary | '!' unary | power
//! power     := primary ('^' power)?          // right-associative
//! primary   := INT | IDENT | IDENT '(' args ')' | '(' expr ')'
//! args      := expr (',' expr)*
//! ```
//!
//! Operator precedence (ascending):
//!
//! | Level | Operators          | Associativity |
//! |-------|--------------------|---------------|
//! | 1     | `\|\|`             | left          |
//! | 2     | `&&`               | left          |
//! | 3     | `==`, `!=`         | left          |
//! | 4     | `>`, `<`, `>=`,`<=`| left          |
//! | 5     | `+`, `-`           | left          |
//! | 6     | `*`, `/`           | left          |
//! | 7     | unary `-`, `!`     | prefix        |
//! | 8     | `^`                | right         |

use proc_macro2::{Delimiter, Group, Literal, Spacing, Span, TokenStream, TokenTree};
use quote::quote_spanned;
use syn::parse::{Parse, ParseStream, Parser};
use syn::{Ident, LitFloat, LitInt, Token};

// ═══════════════════════════════════════════════════════════════════════════
// AST
// ═══════════════════════════════════════════════════════════════════════════

/// A node in the math expression AST.
#[derive(Debug, Clone)]
pub enum MathExpr {
    /// Integer literal: `0`, `1`, `42`.
    Int(i64, Span),

    /// Identifier: `x`, `y`, `w_` (wilds end in `_`).
    Ident(Ident),

    /// Binary operation; `span` is the operator's.
    BinOp {
        op: BinOp,
        span: Span,
        lhs: Box<MathExpr>,
        rhs: Box<MathExpr>,
    },

    /// Unary negation: `-expr`.
    Neg(Box<MathExpr>),

    /// Unary logical NOT: `!expr`.
    LogicalNot(Box<MathExpr>),

    /// Function call: `sin(x)`, `cos(x + 1)`, etc.
    Func {
        name: String,
        span: Span,
        args: Vec<MathExpr>,
    },
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    // Comparison operators
    Gt,
    Lt,
    Ge,
    Le,
    EqEq,
    Ne,
    // Logical operators
    AndAnd,
    OrOr,
}

// ═══════════════════════════════════════════════════════════════════════════
// Known functions
// ═══════════════════════════════════════════════════════════════════════════

/// The set of built-in function names recognised by the parser.
pub const KNOWN_FUNCTIONS: &[&str] = &[
    // Original trig
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    // Exp/log
    "exp",
    "ln",
    "sqrt",
    "cbrt",
    "abs",
    "sign",
    "floor",
    "ceiling",
    // Wave A: reciprocal trig/hyp
    "sec",
    "csc",
    "cot",
    "acot",
    "asec",
    "acsc",
    "coth",
    "sech",
    "csch",
    "acoth",
    "asech",
    "acsch",
    "sinc",
    // Wave O: complex
    "arg",
    "conjugate",
    // Wave R: combinatorial (1-arg)
    "fibonacci",
    "lucas",
    "catalan_number",
    "bell",
    "euler_number",
    "harmonic",
    "subfactorial",
    "factorial2",
    "bernoulli_number",
    // Wave S: special elementary
    "heaviside",
    "dirac_delta",
    "lambertw",
    // Wave J: special functions
    "gamma",
    "log_gamma",
    "digamma",
    "erf",
    "erfc",
    "beta",
    // Wave O: atan2 (binary)
    "atan2",
    // 0.9: more special functions (1-arg)
    "erfi",
    "erfinv",
    "erfcinv",
    "e1",
    "shi",
    "chi",
    "fresnels",
    "fresnelc",
    "dirichlet_eta",
    "airyai",
    "airybi",
    "airyaiprime",
    "airybiprime",
    "elliptic_k",
    "elliptic_e",
];

/// Returns `true` if `name` is a known built-in function.
pub fn is_known_function(name: &str) -> bool {
    KNOWN_FUNCTIONS.contains(&name)
}

// ═══════════════════════════════════════════════════════════════════════════
// Known constants (for rule! macro)
// ═══════════════════════════════════════════════════════════════════════════

/// The set of known constant names for the `rule!` macro.
pub const KNOWN_CONSTANTS: &[&str] = &["pi", "E", "I", "oo", "nan", "zoo"];

/// Returns `true` if `name` is a known constant.
pub fn is_known_constant(name: &str) -> bool {
    KNOWN_CONSTANTS.contains(&name)
}

// ═══════════════════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════════════════

impl MathExpr {
    /// Returns `true` if this expression is an integer literal.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            MathExpr::Int(n, _) => Some(*n),
            _ => None,
        }
    }

    /// Returns `true` if this expression is built only from integer
    /// literals and arithmetic (`+ - * / ^`, unary minus) — i.e. it would
    /// lower to plain `i64` arithmetic and must be promoted to an `Ex`
    /// (`2^10`, `2 + 3`, `-(2*3)`).
    pub fn is_numeric_only(&self) -> bool {
        match self {
            MathExpr::Int(..) => true,
            MathExpr::Neg(inner) => inner.is_numeric_only(),
            MathExpr::BinOp { op, lhs, rhs, .. } => {
                matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow
                ) && lhs.is_numeric_only()
                    && rhs.is_numeric_only()
            }
            _ => false,
        }
    }

    /// Collect all unique wild identifiers in this expression.
    pub fn collect_wilds(&self) -> Vec<Ident> {
        let mut wilds = Vec::new();
        self.collect_wilds_inner(&mut wilds);
        wilds
    }

    fn collect_wilds_inner(&self, wilds: &mut Vec<Ident>) {
        match self {
            MathExpr::Ident(id)
                if id.to_string().ends_with('_') && !wilds.iter().any(|w| w == id) =>
            {
                wilds.push(id.clone());
            }
            MathExpr::BinOp { lhs, rhs, .. } => {
                lhs.collect_wilds_inner(wilds);
                rhs.collect_wilds_inner(wilds);
            }
            MathExpr::Neg(inner) => inner.collect_wilds_inner(wilds),
            MathExpr::LogicalNot(inner) => inner.collect_wilds_inner(wilds),
            MathExpr::Func { args, .. } => {
                for arg in args {
                    arg.collect_wilds_inner(wilds);
                }
            }
            _ => {}
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Pratt parser
// ═══════════════════════════════════════════════════════════════════════════

/// Binding power for each precedence level.
///
/// A higher number means tighter binding.  For left-associative ops,
/// `left_bp` < `right_bp`.  For right-associative ops (like `^`),
/// `left_bp` > `right_bp` (or equal, with a different check).
///
/// Precedence levels (ascending):
///   1: ||            (left-assoc)
///   2: &&            (left-assoc)
///   3: == !=         (left-assoc)
///   4: > < >= <=     (left-assoc)
///   5: + -           (left-assoc)
///   6: * /           (left-assoc)
///   7: unary - !     (prefix)
///   8: ^             (right-assoc)
fn infix_bp(op: BinOp) -> (u8, u8) {
    match op {
        BinOp::OrOr => (1, 2),                                   // level 1, left-assoc
        BinOp::AndAnd => (3, 4),                                 // level 2, left-assoc
        BinOp::EqEq | BinOp::Ne => (5, 6),                       // level 3, left-assoc
        BinOp::Gt | BinOp::Lt | BinOp::Ge | BinOp::Le => (7, 8), // level 4, left-assoc
        BinOp::Add | BinOp::Sub => (9, 10),                      // level 5, left-assoc
        BinOp::Mul | BinOp::Div => (11, 12),                     // level 6, left-assoc
        BinOp::Pow => (16, 15),                                  // level 8, right-assoc
    }
}

/// Prefix binding power for unary minus and logical NOT.
fn prefix_bp() -> u8 {
    13 // between Mul/Div (11,12) and Pow (15,16)
}

/// Parse a math expression from a `syn::ParseStream`.
///
/// This is the entry point.  It parses the entire remaining input as
/// a math expression with standard operator precedence.
pub fn parse_math_expr(input: ParseStream) -> syn::Result<MathExpr> {
    parse_expr_bp(input, 0)
}

/// Parse an expression with a minimum binding power.
///
/// This is the core of the Pratt parser.
fn parse_expr_bp(input: ParseStream, min_bp: u8) -> syn::Result<MathExpr> {
    // Parse the left-hand side (prefix or primary).
    let mut lhs = parse_prefix(input)?;

    // Parse infix operators as long as they bind tightly enough.
    // `peek_binop` returning `None` means no more infix operators — done.
    while let Some(op) = peek_binop(input) {
        let (left_bp, right_bp) = infix_bp(op);
        if left_bp < min_bp {
            break; // This operator doesn't bind tightly enough.
        }

        // Consume the operator token(s).
        let span = input.span();
        consume_binop(input, op)?;

        // Parse the right-hand side with the right binding power.
        let rhs = parse_expr_bp(input, right_bp)?;

        lhs = MathExpr::BinOp {
            op,
            span,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        };
    }

    Ok(lhs)
}

/// Parse a prefix expression (unary minus, logical NOT, or a primary).
fn parse_prefix(input: ParseStream) -> syn::Result<MathExpr> {
    if input.peek(Token![-]) {
        let _: Token![-] = input.parse()?;
        let operand = parse_expr_bp(input, prefix_bp())?;
        Ok(MathExpr::Neg(Box::new(operand)))
    } else if input.peek(Token![!]) {
        let _: Token![!] = input.parse()?;
        let operand = parse_expr_bp(input, prefix_bp())?;
        Ok(MathExpr::LogicalNot(Box::new(operand)))
    } else {
        parse_primary(input)
    }
}

/// Parse a primary expression: integer, identifier, function call,
/// or parenthesised expression.
fn parse_primary(input: ParseStream) -> syn::Result<MathExpr> {
    if input.peek(syn::token::Paren) {
        // Parenthesised expression.
        let content;
        syn::parenthesized!(content in input);
        parse_math_expr(&content)
    } else if input.peek(LitInt) {
        // Integer literal.
        let lit: LitInt = input.parse()?;
        // `2m` is one token, the number 2 with the suffix `m`.
        if !lit.suffix().is_empty() {
            let (n, name) = (lit.base10_digits(), lit.suffix());
            return Err(syn::Error::new(
                lit.span(),
                format!("write the product with a `*`: `{n}*{name}`"),
            ));
        }
        let value: i64 = lit.base10_parse()?;
        Ok(MathExpr::Int(value, lit.span()))
    } else if input.peek(Ident) {
        let ident: Ident = input.parse()?;
        let name = ident.to_string();

        // Check if this is a function call: IDENT '(' ... ')'.
        if input.peek(syn::token::Paren) {
            // Function call.
            let content;
            syn::parenthesized!(content in input);
            let args = parse_arg_list(&content)?;
            Ok(MathExpr::Func {
                name,
                span: ident.span(),
                args,
            })
        } else {
            // Plain identifier.
            Ok(MathExpr::Ident(ident))
        }
    } else {
        Err(input.error("expected integer, identifier, function call, or '('"))
    }
}

/// Parse a comma-separated list of arguments.
fn parse_arg_list(input: ParseStream) -> syn::Result<Vec<MathExpr>> {
    let mut args = Vec::new();
    if input.is_empty() {
        return Ok(args);
    }
    args.push(parse_math_expr(input)?);
    while input.peek(Token![,]) {
        let _: Token![,] = input.parse()?;
        args.push(parse_math_expr(input)?);
    }
    Ok(args)
}

/// Peek at the next token to see if it's a binary operator.
/// Returns `None` if it's not.
///
/// Two-character operators (`>=`, `<=`, `==`, `!=`, `&&`, `||`) are
/// checked before their single-character prefixes (`>`, `<`, `=`, etc.)
/// so that `>=` is not misread as `>` followed by `=`.
fn peek_binop(input: ParseStream) -> Option<BinOp> {
    // Two-character operators first
    if input.peek(Token![&&]) {
        return Some(BinOp::AndAnd);
    }
    if input.peek(Token![||]) {
        return Some(BinOp::OrOr);
    }
    if input.peek(Token![>=]) {
        return Some(BinOp::Ge);
    }
    if input.peek(Token![<=]) {
        return Some(BinOp::Le);
    }
    if input.peek(Token![==]) {
        return Some(BinOp::EqEq);
    }
    if input.peek(Token![!=]) {
        return Some(BinOp::Ne);
    }
    // Single-character operators
    if input.peek(Token![>]) {
        return Some(BinOp::Gt);
    }
    if input.peek(Token![<]) {
        return Some(BinOp::Lt);
    }
    if input.peek(Token![+]) {
        Some(BinOp::Add)
    } else if input.peek(Token![-]) {
        Some(BinOp::Sub)
    } else if input.peek(Token![*]) {
        Some(BinOp::Mul)
    } else if input.peek(Token![/]) {
        Some(BinOp::Div)
    } else if input.peek(Token![^]) {
        Some(BinOp::Pow)
    } else {
        None
    }
}

/// Consume the token(s) for a binary operator.
fn consume_binop(input: ParseStream, op: BinOp) -> syn::Result<()> {
    match op {
        BinOp::Add => {
            let _: Token![+] = input.parse()?;
        }
        BinOp::Sub => {
            let _: Token![-] = input.parse()?;
        }
        BinOp::Mul => {
            let _: Token![*] = input.parse()?;
        }
        BinOp::Div => {
            let _: Token![/] = input.parse()?;
        }
        BinOp::Pow => {
            let _: Token![^] = input.parse()?;
        }
        BinOp::Gt => {
            let _: Token![>] = input.parse()?;
        }
        BinOp::Lt => {
            let _: Token![<] = input.parse()?;
        }
        BinOp::Ge => {
            let _: Token![>=] = input.parse()?;
        }
        BinOp::Le => {
            let _: Token![<=] = input.parse()?;
        }
        BinOp::EqEq => {
            let _: Token![==] = input.parse()?;
        }
        BinOp::Ne => {
            let _: Token![!=] = input.parse()?;
        }
        BinOp::AndAnd => {
            let _: Token![&&] = input.parse()?;
        }
        BinOp::OrOr => {
            let _: Token![||] = input.parse()?;
        }
    }
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Top-level parse wrappers (for use from proc macro entry points)
// ═══════════════════════════════════════════════════════════════════════════

/// Input for the `expr!` macro: `ctx, math_expression`.
pub struct ExprMacroInput {
    pub ctx: Ident,
    pub expr: MathExpr,
}

impl Parse for ExprMacroInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let ctx: Ident = input.parse()?;
        input.parse::<Token![,]>()?;
        let expr = parse_math_expr(input)?;
        Ok(ExprMacroInput { ctx, expr })
    }
}

/// Input for the `rule!` macro:
/// `arena, "name", LHS => RHS`
pub struct RuleMacroInput {
    pub arena: Ident,
    pub name: syn::LitStr,
    pub lhs: MathExpr,
    pub rhs: MathExpr,
    pub condition: Option<syn::Expr>,
}

impl Parse for RuleMacroInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let arena: Ident = input.parse()?;
        let _: Token![,] = input.parse()?;
        let name: syn::LitStr = input.parse()?;
        let _: Token![,] = input.parse()?;

        // Parse LHS until we see `=>`
        let lhs = parse_math_expr(input)?;

        let _: Token![=>] = input.parse()?;

        // Parse RHS (rest of input).
        let rhs = parse_math_expr(input)?;

        let condition = if input.peek(Token![if]) {
            input.parse::<Token![if]>()?;
            Some(input.parse::<syn::Expr>()?)
        } else {
            None
        };

        Ok(RuleMacroInput {
            arena,
            name,
            lhs,
            rhs,
            condition,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Matrix and Equation macro inputs
// ═══════════════════════════════════════════════════════════════════════════

/// Input for the `matrix!` macro: `ctx, [[expr, expr], [expr, expr]]`.
pub struct MatrixMacroInput {
    pub ctx: Ident,
    pub rows: Vec<Vec<MathExpr>>,
}

impl Parse for MatrixMacroInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let ctx: Ident = input.parse()?;
        input.parse::<Token![,]>()?;

        let mut rows = Vec::new();
        while !input.is_empty() {
            let row_content;
            syn::bracketed!(row_content in input);

            let mut row = Vec::new();
            loop {
                row.push(parse_math_expr(&row_content)?);
                if row_content.is_empty() {
                    break;
                }
                row_content.parse::<Token![,]>()?;
                if row_content.is_empty() {
                    break; // trailing comma
                }
            }
            rows.push(row);

            if input.is_empty() {
                break;
            }
            if input.peek(Token![,]) {
                input.parse::<Token![,]>()?;
            }
        }

        // Validate at compile time: at least one row, and all rows of the
        // same length, so the expansion can build the matrix infallibly.
        if rows.is_empty() {
            return Err(syn::Error::new(
                Span::call_site(),
                "matrix! needs at least one row: `matrix![ctx, [a, b], [c, d]]`",
            ));
        }
        if let Some(first_len) = rows.first().map(|r| r.len()) {
            for (i, row) in rows.iter().enumerate() {
                if row.len() != first_len {
                    return Err(syn::Error::new(
                        Span::call_site(),
                        format!(
                            "matrix! row {} has {} columns, but row 0 has {} columns",
                            i,
                            row.len(),
                            first_len
                        ),
                    ));
                }
            }
        }

        Ok(MatrixMacroInput { ctx, rows })
    }
}

/// Input for the `eq!` macro: `ctx, LHS = RHS`.
pub struct EqMacroInput {
    pub ctx: Ident,
    pub lhs: MathExpr,
    pub rhs: MathExpr,
}

impl Parse for EqMacroInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let ctx: Ident = input.parse()?;
        input.parse::<Token![,]>()?;
        let lhs = parse_math_expr(input)?;
        input.parse::<Token![=]>()?;
        let rhs = parse_math_expr(input)?;
        Ok(EqMacroInput { ctx, lhs, rhs })
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// dim! macro input
// ═══════════════════════════════════════════════════════════════════════════

/// Input for the `dim!` macro: `ctx, OutputType: math_expression`, or without
/// the context for `f64`.
pub struct DimMacroInput {
    pub ctx: Option<Ident>,
    pub output_type: syn::Type,
    pub expr: MathExpr,
}

impl Parse for DimMacroInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let ctx = if input.peek(Ident) && input.peek2(Token![,]) {
            let ctx = input.parse()?;
            input.parse::<Token![,]>()?;
            Some(ctx)
        } else {
            None
        };
        let output_type: syn::Type = input.parse()?;
        if !input.peek(Token![:]) {
            return Err(input.error(if input.peek(Token![,]) {
                "the context of `dim!` is the name of a variable: `dim!(ctx, Energy: m * v^2)`"
            } else {
                "expected `:` between the type and the formula: `dim!(ctx, Energy: m * v^2)`"
            }));
        }
        input.parse::<Token![:]>()?;
        let formula = exact_decimals(notation_of_formulas(input.parse()?)?)?;
        let expr = parse_math_expr.parse2(formula)?;
        Ok(DimMacroInput {
            ctx,
            output_type,
            expr,
        })
    }
}

/// Refuses the notation of Rust and of other languages in a formula, each with
/// the words for it: the parser would say "expected integer, identifier, …".
fn notation_of_formulas(formula: TokenStream) -> syn::Result<TokenStream> {
    let mut before = None;
    for token in formula.clone() {
        let words = match (&before, &token) {
            (_, TokenTree::Punct(p)) if p.as_char() == '&' && p.spacing() == Spacing::Alone => {
                "a name in `dim!` is borrowed by itself: write `m`, not `&m`"
            }
            (Some(TokenTree::Ident(_)), TokenTree::Punct(p)) if p.as_char() == '.' => {
                "a name in `dim!` is one word: bind a field or a method before the formula, \
                 `let m = &car.mass;`"
            }
            (Some(TokenTree::Punct(first)), TokenTree::Punct(p))
                if first.as_char() == '*'
                    && first.spacing() == Spacing::Joint
                    && p.as_char() == '*' =>
            {
                "a power in `dim!` is `v^2`"
            }
            _ => "",
        };
        if !words.is_empty() {
            return Err(syn::Error::new(token.span(), words));
        }
        if let TokenTree::Group(group) = &token {
            notation_of_formulas(group.stream())?;
        }
        before = Some(token);
    }
    Ok(formula)
}

/// Each decimal of a formula as the fraction it is: `9.81` becomes
/// `(981 / 100)`, at the same place in the source.
fn exact_decimals(formula: TokenStream) -> syn::Result<TokenStream> {
    let mut out = TokenStream::new();
    for token in formula {
        let token = match token {
            TokenTree::Group(group) => {
                let mut inner = Group::new(group.delimiter(), exact_decimals(group.stream())?);
                inner.set_span(group.span());
                TokenTree::Group(inner)
            }
            TokenTree::Literal(literal) => match syn::Lit::new(literal.clone()) {
                syn::Lit::Float(decimal) => {
                    let (p, q) = fraction(&decimal)?;
                    let span = decimal.span();
                    let mut inner =
                        Group::new(Delimiter::Parenthesis, quote_spanned! {span=> #p / #q });
                    inner.set_span(span);
                    TokenTree::Group(inner)
                }
                _ => TokenTree::Literal(literal),
            },
            other => other,
        };
        out.extend([token]);
    }
    Ok(out)
}

/// The most digits of a decimal, without zeros in front, and the most behind
/// the point: every number of 18 digits is an `i64`, and so is 10¹⁸.
const MAX_DIGITS: usize = 18;
const LIMIT: i64 = 10_i64.pow(18);

/// `9.81` as `981 / 100`, unsuffixed.
fn fraction(decimal: &LitFloat) -> syn::Result<(Literal, Literal)> {
    let refuse = |words: String| Err(syn::Error::new(decimal.span(), words));
    let text = decimal.base10_digits();
    if !decimal.suffix().is_empty() {
        let name = decimal.suffix();
        return refuse(format!("write the product with a `*`: `{text}*{name}`"));
    }
    if text.contains(['e', 'E']) {
        return refuse(format!(
            "a decimal in `dim!` has no exponent: write `{text}` with all its digits \
             (`0.001`) or as a fraction (`1/1000`), or bind it to a name before the formula"
        ));
    }
    let (whole, after) = text.split_once('.').unwrap_or((text, ""));
    let digits = format!("{whole}{after}");
    let value = match digits.parse::<i64>() {
        Ok(value) if value < LIMIT && after.len() <= MAX_DIGITS => value,
        _ => {
            return refuse(format!(
                "a decimal in `dim!` has at most {MAX_DIGITS} digits: bind this number to a \
                 name before the formula"
            ));
        }
    };
    let below = 10_i64.pow(after.len() as u32);
    Ok((
        Literal::i64_unsuffixed(value),
        Literal::i64_unsuffixed(below),
    ))
}
