//! LaTeX rendering for symbolic expressions.
//!
//! Provides `to_latex()` methods on `Expr`, `Matrix`, and `Quaternion`.
//! Uses direct `ExprNode` matching (no Display string parsing) for
//! robustness against formatting changes.
//!
//! # Architecture
//!
//! Like `display.rs`, this module uses an **explicit work-stack** rather
//! than recursive function calls, guaranteeing stack safety for
//! arbitrarily deep expression trees (Principle 5).
//!
//! For nodes that require global knowledge of all children before
//! rendering (Add sorting, Mul fraction detection), the children are
//! inspected eagerly and the result pushed as an `Owned` string.

use std::fmt;

use smallvec::SmallVec;

use crate::base::arena::Arena;
use crate::base::func::{Elementary, Family, Func, Tex, TexPiece, func_nodes};

use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::prelude::*;

use super::common::{
    base_needs_brackets, beyond_print, body_needs_brackets, denominator_needs_brackets,
    display_sort_key, extract_negative_power, factor_needs_brackets, is_neg_coeff_mul,
    is_neg_one_mul, oversize_note, postfix_needs_brackets,
};
use crate::num::{Integer, Rational};

// ═══════════════════════════════════════════════════════════════════════════
// Greek letter table
// ═══════════════════════════════════════════════════════════════════════════

const GREEK_LETTERS: &[&str] = &[
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
    // Uppercase variants
    "Alpha",
    "Beta",
    "Gamma",
    "Delta",
    "Epsilon",
    "Zeta",
    "Eta",
    "Theta",
    "Iota",
    "Kappa",
    "Lambda",
    "Mu",
    "Nu",
    "Xi",
    "Omicron",
    "Pi",
    "Rho",
    "Sigma",
    "Tau",
    "Upsilon",
    "Phi",
    "Chi",
    "Psi",
    "Omega",
    // Common variants
    "varepsilon",
    "varphi",
    "vartheta",
    "varrho",
    "varsigma",
    // Not Greek, and a command of LaTeX as well.
    "hbar",
];

/// Convert a symbol name to LaTeX, handling Greek letters and subscripts.
fn symbol_to_latex(name: &str) -> String {
    // Check for subscript patterns like "alpha_1" — handle the base name
    if let Some(idx) = name.find('_') {
        let base = &name[..idx];
        let sub = &name[idx + 1..];
        let latex_base = greek_base(base).unwrap_or_else(|| escape_tex(base));
        return format!("{}_{{{}}}", latex_base, subscript_to_latex(sub));
    }

    if let Some(g) = greek_base(name) {
        return g;
    }

    escape_tex(name)
}

/// The subscript of a name; `b_c_d` nests (`b_{c_d}`), because TeX refuses
/// two subscripts of one base.
fn subscript_to_latex(sub: &str) -> String {
    let mut parts: Vec<&str> = sub.split('_').collect();
    let Some(last) = parts.pop() else {
        return String::new();
    };
    let Some(before) = parts.pop() else {
        return escape_tex(last);
    };
    let mut out = format!("{}_{}", escape_tex(before), escape_tex(last));
    for part in parts.into_iter().rev() {
        out = format!("{}_{{{out}}}", escape_tex(part));
    }
    out
}

/// A name with the characters that TeX reads as commands escaped: up to 0.65
/// everything behind the `%` of a symbol `a%b` was a comment.
fn escape_tex(name: &str) -> String {
    if name.chars().all(char::is_alphanumeric) {
        return name.to_string();
    }
    let mut out = String::with_capacity(name.len() + 8);
    for c in name.chars() {
        match c {
            '%' | '#' | '&' | '$' | '{' | '}' => {
                out.push('\\');
                out.push(c);
            }
            '\\' => out.push_str(r"\backslash "),
            '^' => out.push_str(r"\text{\^{}}"),
            '~' => out.push_str(r"\sim "),
            c if c.is_whitespace() => out.push_str(r"\ "),
            c => out.push(c),
        }
    }
    out
}

/// The LaTeX of the bound variable and of the body of an image set.  The
/// canonical bound variable `_n` (a dummy, as SymPy's `Dummy('n')`) is
/// written `n` (`_n_1` as `n_{1}`) rather than as a subscript of nothing,
/// unless another symbol of the body would render the same.
fn image_set_latex_parts(arena: &Arena, var: ExprId, body: ExprId) -> (String, String) {
    let var_tex = latex_to_string(arena, var);
    let body_tex = latex_to_string(arena, body);
    let ExprNode::Symbol(sid) = *arena.node(var) else {
        return (var_tex, body_tex);
    };
    let name = arena.symbol_name(sid);
    let plain = name.trim_start_matches('_');
    if plain.is_empty() || plain.len() == name.len() {
        return (var_tex, body_tex);
    }
    let plain_tex = symbol_to_latex(plain);
    let clash = crate::base::walk::free_symbols(arena, body)
        .into_iter()
        .filter(|&s| s != var)
        .any(|s| {
            let t = latex_to_string(arena, s);
            t.contains(&var_tex) || t == plain_tex
        });
    if clash {
        return (var_tex, body_tex);
    }
    let body_tex = body_tex.replace(&var_tex, &plain_tex);
    (plain_tex, body_tex)
}

/// Is `name` the name of a Greek letter (`mu`, `Omega`)?
pub(crate) fn is_greek_name(name: &str) -> bool {
    GREEK_LETTERS.contains(&name)
}

/// If `name` is a Greek letter, return `\name`; otherwise None.
fn greek_base(name: &str) -> Option<String> {
    for &g in GREEK_LETTERS {
        if name == g {
            return Some(format!("\\{}", g));
        }
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// Work-stack items
// ═══════════════════════════════════════════════════════════════════════════

/// An item on the LaTeX work-stack.
enum LatexItem {
    /// A literal string to write verbatim.
    Lit(&'static str),
    /// A dynamically-built string to write.
    Owned(String),
    /// An expression that needs to be expanded.
    Expr(ExprId),
}

// ═══════════════════════════════════════════════════════════════════════════
// Core formatting function (iterative)
// ═══════════════════════════════════════════════════════════════════════════

/// Format an expression rooted at `id` as LaTeX into `f`.
///
/// **This function uses an explicit stack — it never recurses.**
pub(crate) fn fmt_latex(arena: &Arena, f: &mut fmt::Formatter<'_>, id: ExprId) -> fmt::Result {
    let mut stack: Vec<LatexItem> = Vec::with_capacity(32);
    stack.push(LatexItem::Expr(id));

    while let Some(item) = stack.pop() {
        match item {
            LatexItem::Lit(s) => write!(f, "{s}")?,
            LatexItem::Owned(s) => write!(f, "{s}")?,
            LatexItem::Expr(eid) => expand_latex(arena, eid, &mut stack),
        }
    }

    Ok(())
}

/// Helper: render an ExprId to a String using `fmt_latex`.
fn latex_to_string(arena: &Arena, id: ExprId) -> String {
    let w = LatexWriter { arena, id };
    format!("{}", w)
}

/// Display wrapper for converting an ExprId to a LaTeX string.
struct LatexWriter<'a> {
    arena: &'a Arena,
    id: ExprId,
}

impl fmt::Display for LatexWriter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_latex(self.arena, f, self.id)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Mul rendering helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Does the printed form of `id`, standing without brackets, show a digit (or
/// a numeric fraction) first?  Behind a number that needs a `\cdot`: up to
/// 0.65 `2*3^x` was `23^{x}`, and `3\frac{1}{2}` is a mixed number.
fn shows_number_first(arena: &Arena, mut id: ExprId) -> bool {
    loop {
        id = match arena.node(id) {
            ExprNode::Num(n) => return !arena.num(*n).is_negative(),
            // A product in a product: only a tree from outside has one.
            ExprNode::Mul(_) => return true,
            ExprNode::Pow(base, exp) => {
                let as_power = arena
                    .as_num(*exp)
                    .is_none_or(|r| !r.is_negative() && (r.is_integer() || !r.numer().is_one()));
                if !as_power
                    || base_needs_brackets(arena, *base)
                    || trig_func_parts(arena, *base).is_some()
                {
                    return false;
                }
                *base
            }
            node => {
                // `n!`, `n!!`, `{x}^{\left(n\right)}`: the operand comes first.
                let operand = match node.func_head().map(|f| f.spec().tex) {
                    Some(Tex::Postfix(_)) => true,
                    Some(Tex::Layout(pieces)) => {
                        let shown = pieces.iter().find(|p| !matches!(p, TexPiece::Lit("{")));
                        matches!(shown, Some(TexPiece::Group(0) | TexPiece::Arg(0)))
                    }
                    _ => false,
                };
                match node.children().first() {
                    Some(&arg) if operand && !postfix_needs_brackets(arena, arg) => arg,
                    _ => return false,
                }
            }
        }
    }
}

/// `id`, in `\left(…\right)` if `brackets`, in output order.
fn bracketed(id: ExprId, brackets: bool, out: &mut Vec<LatexItem>) {
    if brackets {
        out.push(LatexItem::Lit(r"\left("));
        out.push(LatexItem::Expr(id));
        out.push(LatexItem::Lit(r"\right)"));
    } else {
        out.push(LatexItem::Expr(id));
    }
}

/// The base of a power, in brackets where the exponent would be read as that
/// of a part (a bare `x^{a}^{b}` is a LaTeX "double superscript" error).
fn pow_base(arena: &Arena, base: ExprId, out: &mut Vec<LatexItem>) {
    bracketed(base, base_needs_brackets(arena, base), out);
}

/// Push `items`, given in output order, onto the work-stack.
fn push_in_order(items: Vec<LatexItem>, stack: &mut Vec<LatexItem>) {
    stack.extend(items.into_iter().rev());
}

/// Push the body of `\sum`, `\lim`, `\frac{d}{dx}`, in brackets where it
/// would not be read as a whole.
fn push_body(arena: &Arena, body: ExprId, stack: &mut Vec<LatexItem>) {
    let mut out = Vec::new();
    bracketed(body, body_needs_brackets(arena, body), &mut out);
    push_in_order(out, stack);
}

/// A `Mul` node in output order: the sign of the coefficient, a fraction for
/// the negative powers, juxtaposed factors.
fn mul_items(arena: &Arena, children: &[ExprId], out: &mut Vec<LatexItem>) {
    if let [first, rest @ ..] = children
        && !rest.is_empty()
        && let Some(c) = arena.as_num(*first)
    {
        if c.is_negative() {
            out.push(LatexItem::Lit("-"));
        }
        return product_items(arena, &c.abs(), rest, !c.is_negative(), out);
    }
    product_items(arena, &Rational::one(), children, true, out);
}

/// `coefficient · factors` in output order, for a coefficient that is not
/// negative.  `first`: nothing stands before the product (no minus sign).
fn product_items(
    arena: &Arena,
    coefficient: &Q,
    factors: &[ExprId],
    first: bool,
    out: &mut Vec<LatexItem>,
) {
    let (denominator, numerator): (Vec<ExprId>, Vec<ExprId>) = factors
        .iter()
        .partition(|&&f| extract_negative_power(arena, f).is_some());
    let fraction = !denominator.is_empty();
    let (above, below) = match (fraction, coefficient.is_one()) {
        (_, true) => (None, None),
        (false, false) => (Some(render_num_value(coefficient)), None),
        (true, false) => (
            (!coefficient.numer().is_one()).then(|| coefficient.numer().to_string()),
            (!coefficient.is_integer()).then(|| coefficient.denom().to_string()),
        ),
    };
    if fraction {
        out.push(LatexItem::Lit(r"\frac{"));
    }
    // ── Numerator ──────────────────────────────────────────────
    if above.is_none() && numerator.is_empty() {
        out.push(LatexItem::Lit("1"));
    }
    let leads = above.is_none() && (first || fraction);
    // Whether the factor before is a whole number.
    let mut after_number = above.as_ref().map(|_| fraction || coefficient.is_integer());
    out.extend(above.map(LatexItem::Owned));
    for (i, &factor) in numerator.iter().enumerate() {
        let brackets =
            factor_needs_brackets(arena, factor, i == 0 && leads, i + 1 == numerator.len());
        match after_number {
            None => {}
            Some(true) if !brackets && shows_number_first(arena, factor) => {
                out.push(LatexItem::Lit(r" \cdot "));
            }
            Some(true) => {}
            Some(false) => out.push(LatexItem::Lit(" ")),
        }
        bracketed(factor, brackets, out);
        after_number = Some(!brackets && arena.as_num(factor).is_some_and(|r| r.is_integer()));
    }
    if !fraction {
        return;
    }
    // ── Denominator ────────────────────────────────────────────
    out.push(LatexItem::Lit("}{"));
    let mut after_number = below.as_ref().map(|_| true);
    out.extend(below.map(LatexItem::Owned));
    for &factor in &denominator {
        let Some((base, exponent)) = extract_negative_power(arena, factor) else {
            continue;
        };
        let root = exponent == r"\frac{1}{2}";
        let alone = denominator.len() == 1 && after_number.is_none();
        let brackets = match exponent.as_str() {
            _ if root => false,
            "1" => denominator_needs_brackets(arena, base, alone),
            _ => base_needs_brackets(arena, base),
        };
        match after_number {
            None => {}
            Some(true) if !root && !brackets && shows_number_first(arena, base) => {
                out.push(LatexItem::Lit(r" \cdot "));
            }
            Some(true) => {}
            Some(false) => out.push(LatexItem::Lit(" ")),
        }
        if root {
            // b^(-1/2) → …/\sqrt{b}, as the plain-text printer does.
            out.push(LatexItem::Lit(r"\sqrt{"));
            out.push(LatexItem::Expr(base));
            out.push(LatexItem::Lit("}"));
        } else {
            bracketed(base, brackets, out);
            if exponent != "1" {
                out.push(LatexItem::Owned(format!("^{{{exponent}}}")));
            }
        }
        after_number = Some(
            !root
                && !brackets
                && exponent == "1"
                && arena.as_num(base).is_some_and(|r| r.is_integer()),
        );
    }
    out.push(LatexItem::Lit("}"));
}

/// A sum in output order: the terms sorted for display, the negative ones as
/// subtractions.
fn add_items(arena: &Arena, children: &[ExprId], out: &mut Vec<LatexItem>) {
    if children.is_empty() {
        out.push(LatexItem::Lit("0"));
        return;
    }
    let mut order: SmallVec<[ExprId; 6]> = SmallVec::from_slice(children);
    order.sort_by_key(|a| display_sort_key(arena, *a));
    for (i, &child) in order.iter().enumerate() {
        let minus = LatexItem::Lit(if i == 0 { "-" } else { " - " });
        match arena.node(child) {
            ExprNode::Neg(inner) => {
                out.push(minus);
                bracketed(*inner, matches!(arena.node(*inner), ExprNode::Add(_)), out);
            }
            ExprNode::Mul(factors)
                if is_neg_one_mul(arena, child) || is_neg_coeff_mul(arena, child) =>
            {
                out.push(minus);
                let c = arena
                    .as_num(factors[0])
                    .map_or_else(Rational::one, |c| c.abs());
                product_items(arena, &c, &factors[1..], false, out);
            }
            ExprNode::NegInfinity => {
                out.push(minus);
                out.push(LatexItem::Lit(r"\infty"));
            }
            ExprNode::Num(n) if arena.num(*n).is_negative() => {
                out.push(minus);
                out.push(LatexItem::Owned(render_num_value(&arena.num(*n).abs())));
            }
            _ => {
                if i > 0 {
                    out.push(LatexItem::Lit(" + "));
                }
                out.push(LatexItem::Expr(child));
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Number rendering helper
// ═══════════════════════════════════════════════════════════════════════════

/// Render a rational number to LaTeX.
fn render_num_value(r: &Q) -> String {
    if r.is_integer() {
        format!("{}", r.numer())
    } else if r.numer().is_negative() {
        format!("-\\frac{{{}}}{{{}}}", -r.numer(), r.denom())
    } else {
        format!("\\frac{{{}}}{{{}}}", r.numer(), r.denom())
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Node expansion
// ═══════════════════════════════════════════════════════════════════════════

/// If `id` is a trigonometric or hyperbolic function node or an inverse of
/// one, return (`\funcname`, arg): the functions whose powers print as
/// `\sin^{n}\left(x\right)`.  The head is the `tex` facet's (up to 0.59 a
/// second list of the twelve heads).
fn trig_func_parts(arena: &Arena, id: ExprId) -> Option<(&'static str, ExprId)> {
    let node = arena.node(id);
    let f = node.func_head()?;
    match f.elementary()? {
        Elementary::Trig
        | Elementary::InverseTrig
        | Elementary::Hyperbolic
        | Elementary::InverseHyperbolic => {}
        Elementary::Exp | Elementary::Ln => return None,
    }
    match (f.spec().tex, node.children().as_slice()) {
        (Tex::Call(head), &[arg]) => Some((head, arg)),
        _ => None,
    }
}

/// Push `head\left(args[0], args[1], …\right)` (reverse order).
fn push_latex_call(head: &str, args: &[ExprId], stack: &mut Vec<LatexItem>) {
    stack.push(LatexItem::Lit(r"\right)"));
    for (i, &arg) in args.iter().enumerate().rev() {
        stack.push(LatexItem::Expr(arg));
        if i > 0 {
            stack.push(LatexItem::Lit(", "));
        }
    }
    stack.push(LatexItem::Owned(format!("{head}\\left(")));
}

/// LaTeX for a function of the `funcs!` table (a node matched by
/// `func_nodes!()`), from its `tex` facet: `\sin\left(x\right)`,
/// `\left|x\right|`, `\binom{n}{k}`, `n!`, and SymPy's notations for the
/// library functions (`\operatorname{erfi}`, `\operatorname{E}_{n}`,
/// `J_{\nu}\left(x\right)`, `T_{n}\left(x\right)`, `F_{n}`,
/// `{x}^{\left(n\right)}`, `F\left(\phi\middle| m\right)`, …).  Up to 0.59
/// only the library and internal functions were rendered from the facet;
/// each node-backed function had an arm that repeated its layout.
///
/// A library or internal node whose argument count its function does not
/// accept (no constructor builds one) prints as a call under its name.
fn push_func_latex(arena: &Arena, node: &ExprNode, stack: &mut Vec<LatexItem>) {
    // `func_nodes!()` is exactly the nodes that have a head.
    let Some(f) = node.func_head() else {
        return;
    };
    let args = node.children();
    if !push_tex_facet(arena, f, &args, stack) {
        push_latex_call(f.spec().name, &args, stack);
    }
}

/// Push the `tex` layout of `name(args)`.  Returns `false` (pushing
/// nothing) for a library or internal call of the wrong arity and for a
/// layout that names an argument the call does not have.  A node-backed
/// function has the argument count of its variant, and `min`/`max` print
/// as `\min\left(…\right)` whatever their count.
fn push_tex_facet(arena: &Arena, name: Func, args: &[ExprId], stack: &mut Vec<LatexItem>) -> bool {
    if name.family() != Family::Node && !name.spec().arity.accepts(args.len()) {
        return false;
    }
    let group = |stack: &mut Vec<LatexItem>, arg: ExprId| {
        if !postfix_needs_brackets(arena, arg) {
            stack.push(LatexItem::Expr(arg));
        } else {
            stack.push(LatexItem::Lit(r"\right)"));
            stack.push(LatexItem::Expr(arg));
            stack.push(LatexItem::Lit(r"\left("));
        }
    };
    let tex = name.spec().tex;
    if let Tex::Layout(pieces) = tex
        && pieces.iter().any(|p| match *p {
            TexPiece::Arg(i) | TexPiece::Group(i) => usize::from(i) >= args.len(),
            TexPiece::Lit(_) => false,
        })
    {
        return false;
    }
    match tex {
        Tex::Call(head) => push_latex_call(head, args, stack),
        Tex::Layout(pieces) => {
            for piece in pieces.iter().rev() {
                match *piece {
                    TexPiece::Lit(s) => stack.push(LatexItem::Lit(s)),
                    TexPiece::Arg(i) => stack.push(LatexItem::Expr(args[usize::from(i)])),
                    TexPiece::Group(i) => group(stack, args[usize::from(i)]),
                }
            }
        }
        Tex::Postfix(op) => {
            let [arg] = args else {
                return false;
            };
            stack.push(LatexItem::Lit(op));
            group(stack, *arg);
        }
    }
    true
}

/// Expand a single expression node into LaTeX work items on the stack.
///
/// Items are pushed in **reverse** display order so that popping
/// yields left-to-right output.
fn expand_latex(arena: &Arena, id: ExprId, stack: &mut Vec<LatexItem>) {
    let node = arena.node(id).clone();

    match node {
        // ── Atoms ──────────────────────────────────────────────────
        ExprNode::Num(nid) => {
            let r = arena.num(nid);
            stack.push(LatexItem::Owned(render_num_value(r)));
        }

        ExprNode::Symbol(sid) => {
            let name = arena.symbol_name(sid);
            stack.push(LatexItem::Owned(symbol_to_latex(name)));
        }

        ExprNode::Pi => stack.push(LatexItem::Lit(r"\pi")),
        ExprNode::E => stack.push(LatexItem::Lit("e")),
        ExprNode::ImaginaryUnit => stack.push(LatexItem::Lit("i")),
        ExprNode::EulerGamma => stack.push(LatexItem::Lit(r"\gamma")),
        ExprNode::Catalan => stack.push(LatexItem::Lit("G")),
        ExprNode::GoldenRatio => stack.push(LatexItem::Lit(r"\phi")),
        ExprNode::PhysicalConstant(name_id, _) => {
            stack.push(LatexItem::Owned(symbol_to_latex(
                arena.symbol_name(name_id),
            )));
        }
        ExprNode::Infinity => stack.push(LatexItem::Lit(r"\infty")),
        ExprNode::NegInfinity => stack.push(LatexItem::Lit(r"-\infty")),
        ExprNode::ComplexInfinity => stack.push(LatexItem::Lit(r"\tilde{\infty}")),
        ExprNode::NaN => stack.push(LatexItem::Lit(r"\text{NaN}")),

        // ── Add ────────────────────────────────────────────────────
        //
        // The terms are sorted, and the negative ones are subtracted.
        ExprNode::Add(ref children) => {
            let mut out = Vec::new();
            add_items(arena, children, &mut out);
            push_in_order(out, stack);
        }

        // ── Mul ────────────────────────────────────────────────────
        ExprNode::Mul(ref children) => {
            let mut out = Vec::new();
            mul_items(arena, children, &mut out);
            push_in_order(out, stack);
        }

        // ── Pow ────────────────────────────────────────────────────
        ExprNode::Pow(base, exp) => {
            // Special case: exp = 1/2 → \sqrt{base}
            if let ExprNode::Num(nid) = arena.node(exp) {
                let r = arena.num(*nid);
                if *r == Rational::from_parts(Integer::from(1), Integer::from(2)) {
                    stack.push(LatexItem::Lit("}"));
                    stack.push(LatexItem::Expr(base));
                    stack.push(LatexItem::Lit(r"\sqrt{"));
                    return;
                }
                // exp = 1/3 → \sqrt[3]{base}
                if *r == Rational::from_parts(Integer::from(1), Integer::from(3)) {
                    stack.push(LatexItem::Lit("}"));
                    stack.push(LatexItem::Expr(base));
                    stack.push(LatexItem::Lit(r"\sqrt[3]{"));
                    return;
                }
                // exp = 1/n → \sqrt[n]{base}
                if !r.is_integer() && !r.is_negative() && *r.numer() == 1 {
                    let n = r.denom();
                    stack.push(LatexItem::Lit("}"));
                    stack.push(LatexItem::Expr(base));
                    stack.push(LatexItem::Owned(format!("\\sqrt[{}]{{", n)));
                    return;
                }
                // exp = -1/2 → \frac{1}{\sqrt{base}}
                if *r == Rational::from_parts(Integer::from(-1), Integer::from(2)) {
                    stack.push(LatexItem::Lit("}}"));
                    stack.push(LatexItem::Expr(base));
                    stack.push(LatexItem::Lit(r"\frac{1}{\sqrt{"));
                    return;
                }
                // exp = -1 → \frac{1}{base}
                if *r == -1 {
                    let mut out = vec![LatexItem::Lit(r"\frac{1}{")];
                    bracketed(
                        base,
                        denominator_needs_brackets(arena, base, true),
                        &mut out,
                    );
                    out.push(LatexItem::Lit("}"));
                    push_in_order(out, stack);
                    return;
                }
                // exp = -n (negative integer, not -1) → \frac{1}{base^{n}}
                if r.is_integer() && r.is_negative() {
                    let pos_n = -r.numer();
                    let mut out = vec![LatexItem::Lit(r"\frac{1}{")];
                    pow_base(arena, base, &mut out);
                    out.push(LatexItem::Owned(format!("^{{{pos_n}}}}}")));
                    push_in_order(out, stack);
                    return;
                }
            }

            // Trig function power: sin(x)^n → \sin^{n}\left(x\right)
            if let Some((func_name, arg)) = trig_func_parts(arena, base) {
                stack.push(LatexItem::Lit(r"\right)"));
                stack.push(LatexItem::Expr(arg));
                stack.push(LatexItem::Lit(r"}\left("));
                stack.push(LatexItem::Expr(exp));
                stack.push(LatexItem::Owned(format!("{}^{{", func_name)));
                return;
            }

            // General case: base^{exp}
            let mut out = Vec::new();
            pow_base(arena, base, &mut out);
            out.push(LatexItem::Lit("^{"));
            out.push(LatexItem::Expr(exp));
            out.push(LatexItem::Lit("}"));
            push_in_order(out, stack);
        }

        // ── Neg ────────────────────────────────────────────────────
        ExprNode::Neg(inner) => {
            if matches!(arena.node(inner), ExprNode::Add(_)) {
                stack.push(LatexItem::Lit(r"\right)"));
                stack.push(LatexItem::Expr(inner));
                stack.push(LatexItem::Lit(r"-\left("));
            } else {
                stack.push(LatexItem::Expr(inner));
                stack.push(LatexItem::Lit("-"));
            }
        }

        // ── Functions of the `funcs!` table: the `tex` facet ───────
        func_nodes!() => push_func_latex(arena, &node, stack),

        // ── Sum / Product ──────────────────────────────────────────
        ExprNode::Sum(body, var, lo, hi) => {
            push_body(arena, body, stack);
            stack.push(LatexItem::Lit("} "));
            stack.push(LatexItem::Expr(hi));
            stack.push(LatexItem::Lit("}^{"));
            stack.push(LatexItem::Expr(lo));
            stack.push(LatexItem::Lit("="));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\sum_{"));
        }
        ExprNode::Product_(body, var, lo, hi) => {
            push_body(arena, body, stack);
            stack.push(LatexItem::Lit("} "));
            stack.push(LatexItem::Expr(hi));
            stack.push(LatexItem::Lit("}^{"));
            stack.push(LatexItem::Expr(lo));
            stack.push(LatexItem::Lit("="));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\prod_{"));
        }

        // ── Derivative: \frac{d}{dvar} body ───────────────────────
        ExprNode::Derivative(body, var) => {
            push_body(arena, body, stack);
            stack.push(LatexItem::Lit("} "));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\frac{d}{d"));
        }

        // ── Integral: \int body \, dvar ───────────────────────────
        ExprNode::Integral(body, var) => {
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\, d"));
            stack.push(LatexItem::Expr(body));
            stack.push(LatexItem::Lit(r"\int "));
        }

        // ── DefiniteIntegral: \int_{lo}^{hi} body \, dvar ────────────
        ExprNode::DefiniteIntegral(body, var, lo, hi) => {
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\, d"));
            stack.push(LatexItem::Expr(body));
            stack.push(LatexItem::Lit("} "));
            stack.push(LatexItem::Expr(hi));
            stack.push(LatexItem::Lit("}^{"));
            stack.push(LatexItem::Expr(lo));
            stack.push(LatexItem::Lit(r"\int_{"));
        }

        // ── Limit: \lim_{var \to point} body ──────────────────────
        // A one-sided limit (`limit::unevaluated_limit`): `point^{-}`,
        // `point^{+}`, the point in parentheses unless it is a symbol or a
        // non-negative integer.
        ExprNode::Limit(body, var, point) => {
            let (point, side) = crate::calculus::limit::limit_approach(arena, point);
            let mark = match side {
                crate::calculus::limit::Direction::Left => Some("^{-}"),
                crate::calculus::limit::Direction::Right => Some("^{+}"),
                crate::calculus::limit::Direction::Both => None,
            };
            let bare = matches!(arena.node(point), ExprNode::Symbol(_))
                || arena
                    .as_num(point)
                    .is_some_and(|q| q.is_integer() && !q.is_negative());
            push_body(arena, body, stack);
            stack.push(LatexItem::Lit("} "));
            if let Some(mark) = mark {
                stack.push(LatexItem::Lit(mark));
                if !bare {
                    stack.push(LatexItem::Lit(r"\right)"));
                }
            }
            stack.push(LatexItem::Expr(point));
            if mark.is_some() && !bare {
                stack.push(LatexItem::Lit(r"\left("));
            }
            stack.push(LatexItem::Lit(r" \to "));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\lim_{"));
        }

        // ── Series ─────────────────────────────────────────────────
        ExprNode::Series(body, var, point, order) => {
            stack.push(LatexItem::Lit(r"\right)"));
            stack.push(LatexItem::Expr(order));
            stack.push(LatexItem::Lit(", "));
            stack.push(LatexItem::Expr(point));
            stack.push(LatexItem::Lit(", "));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(", "));
            stack.push(LatexItem::Expr(body));
            stack.push(LatexItem::Lit(r"\operatorname{Series}\left("));
        }

        // ── Laplace Transform: \mathcal{L}\left\{body\right\} ────
        // with both variables, `\mathcal{L}_{t}\left\{f\right\}\left(s\right)`:
        // up to 0.65 neither was written.
        ExprNode::LaplaceTransform(body, t, s) => {
            stack.push(LatexItem::Lit(r"\right)"));
            stack.push(LatexItem::Expr(s));
            stack.push(LatexItem::Lit(r"\right\}\left("));
            stack.push(LatexItem::Expr(body));
            stack.push(LatexItem::Lit(r"}\left\{"));
            stack.push(LatexItem::Expr(t));
            stack.push(LatexItem::Lit(r"\mathcal{L}_{"));
        }

        // ── Inverse Laplace Transform ──────────────────────────────
        ExprNode::InverseLaplaceTransform(body, s, t) => {
            stack.push(LatexItem::Lit(r"\right)"));
            stack.push(LatexItem::Expr(t));
            stack.push(LatexItem::Lit(r"\right\}\left("));
            stack.push(LatexItem::Expr(body));
            stack.push(LatexItem::Lit(r"}\left\{"));
            stack.push(LatexItem::Expr(s));
            stack.push(LatexItem::Lit(r"\mathcal{L}^{-1}_{"));
        }

        // ── Residue: \operatorname{Res}_{var=point} body ──────────
        ExprNode::Residue(body, var, point) => {
            push_body(arena, body, stack);
            stack.push(LatexItem::Lit("} "));
            stack.push(LatexItem::Expr(point));
            stack.push(LatexItem::Lit("="));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\operatorname{Res}_{"));
        }

        // ── RootOf ─────────────────────────────────────────────────
        ExprNode::RootOf(poly, var, index) => {
            stack.push(LatexItem::Lit(r"\right)"));
            stack.push(LatexItem::Expr(index));
            stack.push(LatexItem::Lit(", "));
            if crate::base::walk::root_of_implied_var(arena, poly) != Some(var) {
                stack.push(LatexItem::Expr(var));
                stack.push(LatexItem::Lit(", "));
            }
            stack.push(LatexItem::Expr(poly));
            stack.push(LatexItem::Lit(r"\operatorname{RootOf}\left("));
        }

        // ── Subs: \left. body \right|_{var=point} (SymPy's notation) ──
        ExprNode::Subs(body, var, point) => {
            stack.push(LatexItem::Lit("}"));
            stack.push(LatexItem::Expr(point));
            stack.push(LatexItem::Lit("="));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r" \right|_{"));
            stack.push(LatexItem::Expr(body));
            stack.push(LatexItem::Lit(r"\left. "));
        }

        // ── DSolve ─────────────────────────────────────────────────
        ExprNode::DSolve(expr, func, var) => {
            stack.push(LatexItem::Lit(r"\right)"));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(", "));
            stack.push(LatexItem::Expr(func));
            stack.push(LatexItem::Lit(", "));
            stack.push(LatexItem::Expr(expr));
            stack.push(LatexItem::Lit(r"\operatorname{DSolve}\left("));
        }

        // ── RootSum ────────────────────────────────────────────────
        // Display as: \operatorname{RootSum}\left(poly,\, sumvar \mapsto body\right)
        ExprNode::RootSum(poly, body, sumvar) => {
            stack.push(LatexItem::Lit(r"\right)"));
            stack.push(LatexItem::Expr(body));
            stack.push(LatexItem::Lit(r" \mapsto "));
            stack.push(LatexItem::Expr(sumvar));
            stack.push(LatexItem::Lit(r",\, "));
            stack.push(LatexItem::Expr(poly));
            stack.push(LatexItem::Lit(r"\operatorname{RootSum}\left("));
        }

        // ── ConditionSet: \left\{var \mid condition\right\} ───────
        ExprNode::ConditionSet(var, condition) => {
            stack.push(LatexItem::Lit(r"\right\}"));
            stack.push(LatexItem::Expr(condition));
            stack.push(LatexItem::Lit(r" \mid "));
            stack.push(LatexItem::Expr(var));
            stack.push(LatexItem::Lit(r"\left\{"));
        }

        // ── ImageSet: \left\{body \mid var \in \mathbb{Z}\right\} (SymPy's) ──
        ExprNode::ImageSet(var, body) => {
            let (var_tex, body_tex) = image_set_latex_parts(arena, var, body);
            stack.push(LatexItem::Lit(r" \in \mathbb{Z}\right\}"));
            stack.push(LatexItem::Owned(var_tex));
            stack.push(LatexItem::Lit(r"\; \middle|\; "));
            stack.push(LatexItem::Owned(body_tex));
            stack.push(LatexItem::Lit(r"\left\{"));
        }

        // ── Apply (user-defined function) ──────────────────────────
        ExprNode::Apply(sym_id, ref args) => {
            let name = symbol_to_latex(arena.symbol_name(sym_id));
            let args = args.clone();
            stack.push(LatexItem::Lit(r"\right)"));
            for (i, &arg) in args.iter().enumerate().rev() {
                stack.push(LatexItem::Expr(arg));
                if i > 0 {
                    stack.push(LatexItem::Lit(", "));
                }
            }
            stack.push(LatexItem::Owned(format!("{}\\left(", name)));
        }

        // ── Piecewise ──────────────────────────────────────────────
        ExprNode::Piecewise(ref pieces) => {
            let mut out = vec![LatexItem::Lit("\\begin{cases}\n")];
            for (i, &(val, cond)) in pieces.iter().enumerate() {
                if i > 0 {
                    out.push(LatexItem::Lit(" \\\\\n"));
                }
                out.push(LatexItem::Lit("  "));
                out.push(LatexItem::Expr(val));
                out.push(LatexItem::Lit(r" & \text{if } "));
                out.push(LatexItem::Expr(cond));
            }
            out.push(LatexItem::Lit("\n\\end{cases}"));
            push_in_order(out, stack);
        }

        // ── Boolean atoms ──────────────────────────────────────────
        ExprNode::BoolTrue => stack.push(LatexItem::Lit(r"\text{True}")),
        ExprNode::BoolFalse => stack.push(LatexItem::Lit(r"\text{False}")),

        // ── Relational operators ───────────────────────────────────
        ExprNode::Gt(a, b) => {
            stack.push(LatexItem::Expr(b));
            stack.push(LatexItem::Lit(" > "));
            stack.push(LatexItem::Expr(a));
        }
        ExprNode::Ge(a, b) => {
            stack.push(LatexItem::Expr(b));
            stack.push(LatexItem::Lit(r" \geq "));
            stack.push(LatexItem::Expr(a));
        }
        ExprNode::Eq_(a, b) => {
            stack.push(LatexItem::Expr(b));
            stack.push(LatexItem::Lit(" = "));
            stack.push(LatexItem::Expr(a));
        }
        ExprNode::Ne(a, b) => {
            stack.push(LatexItem::Expr(b));
            stack.push(LatexItem::Lit(r" \neq "));
            stack.push(LatexItem::Expr(a));
        }

        // ── Logical connectives ────────────────────────────────────
        ExprNode::And(ref children) => {
            let children = children.clone();
            for (i, &child) in children.iter().enumerate().rev() {
                push_operand(arena, child, stack);
                if i > 0 {
                    stack.push(LatexItem::Lit(r" \land "));
                }
            }
        }
        ExprNode::Or(ref children) => {
            let children = children.clone();
            for (i, &child) in children.iter().enumerate().rev() {
                push_operand(arena, child, stack);
                if i > 0 {
                    stack.push(LatexItem::Lit(r" \lor "));
                }
            }
        }
        ExprNode::Not(x) => {
            push_operand(arena, x, stack);
            stack.push(LatexItem::Lit(r"\lnot "));
        }

        // ── Set atoms ──────────────────────────────────────────────
        ExprNode::EmptySet => stack.push(LatexItem::Lit(r"\emptyset")),
        // Every value, real or not (up to 0.65 the \mathbb{R} of the real line).
        ExprNode::UniversalSet => stack.push(LatexItem::Lit(r"\mathbb{U}")),

        // ── Set constructors — fallback to Display ─────────────────
        ExprNode::Interval(a, b, kind) => {
            let left = if kind.lower_open() { "(" } else { "[" };
            let right = if kind.upper_open() { ")" } else { "]" };
            let out = vec![
                LatexItem::Lit(left),
                LatexItem::Expr(a),
                LatexItem::Lit(", "),
                LatexItem::Expr(b),
                LatexItem::Lit(right),
            ];
            push_in_order(out, stack);
        }

        ExprNode::FiniteSet(ref elems) => {
            let elems = elems.clone();
            stack.push(LatexItem::Lit("\\}"));
            for (i, &elem) in elems.iter().enumerate().rev() {
                stack.push(LatexItem::Expr(elem));
                if i > 0 {
                    stack.push(LatexItem::Lit(", "));
                }
            }
            stack.push(LatexItem::Lit("\\{"));
        }

        ExprNode::SetUnion(ref sets) => {
            let sets = sets.clone();
            for (i, &set) in sets.iter().enumerate().rev() {
                push_latex_set_operand(arena, set, stack);
                if i > 0 {
                    stack.push(LatexItem::Lit(r" \cup "));
                }
            }
        }

        ExprNode::SetIntersection(ref sets) => {
            let sets = sets.clone();
            for (i, &set) in sets.iter().enumerate().rev() {
                push_latex_set_operand(arena, set, stack);
                if i > 0 {
                    stack.push(LatexItem::Lit(r" \cap "));
                }
            }
        }

        ExprNode::SetComplement(a, b) => {
            push_latex_set_operand(arena, b, stack);
            stack.push(LatexItem::Lit(r" \setminus "));
            push_latex_set_operand(arena, a, stack);
        }
    }
}

/// Push an operand of `\land`, `\lor` or `\lnot`, in brackets when it is one
/// of the first two: up to 0.65 `(a | b) & c` was `a \lor b \land c`.
fn push_operand(arena: &Arena, id: ExprId, stack: &mut Vec<LatexItem>) {
    if matches!(arena.node(id), ExprNode::And(_) | ExprNode::Or(_)) {
        stack.push(LatexItem::Lit(r"\right)"));
        stack.push(LatexItem::Expr(id));
        stack.push(LatexItem::Lit(r"\left("));
    } else {
        stack.push(LatexItem::Expr(id));
    }
}

/// Push an operand of `\cup`, `\cap` or `\setminus`, in parentheses when it
/// is itself one of them (as in the plain-text display).
fn push_latex_set_operand(arena: &Arena, set: ExprId, stack: &mut Vec<LatexItem>) {
    if matches!(
        arena.node(set),
        ExprNode::SetUnion(_) | ExprNode::SetIntersection(_) | ExprNode::SetComplement(..)
    ) {
        stack.push(LatexItem::Lit(r"\right)"));
        stack.push(LatexItem::Expr(set));
        stack.push(LatexItem::Lit(r"\left("));
    } else {
        stack.push(LatexItem::Expr(set));
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Public API on Expr<S>
// ═══════════════════════════════════════════════════════════════════════════

impl<S: Sort> Expr<S> {
    /// Render this expression as a LaTeX math string (no delimiters).
    ///
    /// Uses direct `ExprNode` matching for robustness.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// assert_eq!(x.powi(2).to_latex(), r"x^{2}");
    /// assert_eq!(x.sin().to_latex(), r"\sin\left(x\right)");
    /// ```
    ///
    /// A shared part is written at every occurrence.  A formula of more than
    /// 10,000,000 nodes written out gives a `\text{…}` that says so instead.
    pub fn to_latex(&self) -> String {
        let inner = self.inner.read();
        if let Some(size) = beyond_print(&inner.arena, &[self.raw_id()]) {
            let note = oversize_note(&inner.arena, self.raw_id(), size);
            return format!("\\text{{{note}}}");
        }
        let w = LatexWriter {
            arena: &inner.arena,
            id: self.raw_id(),
        };
        format!("{}", w)
    }

    /// Render as an inline LaTeX expression with `$` delimiters.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// assert_eq!(x.to_latex_inline(), "$x$");
    /// ```
    pub fn to_latex_inline(&self) -> String {
        format!("${}$", self.to_latex())
    }

    /// Render as a display LaTeX expression with `$$` delimiters.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// assert_eq!(x.to_latex_display(), "$$x$$");
    /// ```
    pub fn to_latex_display(&self) -> String {
        format!("$${}$$", self.to_latex())
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    // ── Number tests ───────────────────────────────────────────────

    #[test]
    fn latex_integer() {
        assert_eq!(crate::api::context::Context::new().int(42).to_latex(), "42");
    }

    #[test]
    fn latex_zero() {
        assert_eq!(crate::api::context::Context::new().int(0).to_latex(), "0");
    }

    #[test]
    fn latex_negative_integer() {
        let neg = crate::api::context::Context::new().int(-3);
        let latex = neg.to_latex();
        assert!(latex == "-3", "got: {latex}");
    }

    #[test]
    fn latex_fraction() {
        let half = crate::api::context::Context::new().rational(1, 2);
        assert_eq!(half.to_latex(), r"\frac{1}{2}");
    }

    #[test]
    fn latex_negative_fraction() {
        let neg_frac = crate::api::context::Context::new().rational(-5, 7);
        let latex = neg_frac.to_latex();
        assert!(
            latex == r"-\frac{5}{7}" || latex == r"\frac{-5}{7}",
            "got: {latex}"
        );
    }

    // ── Symbol tests ───────────────────────────────────────────────

    #[test]
    fn latex_symbol() {
        assert_eq!(
            crate::api::context::Context::new().symbol("x").to_latex(),
            "x"
        );
    }

    #[test]
    fn latex_symbol_multichar() {
        assert_eq!(
            crate::api::context::Context::new().symbol("foo").to_latex(),
            "foo"
        );
    }

    #[test]
    fn latex_greek_theta() {
        assert_eq!(
            crate::api::context::Context::new()
                .symbol("theta")
                .to_latex(),
            r"\theta"
        );
    }

    #[test]
    fn latex_greek_alpha() {
        assert_eq!(
            crate::api::context::Context::new()
                .symbol("alpha")
                .to_latex(),
            r"\alpha"
        );
    }

    #[test]
    fn latex_greek_omega() {
        assert_eq!(
            crate::api::context::Context::new()
                .symbol("omega")
                .to_latex(),
            r"\omega"
        );
    }

    #[test]
    fn latex_greek_lambda() {
        assert_eq!(
            crate::api::context::Context::new()
                .symbol("lambda")
                .to_latex(),
            r"\lambda"
        );
    }

    #[test]
    fn latex_symbol_subscript() {
        let x1 = crate::api::context::Context::new().symbol("x_1");
        assert_eq!(x1.to_latex(), "x_{1}");
    }

    // ── Constant tests ─────────────────────────────────────────────

    #[test]
    fn latex_pi() {
        assert_eq!(crate::api::context::Context::new().pi().to_latex(), r"\pi");
    }

    #[test]
    fn latex_e() {
        assert_eq!(crate::api::context::Context::new().e().to_latex(), "e");
    }

    #[test]
    fn latex_imaginary() {
        assert_eq!(crate::api::context::Context::new().i_unit().to_latex(), "i");
    }

    #[test]
    fn latex_infinity() {
        assert_eq!(
            crate::api::context::Context::new().infinity().to_latex(),
            r"\infty"
        );
    }

    #[test]
    fn latex_neg_infinity() {
        assert_eq!(
            crate::api::context::Context::new()
                .neg_infinity()
                .to_latex(),
            r"-\infty"
        );
    }

    // ── Pow tests ──────────────────────────────────────────────────

    #[test]
    fn latex_power() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.powi(2);
        assert_eq!(expr.to_latex(), r"x^{2}");
    }

    #[test]
    fn latex_power_cube() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.powi(3);
        assert_eq!(expr.to_latex(), r"x^{3}");
    }

    #[test]
    fn latex_sqrt() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.sqrt();
        assert_eq!(expr.to_latex(), r"\sqrt{x}");
    }

    #[test]
    fn latex_cbrt() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.cbrt();
        assert_eq!(expr.to_latex(), r"\sqrt[3]{x}");
    }

    #[test]
    fn latex_inverse() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.powi(-1);
        let latex = expr.to_latex();
        assert_eq!(latex, r"\frac{1}{x}");
    }

    // ── Neg tests ──────────────────────────────────────────────────

    #[test]
    fn latex_neg_symbol() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = -&x;
        assert_eq!(expr.to_latex(), "-x");
    }

    // ── Add tests ──────────────────────────────────────────────────

    #[test]
    fn latex_add_simple() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = &x + 1;
        let latex = expr.to_latex();
        assert!(latex == "x + 1" || latex == "1 + x", "got: {latex}");
    }

    #[test]
    fn latex_add_power_and_const() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.powi(2) + 1;
        let latex = expr.to_latex();
        assert!(
            latex == r"x^{2} + 1" || latex == r"1 + x^{2}",
            "got: {latex}"
        );
    }

    // ── Mul tests ──────────────────────────────────────────────────

    #[test]
    fn latex_mul_coefficient() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = &x * 2;
        let latex = expr.to_latex();
        assert!(
            latex == "2 x" || latex == "x \\cdot 2" || latex == "2x",
            "got: {latex}"
        );
    }

    // ── Trig function tests ────────────────────────────────────────

    #[test]
    fn latex_sin() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.sin();
        assert_eq!(expr.to_latex(), r"\sin\left(x\right)");
    }

    #[test]
    fn latex_cos() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.cos();
        assert_eq!(expr.to_latex(), r"\cos\left(x\right)");
    }

    #[test]
    fn latex_tan() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.tan();
        assert_eq!(expr.to_latex(), r"\tan\left(x\right)");
    }

    #[test]
    fn latex_sinh() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.sinh();
        assert_eq!(expr.to_latex(), r"\sinh\left(x\right)");
    }

    #[test]
    fn latex_cosh() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.cosh();
        assert_eq!(expr.to_latex(), r"\cosh\left(x\right)");
    }

    // ── Exp/Ln tests ───────────────────────────────────────────────

    #[test]
    fn latex_exp() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.exp();
        assert_eq!(expr.to_latex(), r"\exp\left(x\right)");
    }

    #[test]
    fn latex_ln() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.ln();
        assert_eq!(expr.to_latex(), r"\ln\left(x\right)");
    }

    // ── Abs test ───────────────────────────────────────────────────

    #[test]
    fn latex_abs() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.abs();
        assert_eq!(expr.to_latex(), r"\left|x\right|");
    }

    // ── Inverse trig ───────────────────────────────────────────────

    #[test]
    fn latex_asin() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.asin();
        assert_eq!(expr.to_latex(), r"\arcsin\left(x\right)");
    }

    #[test]
    fn latex_acos() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.acos();
        assert_eq!(expr.to_latex(), r"\arccos\left(x\right)");
    }

    #[test]
    fn latex_atan() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.atan();
        assert_eq!(expr.to_latex(), r"\arctan\left(x\right)");
    }

    // ── Derivative test ────────────────────────────────────────────

    #[test]
    fn latex_derivative() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.powi(2).formal_diff(&x);
        let latex = expr.to_latex();
        assert_eq!(latex, r"\frac{d}{dx} x^{2}");
    }

    // ── Integral test ──────────────────────────────────────────────

    #[test]
    fn latex_integral() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.sin().sin();
        let integral = expr.integrate(&x);
        let latex = integral.to_latex();
        if integral.expr_type() == crate::api::expr::ExprType::Integral {
            assert!(latex.starts_with(r"\int"), "got: {latex}");
            assert!(latex.ends_with(r"\, dx"), "got: {latex}");
        }
        assert!(!latex.is_empty());
    }

    #[test]
    fn latex_definite_integral() {
        let ctx = crate::api::context::Context::new();
        let x = ctx.symbol("x");
        let node = x.sin().definite_integral_node(&x, &ctx.int(0), &ctx.pi());
        assert_eq!(node.to_latex(), r"\int_{0}^{\pi} \sin\left(x\right)\, dx");
    }

    // ── Compound expressions ───────────────────────────────────────

    #[test]
    fn latex_sin_squared() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.sin().powi(2);
        let latex = expr.to_latex();
        assert_eq!(latex, r"\sin^{2}\left(x\right)");
    }

    #[test]
    fn latex_nested_function() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = x.sin().exp();
        let latex = expr.to_latex();
        assert_eq!(latex, r"\exp\left(\sin\left(x\right)\right)");
    }

    // ── Delimiter tests ────────────────────────────────────────────

    #[test]
    fn latex_inline_delimiters() {
        let x = crate::api::context::Context::new().symbol("x");
        assert_eq!(x.to_latex_inline(), "$x$");
    }

    #[test]
    fn latex_display_delimiters() {
        let x = crate::api::context::Context::new().symbol("x");
        assert_eq!(x.to_latex_display(), "$$x$$");
    }

    // ── Boolean / Relational ───────────────────────────────────────

    #[test]
    fn latex_relational_gt() {
        let ctx = crate::api::context::Context::new();
        let x = ctx.symbol("x");
        let y = ctx.symbol("y");
        let expr = x.gt(&y);
        assert_eq!(expr.to_latex(), "x > y");
    }

    #[test]
    fn latex_relational_eq() {
        let ctx = crate::api::context::Context::new();
        let x = ctx.symbol("x");
        let expr = x.eq_expr(&ctx.int(0));
        assert_eq!(expr.to_latex(), "x = 0");
    }

    // ── Deep expression (stack safety) ─────────────────────────────

    #[test]
    fn latex_deep_expression_no_stack_overflow() {
        let x = crate::api::context::Context::new().symbol("x");
        let mut expr = x.clone();
        for _ in 0..1000 {
            expr = expr.sin();
        }
        let latex = expr.to_latex();
        assert!(latex.starts_with(r"\sin\left("));
        assert!(latex.ends_with(r"\right)"));
    }

    // ── Add with subtraction ───────────────────────────────────────

    #[test]
    fn latex_add_with_neg_term() {
        let ctx = crate::api::context::Context::new();
        let x = ctx.symbol("x");
        let y = ctx.symbol("y");
        let expr = &x - &y;
        let latex = expr.to_latex();
        assert!(latex == "x - y" || latex == "-y + x", "got: {latex}");
    }

    // ── Binomial ───────────────────────────────────────────────────

    #[test]
    fn latex_binomial() {
        let ctx = Context::new();
        let n = ctx.symbol("n");
        let k = ctx.symbol("k");
        let expr = n.binomial(&k);
        let latex = expr.to_latex();
        assert_eq!(latex, r"\binom{n}{k}");
    }

    // ── Factorial ──────────────────────────────────────────────────

    #[test]
    fn latex_factorial() {
        let ctx = Context::new();
        let n = ctx.symbol("n");
        let expr = n.factorial();
        let latex = expr.to_latex();
        assert_eq!(latex, "n!");
    }

    // ── Mul coefficient spacing ────────────────────────────────────

    #[test]
    fn latex_coefficient_no_space() {
        let x = crate::api::context::Context::new().symbol("x");
        let expr = &x * 3; // 3*x
        let latex = expr.to_latex();
        // Should be "3x" — no "\cdot" for integer coefficient times variable
        assert!(
            !latex.contains(r"\cdot"),
            "coefficient times variable shouldn't use cdot: {latex}"
        );
    }

    // ── 0.2 nodes ──────────────────────────────────────────────────────────

    #[test]
    fn latex_named_constants() {
        let ctx = crate::api::context::Context::new();
        assert_eq!(ctx.euler_gamma().to_latex(), r"\gamma");
        assert_eq!(ctx.catalan().to_latex(), "G");
        assert_eq!(ctx.golden_ratio().to_latex(), r"\phi");
    }

    #[test]
    fn latex_complex_nodes() {
        let ctx = crate::api::context::Context::new();
        let z = ctx.symbol("z");
        assert_eq!(z.re().to_latex(), r"\Re\left(z\right)");
        assert_eq!(z.im().to_latex(), r"\Im\left(z\right)");
        assert_eq!(z.conjugate().to_latex(), r"\overline{z}");
        assert_eq!(z.arg().to_latex(), r"\arg\left(z\right)");
        let sum = &z + 1;
        assert_eq!(sum.conjugate().to_latex(), r"\overline{z} + 1");
    }

    #[test]
    fn latex_special_functions() {
        let ctx = crate::api::context::Context::new();
        let x = ctx.symbol("x");
        let n = ctx.symbol("n");
        assert_eq!(x.si().to_latex(), r"\operatorname{Si}\left(x\right)");
        assert_eq!(x.ci().to_latex(), r"\operatorname{Ci}\left(x\right)");
        assert_eq!(x.ei().to_latex(), r"\operatorname{Ei}\left(x\right)");
        assert_eq!(x.li().to_latex(), r"\operatorname{li}\left(x\right)");
        assert_eq!(x.zeta().to_latex(), r"\zeta\left(x\right)");
        assert_eq!(x.polygamma(&n).to_latex(), r"\psi^{(n)}\left(x\right)");
        assert_eq!(x.kronecker_delta(&n).to_latex(), r"\delta_{n x}");
    }
}
