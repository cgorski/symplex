//! Serializable expression tree for interchange.
//!
//! [`ExprTree`] is a standalone, self-contained representation of a
//! symbolic expression that can be serialized to JSON (or any serde
//! format) and deserialized back. It is the primary machine-readable
//! output format for symplex.
//!
//! # Round-trip
//!
//! ```
//! use symplex::prelude::*;
//!
//! let ctx = Context::new();
//! let x = ctx.symbol("x");
//! let expr = &x.powi(2) + &x + 1;
//!
//! // Serialize to tree
//! let tree = expr.to_tree().unwrap();
//!
//! // Serialize to JSON
//! let json = serde_json::to_string(&tree).unwrap();
//!
//! // Deserialize back
//! let tree2: symplex::tree::ExprTree = serde_json::from_str(&json).unwrap();
//!
//! // Convert back to Ex in the same context
//! let expr2 = ctx.from_tree(&tree2);
//! assert_eq!(format!("{expr}"), format!("{expr2}"));
//! ```
//!
//! # What is declared about the symbols
//!
//! A tree holds the names of its symbols, not what is declared about them.
//! [`Declarations`] holds that, and goes beside the tree in a structure of
//! one's own:
//!
//! ```
//! use serde::{Deserialize, Serialize};
//! use symplex::prelude::*;
//! use symplex::tree::{Declarations, ExprTree};
//!
//! #[derive(Serialize, Deserialize)]
//! struct Saved {
//!     note: String,
//!     formula: ExprTree,
//!     symbols: Declarations,
//! }
//!
//! let ctx = Context::new();
//! let x = ctx.symbol_with("x", &[Assumption::Positive])?;
//! let formula = x.sqrt();
//! let saved = Saved {
//!     note: "a root".into(),
//!     formula: formula.to_tree().unwrap(),
//!     symbols: formula.declarations(),
//! };
//! let text = serde_json::to_string(&saved).unwrap();
//!
//! let saved: Saved = serde_json::from_str(&text).unwrap();
//! let other = Context::new();
//! other.declare(&saved.symbols)?; // first, then the tree
//! let root = other.from_tree(&saved.formula);
//! assert_eq!(root.powi(4).sqrt().to_string(), "x");
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! [`to_json`](crate::api::expr::Expr::to_json) and
//! [`from_json`](crate::api::context::Context::from_json) do both in one
//! text.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::base::arena::Arena;
use crate::base::assumptions::{Assumption, Assumptions};
use crate::base::dimension::DimValue;
use crate::base::interval::IntervalKind;
use crate::base::node::{ExprId, ExprNode};
use crate::base::symbol::{BASE_QUANTITIES, Declaration, Measure};
use crate::num::{Integer, Rational};

/// A serializable expression tree.
///
/// This is a standalone tree (not arena-indexed) that can be serialized
/// to JSON or any serde-supported format. Use [`Ex::to_tree()`](crate::api::expr::Ex::to_tree) to
/// convert from an expression handle, and [`Context::from_tree()`](crate::api::context::Context::from_tree) to
/// convert back.
///
/// A format of `serde` writes a tree by calling itself once per level, so a tree of more than
/// 1,000 levels gives an error there; [`Ex::to_json`](crate::api::expr::Ex::to_json) writes one of
/// any depth.
#[derive(Deserialize)]
#[serde(tag = "type")]
pub enum ExprTree {
    /// A rational number with arbitrary-precision numerator and denominator.
    Num {
        /// Numerator as a decimal string.
        numer: String,
        /// Denominator as a decimal string.
        denom: String,
    },
    /// A symbolic variable.
    Symbol {
        /// The variable name.
        name: String,
    },
    /// The constant π.
    Pi,
    /// Euler's number e.
    E,
    /// The imaginary unit i.
    ImaginaryUnit,
    /// The Euler–Mascheroni constant γ.
    EulerGamma,
    /// Catalan's constant G.
    Catalan,
    /// The golden ratio φ.
    GoldenRatio,
    /// A named physical constant with a known exact value.
    PhysicalConstant {
        /// The display name (e.g., "c", "h", "k_B").
        name: String,
        /// The exact value of the constant.
        value: Box<ExprTree>,
    },
    /// Positive infinity.
    Infinity,
    /// Negative infinity.
    NegInfinity,
    /// Complex infinity (undirected).
    ComplexInfinity,
    /// Not-a-number.
    NaN,
    /// A sum of terms.
    Add {
        /// The summands.
        terms: Vec<ExprTree>,
    },
    /// A product of factors.
    Mul {
        /// The multiplicands.
        factors: Vec<ExprTree>,
    },
    /// Exponentiation: base^exp.
    Pow {
        /// The base expression.
        base: Box<ExprTree>,
        /// The exponent expression.
        exp: Box<ExprTree>,
    },
    /// Negation: -inner.
    Neg {
        /// The negated expression.
        inner: Box<ExprTree>,
    },
    /// Sine.
    Sin {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Cosine.
    Cos {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Tangent.
    Tan {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Natural exponential.
    Exp {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Natural logarithm.
    Ln {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Square root.
    Sqrt {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Absolute value.
    Abs {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Inverse sine.
    Asin {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Inverse cosine.
    Acos {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Inverse tangent.
    Atan {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Two-argument arctangent: atan2(y, x).
    Atan2 {
        /// The y coordinate.
        y: Box<ExprTree>,
        /// The x coordinate.
        x: Box<ExprTree>,
    },
    /// Hyperbolic sine.
    Sinh {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Hyperbolic cosine.
    Cosh {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Hyperbolic tangent.
    Tanh {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Inverse hyperbolic sine.
    Asinh {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Inverse hyperbolic cosine.
    Acosh {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Inverse hyperbolic tangent.
    Atanh {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Sign function: 1 if positive, -1 if negative, 0 if zero.
    Sign {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Heaviside step function: H(x) = 0 for x<0, 1/2 for x=0, 1 for x>0.
    Heaviside {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Dirac delta distribution: δ(x) = 0 for x≠0, symbolic at x=0.
    DiracDelta {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Gamma function: Γ(x).
    Gamma {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Log-gamma function: ln(Γ(x)).
    LogGamma {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Digamma function: ψ(x) = Γ'(x)/Γ(x).
    Digamma {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Error function: erf(x).
    Erf {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Complementary error function: erfc(x) = 1 - erf(x).
    Erfc {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Lambert W function (principal branch): W(x)·exp(W(x)) = x.  The
    /// other branches `W_k(x)` are `Apply { name: "lambertw", args: [x, k] }`.
    LambertW {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Beta function: B(a, b) = Γ(a)Γ(b)/Γ(a+b).
    Beta {
        /// First parameter.
        a: Box<ExprTree>,
        /// Second parameter.
        b: Box<ExprTree>,
    },
    /// Real part: re(z).
    Re {
        /// The complex argument.
        arg: Box<ExprTree>,
    },
    /// Imaginary part: im(z).
    Im {
        /// The complex argument.
        arg: Box<ExprTree>,
    },
    /// Complex conjugate.
    Conjugate {
        /// The complex argument.
        arg: Box<ExprTree>,
    },
    /// Principal complex argument arg(z) ∈ (−π, π].
    Arg {
        /// The complex argument.
        arg: Box<ExprTree>,
    },
    /// Sine integral Si(x).
    Si {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Cosine integral Ci(x).
    Ci {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Exponential integral Ei(x).
    Ei {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Logarithmic integral li(x).
    Li {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Riemann zeta function ζ(s).
    Zeta {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Polygamma function ψ⁽ⁿ⁾(x).
    Polygamma {
        /// The derivative order n.
        n: Box<ExprTree>,
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Kronecker delta δᵢⱼ.
    KroneckerDelta {
        /// First index.
        i: Box<ExprTree>,
        /// Second index.
        j: Box<ExprTree>,
    },
    /// Floor function: greatest integer <= x.
    Floor {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// Ceiling function: least integer >= x.
    Ceiling {
        /// The function argument.
        arg: Box<ExprTree>,
    },
    /// N-ary minimum.
    Min {
        /// The candidate expressions.
        args: Vec<ExprTree>,
    },
    /// N-ary maximum.
    Max {
        /// The candidate expressions.
        args: Vec<ExprTree>,
    },
    /// Boolean true.
    BoolTrue,
    /// Boolean false.
    BoolFalse,
    /// Greater than: lhs > rhs.
    Gt {
        /// Left operand.
        lhs: Box<ExprTree>,
        /// Right operand.
        rhs: Box<ExprTree>,
    },
    /// Greater than or equal: lhs >= rhs.
    Ge {
        /// Left operand.
        lhs: Box<ExprTree>,
        /// Right operand.
        rhs: Box<ExprTree>,
    },
    /// Mathematical equality test: lhs == rhs.
    Eq_ {
        /// Left operand.
        lhs: Box<ExprTree>,
        /// Right operand.
        rhs: Box<ExprTree>,
    },
    /// Not equal: lhs != rhs.
    Ne {
        /// Left operand.
        lhs: Box<ExprTree>,
        /// Right operand.
        rhs: Box<ExprTree>,
    },
    /// Logical conjunction (n-ary).
    And {
        /// The conjuncts.
        args: Vec<ExprTree>,
    },
    /// Logical disjunction (n-ary).
    Or {
        /// The disjuncts.
        args: Vec<ExprTree>,
    },
    /// Logical negation.
    Not {
        /// The negated expression.
        arg: Box<ExprTree>,
    },
    /// Piecewise function: list of (value, condition) pairs.
    Piecewise {
        /// List of (value, condition) pairs.
        pieces: Vec<(ExprTree, ExprTree)>,
    },
    /// Application of a named function.
    Apply {
        /// The function name.
        name: String,
        /// The function arguments.
        args: Vec<ExprTree>,
    },
    /// Formal derivative.
    Derivative {
        /// The expression being differentiated.
        body: Box<ExprTree>,
        /// The variable of differentiation.
        var: Box<ExprTree>,
    },
    /// Formal integral.
    Integral {
        /// The integrand.
        body: Box<ExprTree>,
        /// The variable of integration.
        var: Box<ExprTree>,
    },
    /// Formal definite integral: `∫_lower^upper body dvar`.
    DefiniteIntegral {
        /// The integrand.
        body: Box<ExprTree>,
        /// The variable of integration (bound inside `body`).
        var: Box<ExprTree>,
        /// Lower bound of integration.
        lower: Box<ExprTree>,
        /// Upper bound of integration.
        upper: Box<ExprTree>,
    },
    /// Symbolic summation: Sum(body, var, lower, upper).
    Sum {
        /// The expression being summed.
        body: Box<ExprTree>,
        /// The index variable.
        var: Box<ExprTree>,
        /// Lower bound of summation.
        lower: Box<ExprTree>,
        /// Upper bound of summation.
        upper: Box<ExprTree>,
    },
    /// Symbolic product: Product(body, var, lower, upper).
    Product_ {
        /// The expression being multiplied.
        body: Box<ExprTree>,
        /// The index variable.
        var: Box<ExprTree>,
        /// Lower bound of the product.
        lower: Box<ExprTree>,
        /// Upper bound of the product.
        upper: Box<ExprTree>,
    },
    /// The empty set ∅.
    EmptySet,
    /// The universal set.
    UniversalSet,
    /// A closed/open interval with flags encoding open/closed.
    /// Bits: 0x01 = left_open, 0x02 = right_open.
    Interval {
        /// Left endpoint.
        start: Box<ExprTree>,
        /// Right endpoint.
        end: Box<ExprTree>,
        /// Bitfield: 0x01 = left open, 0x02 = right open (other bits are
        /// ignored when the tree is read back).
        flags: u8,
    },
    /// A finite set of elements {a, b, c, ...}.
    FiniteSet {
        /// The set elements.
        elements: Vec<ExprTree>,
    },
    /// Union of sets: A ∪ B ∪ C ∪ ...
    SetUnion {
        /// The sets being united.
        sets: Vec<ExprTree>,
    },
    /// Intersection of sets: A ∩ B ∩ C ∩ ...
    SetIntersection {
        /// The sets being intersected.
        sets: Vec<ExprTree>,
    },
    /// Set complement (relative): A \ B.
    SetComplement {
        /// The set to complement.
        set: Box<ExprTree>,
        /// The universe set to complement within.
        universe: Box<ExprTree>,
    },
    /// Limit: lim_{var -> point} body.
    Limit {
        /// The expression to take the limit of.
        body: Box<ExprTree>,
        /// The variable approaching the limit point.
        var: Box<ExprTree>,
        /// The point being approached.
        point: Box<ExprTree>,
    },
    /// Series expansion of body around point in var up to order.
    Series {
        /// The expression to expand.
        body: Box<ExprTree>,
        /// The expansion variable.
        var: Box<ExprTree>,
        /// The expansion point.
        point: Box<ExprTree>,
        /// The truncation order.
        order: Box<ExprTree>,
    },
    /// Laplace transform: L{body}(t -> s).
    LaplaceTransform {
        /// The time-domain expression.
        body: Box<ExprTree>,
        /// The time variable.
        t: Box<ExprTree>,
        /// The frequency variable.
        s: Box<ExprTree>,
    },
    /// Inverse Laplace transform: L^{-1}{body}(s -> t).
    InverseLaplaceTransform {
        /// The frequency-domain expression.
        body: Box<ExprTree>,
        /// The frequency variable.
        s: Box<ExprTree>,
        /// The time variable.
        t: Box<ExprTree>,
    },
    /// Residue of body at var = point.
    Residue {
        /// The expression to compute the residue of.
        body: Box<ExprTree>,
        /// The variable.
        var: Box<ExprTree>,
        /// The pole location.
        point: Box<ExprTree>,
    },
    /// Root of a polynomial: RootOf(poly, index), or RootOf(poly, var,
    /// index) when `poly` has symbols other than `var`.
    RootOf {
        /// The polynomial expression.
        poly: Box<ExprTree>,
        /// The polynomial's variable, bound in `poly`.  `None` (and absent
        /// from JSON) when it is the only symbol of `poly`.  A tree without
        /// it whose polynomial has several symbols (written before 0.29)
        /// takes the first symbol met in `poly`, as evaluation did then.
        #[serde(default)]
        var: Option<Box<ExprTree>>,
        /// The root index (0-based).
        index: Box<ExprTree>,
    },
    /// Differential equation solver: DSolve(expr, func, var).
    DSolve {
        /// The ODE expression (equal to zero).
        expr: Box<ExprTree>,
        /// The unknown function.
        func: Box<ExprTree>,
        /// The independent variable.
        var: Box<ExprTree>,
    },
    /// Sum over roots of a polynomial: RootSum(poly, body, sumvar).
    RootSum {
        /// The polynomial whose roots are summed over.
        poly: Box<ExprTree>,
        /// The body expression evaluated at each root.
        body: Box<ExprTree>,
        /// The bound summation variable.
        sumvar: Box<ExprTree>,
    },
    /// Condition set: {var | condition}.
    ConditionSet {
        /// The set variable.
        var: Box<ExprTree>,
        /// The membership condition.
        condition: Box<ExprTree>,
    },
    /// Unevaluated substitution `body|_{var = point}`: Subs(body, var,
    /// point), e.g. `f′(0)` for an undefined `f`.
    Subs {
        /// The expression, a function of `var`.
        body: Box<ExprTree>,
        /// The bound variable.
        var: Box<ExprTree>,
        /// The point `var` is set to.
        point: Box<ExprTree>,
    },
    /// Image of the integers `{body : var ∈ ℤ}`: SymPy's
    /// `ImageSet(Lambda(var, body), Integers)`, e.g. the solutions `n·π` of
    /// `sin x = 0`.
    ImageSet {
        /// The bound integer variable.
        var: Box<ExprTree>,
        /// The expression in `var`.
        body: Box<ExprTree>,
    },
}

// ═══════════════════════════════════════════════════════════════════════════
// Clone, PartialEq and Drop without recursion
// ═══════════════════════════════════════════════════════════════════════════

/// The walks over the children of an [`ExprTree`] node, written once per
/// shape of variant: without fields, with boxed children only, with one list
/// of children; the variants with other data are spelled out.  The matches
/// are exhaustive, so a new variant does not compile until it is listed.
macro_rules! child_walks {
    (
        atoms { $($atom:ident)* }
        boxed { $($boxed:ident { $($field:ident),* })* }
        listed { $($listed:ident { $list:ident })* }
    ) => {
        /// This node with every child `c` replaced by `f(c)`, in the order of
        /// [`push_children`](Self::push_children).
        fn map_children(&self, f: &mut dyn FnMut(&ExprTree) -> ExprTree) -> ExprTree {
            match self {
                $(ExprTree::$atom => ExprTree::$atom,)*
                $(ExprTree::$boxed { $($field),* } => ExprTree::$boxed {
                    $($field: Box::new(f($field))),*
                },)*
                $(ExprTree::$listed { $list } => ExprTree::$listed {
                    $list: $list.iter().map(f).collect(),
                },)*
                ExprTree::Num { numer, denom } => ExprTree::Num {
                    numer: numer.clone(),
                    denom: denom.clone(),
                },
                ExprTree::Symbol { name } => ExprTree::Symbol { name: name.clone() },
                ExprTree::PhysicalConstant { name, value } => ExprTree::PhysicalConstant {
                    name: name.clone(),
                    value: Box::new(f(value)),
                },
                ExprTree::Piecewise { pieces } => ExprTree::Piecewise {
                    pieces: pieces.iter().map(|(v, c)| (f(v), f(c))).collect(),
                },
                ExprTree::Apply { name, args } => ExprTree::Apply {
                    name: name.clone(),
                    args: args.iter().map(f).collect(),
                },
                ExprTree::Interval { start, end, flags } => ExprTree::Interval {
                    start: Box::new(f(start)),
                    end: Box::new(f(end)),
                    flags: *flags,
                },
                ExprTree::RootOf { poly, var, index } => ExprTree::RootOf {
                    poly: Box::new(f(poly)),
                    var: var.as_ref().map(|v| Box::new(f(v))),
                    index: Box::new(f(index)),
                },
            }
        }

        /// Append the children of this node to `out`, in order.
        fn push_children<'t>(&'t self, out: &mut Vec<&'t ExprTree>) {
            match self {
                $(ExprTree::$atom => {})*
                $(ExprTree::$boxed { $($field),* } => {
                    $(out.push($field);)*
                })*
                $(ExprTree::$listed { $list } => out.extend($list),)*
                ExprTree::Num { .. } | ExprTree::Symbol { .. } => {}
                ExprTree::PhysicalConstant { value, .. } => out.push(value),
                ExprTree::Piecewise { pieces } => {
                    out.extend(pieces.iter().flat_map(|(v, c)| [v, c]));
                }
                ExprTree::Apply { args, .. } => out.extend(args),
                ExprTree::Interval { start, end, .. } => {
                    out.push(start);
                    out.push(end);
                }
                ExprTree::RootOf { poly, var, index } => {
                    out.push(poly);
                    out.extend(var.as_deref());
                    out.push(index);
                }
            }
        }

        /// Move every child that has children of its own to `out`, an atom
        /// left in its place.
        fn take_compound_children(&mut self, out: &mut Vec<ExprTree>) {
            let mut take = |child: &mut ExprTree| {
                if !child.is_atom() {
                    out.push(std::mem::replace(child, ExprTree::NaN));
                }
            };
            match self {
                $(ExprTree::$atom => {})*
                $(ExprTree::$boxed { $($field),* } => {
                    $(take($field);)*
                })*
                $(ExprTree::$listed { $list } => $list.iter_mut().for_each(take),)*
                ExprTree::Num { .. } | ExprTree::Symbol { .. } => {}
                ExprTree::PhysicalConstant { value, .. } => take(value),
                ExprTree::Piecewise { pieces } => {
                    for (v, c) in pieces {
                        take(v);
                        take(c);
                    }
                }
                ExprTree::Apply { args, .. } => args.iter_mut().for_each(take),
                ExprTree::Interval { start, end, .. } => {
                    take(start);
                    take(end);
                }
                ExprTree::RootOf { poly, var, index } => {
                    take(poly);
                    if let Some(var) = var {
                        take(var);
                    }
                    take(index);
                }
            }
        }

        /// Is this a node of a variant that has no children?
        fn is_atom(&self) -> bool {
            matches!(
                self,
                $(ExprTree::$atom)|* | ExprTree::Num { .. } | ExprTree::Symbol { .. }
            )
        }
    };
}

impl ExprTree {
    child_walks! {
        atoms {
            Pi E ImaginaryUnit EulerGamma Catalan GoldenRatio Infinity NegInfinity
            ComplexInfinity NaN BoolTrue BoolFalse EmptySet UniversalSet
        }
        boxed {
            Pow { base, exp }
            Neg { inner }
            Sin { arg }
            Cos { arg }
            Tan { arg }
            Exp { arg }
            Ln { arg }
            Sqrt { arg }
            Abs { arg }
            Asin { arg }
            Acos { arg }
            Atan { arg }
            Atan2 { y, x }
            Sinh { arg }
            Cosh { arg }
            Tanh { arg }
            Asinh { arg }
            Acosh { arg }
            Atanh { arg }
            Sign { arg }
            Heaviside { arg }
            DiracDelta { arg }
            Gamma { arg }
            LogGamma { arg }
            Digamma { arg }
            Erf { arg }
            Erfc { arg }
            LambertW { arg }
            Beta { a, b }
            Re { arg }
            Im { arg }
            Conjugate { arg }
            Arg { arg }
            Si { arg }
            Ci { arg }
            Ei { arg }
            Li { arg }
            Zeta { arg }
            Polygamma { n, arg }
            KroneckerDelta { i, j }
            Floor { arg }
            Ceiling { arg }
            Gt { lhs, rhs }
            Ge { lhs, rhs }
            Eq_ { lhs, rhs }
            Ne { lhs, rhs }
            Not { arg }
            Derivative { body, var }
            Integral { body, var }
            DefiniteIntegral { body, var, lower, upper }
            Sum { body, var, lower, upper }
            Product_ { body, var, lower, upper }
            SetComplement { set, universe }
            Limit { body, var, point }
            Series { body, var, point, order }
            LaplaceTransform { body, t, s }
            InverseLaplaceTransform { body, s, t }
            Residue { body, var, point }
            DSolve { expr, func, var }
            RootSum { poly, body, sumvar }
            ConditionSet { var, condition }
            Subs { body, var, point }
            ImageSet { var, body }
        }
        listed {
            Add { terms }
            Mul { factors }
            Min { args }
            Max { args }
            And { args }
            Or { args }
            FiniteSet { elements }
            SetUnion { sets }
            SetIntersection { sets }
        }
    }

    /// Same variant and same data beside the children (whose number the
    /// caller compares).
    fn same_node(&self, other: &ExprTree) -> bool {
        match (self, other) {
            (
                ExprTree::Num { numer, denom },
                ExprTree::Num {
                    numer: numer2,
                    denom: denom2,
                },
            ) => numer == numer2 && denom == denom2,
            (ExprTree::Symbol { name }, ExprTree::Symbol { name: name2 })
            | (
                ExprTree::PhysicalConstant { name, .. },
                ExprTree::PhysicalConstant { name: name2, .. },
            )
            | (ExprTree::Apply { name, .. }, ExprTree::Apply { name: name2, .. }) => name == name2,
            (ExprTree::Interval { flags, .. }, ExprTree::Interval { flags: flags2, .. }) => {
                flags == flags2
            }
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        }
    }
}

/// Post-order over an explicit stack: a tree can be as deep as its builder
/// made it (up to 0.60.1 the derived `Clone` called itself once per level,
/// and a tree nested some 10,000 deep overflowed a thread's stack, which
/// aborts the process).
impl Clone for ExprTree {
    fn clone(&self) -> ExprTree {
        enum Visit<'t> {
            Enter(&'t ExprTree),
            Leave(&'t ExprTree),
        }
        let mut done: Vec<ExprTree> = Vec::new();
        let mut children = Vec::new();
        let mut stack = vec![Visit::Enter(self)];
        while let Some(visit) = stack.pop() {
            match visit {
                Visit::Enter(node) if !node.is_atom() => {
                    stack.push(Visit::Leave(node));
                    node.push_children(&mut children);
                    stack.extend(children.drain(..).map(Visit::Enter));
                }
                // The last child was copied first: the first is on top.
                Visit::Enter(node) | Visit::Leave(node) => {
                    let copy = node.map_children(&mut |_| done.pop().unwrap_or(ExprTree::NaN));
                    done.push(copy);
                }
            }
        }
        done.pop().unwrap_or(ExprTree::NaN)
    }
}

/// A field of a node, for [`Debug`](std::fmt::Debug) and the writers.
enum Field<'t> {
    Text(&'t str),
    Flags(u8),
    Tree(&'t ExprTree),
    Trees(&'t [ExprTree]),
    Pairs(&'t [(ExprTree, ExprTree)]),
    Pair(&'t (ExprTree, ExprTree)),
    Maybe(Option<&'t ExprTree>),
}

/// A value in brackets whose items are being written.
struct OpenGroup<'t> {
    /// The items still to write, the next one last.
    rest: Vec<(Option<&'static str>, Field<'t>)>,
    started: bool,
    braces: bool,
    close: &'static str,
}

/// What the derived implementation wrote, over an explicit stack (derived,
/// and recursive, up to 0.62.0: 30,000 levels overflowed a stack of 8 MB).
impl std::fmt::Debug for ExprTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pretty = f.alternate();
        let indent = |f: &mut std::fmt::Formatter<'_>, depth: usize| {
            f.write_str("\n")?;
            (0..depth).try_for_each(|_| f.write_str("    "))
        };
        let mut open: Vec<OpenGroup<'_>> = Vec::new();
        let mut next = Some(Field::Tree(self));
        loop {
            if let Some(field) = next.take() {
                open.extend(field.begin(f)?);
            }
            let depth = open.len();
            let Some(group) = open.last_mut() else {
                return Ok(());
            };
            if let Some((name, field)) = group.rest.pop() {
                if group.started {
                    f.write_str(if pretty { "," } else { ", " })?;
                } else if group.braces && !pretty {
                    f.write_str(" ")?;
                }
                group.started = true;
                if pretty {
                    indent(f, depth)?;
                }
                if let Some(name) = name {
                    write!(f, "{name}: ")?;
                }
                next = Some(field);
            } else {
                if pretty {
                    f.write_str(",")?;
                    indent(f, depth - 1)?;
                } else if group.braces {
                    f.write_str(" ")?;
                }
                f.write_str(group.close)?;
                open.pop();
            }
        }
    }
}

/// Most levels of a tree that is written through `serde`, whose serializers call
/// themselves once per level.  Measured with `serde_json` in a debug build: 5,000 levels
/// overflow a stack of 4 MB and fit in 8 MB, so a level takes at most 1.7 KB, and a
/// thread of the standard library has 2 MB.
const MAX_SERIALIZED_LEVELS: usize = 1_000;

/// The form that `#[derive(Serialize)]` gives an enum with `#[serde(tag = "type")]`.
impl Serialize for ExprTree {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.is_deeper_than(MAX_SERIALIZED_LEVELS) {
            return Err(serde::ser::Error::custom(format_args!(
                "a tree of more than {MAX_SERIALIZED_LEVELS} levels cannot be written through \
                 serde; `Ex::to_json` writes it"
            )));
        }
        Field::Tree(self).serialize(s)
    }
}

/// Without a look at the depth, which [`ExprTree`] takes once.
impl Serialize for Field<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        match *self {
            Field::Text(text) => s.serialize_str(text),
            Field::Flags(flags) => s.serialize_u8(flags),
            Field::Tree(tree) => {
                let (name, fields) = tree.written_fields();
                let mut node = s.serialize_struct("ExprTree", fields.len() + 1)?;
                node.serialize_field("type", name)?;
                for (key, field) in &fields {
                    node.serialize_field(key, field)?;
                }
                node.end()
            }
            Field::Trees(trees) => s.collect_seq(trees.iter().map(Field::Tree)),
            Field::Pairs(pairs) => s.collect_seq(pairs.iter().map(Field::Pair)),
            Field::Pair((a, b)) => (Field::Tree(a), Field::Tree(b)).serialize(s),
            Field::Maybe(Some(tree)) => s.serialize_some(&Field::Tree(tree)),
            Field::Maybe(None) => s.serialize_none(),
        }
    }
}

/// The JSON text of `tree` with the fields of `declarations` in its root, as `serde_json`
/// writes a [`SavedDocument`], over an explicit stack.  Up to 0.65 `serde_json` wrote it,
/// and a formula of 1,000,000 levels overflowed a stack of 8 MB.
pub(crate) fn document_text(
    tree: &ExprTree,
    declarations: Declarations,
    pretty: bool,
) -> Result<String, serde_json::Error> {
    /// An object or an array whose items are being written.
    struct Open<'t> {
        /// The items still to write, the next one last.
        rest: Vec<(Option<&'static str>, Field<'t>)>,
        started: bool,
        close: char,
    }
    let new_line = |out: &mut String, depth: usize| {
        if pretty {
            out.push('\n');
            out.extend(std::iter::repeat_n("  ", depth));
        }
    };
    let colon = if pretty { ": " } else { ":" };
    let mut out = String::new();
    let mut open: Vec<Open<'_>> = Vec::new();
    let mut next = Some(Field::Tree(tree));
    loop {
        if let Some(field) = next.take() {
            let (close, mut rest) = match field {
                Field::Text(_) | Field::Flags(_) | Field::Maybe(None) => {
                    out.push_str(&serde_json::to_string(&field)?);
                    (None, Vec::new())
                }
                Field::Tree(tree) | Field::Maybe(Some(tree)) => {
                    let (name, fields) = tree.written_fields();
                    let mut rest = vec![(Some("type"), Field::Text(name))];
                    rest.extend(fields.into_iter().map(|(key, field)| (Some(key), field)));
                    (Some('}'), rest)
                }
                Field::Trees(trees) => {
                    let items = trees.iter().map(|t| (None, Field::Tree(t)));
                    (Some(']'), items.collect())
                }
                Field::Pairs(pairs) => {
                    let items = pairs.iter().map(|p| (None, Field::Pair(p)));
                    (Some(']'), items.collect())
                }
                Field::Pair((a, b)) => {
                    let items = vec![(None, Field::Tree(a)), (None, Field::Tree(b))];
                    (Some(']'), items)
                }
            };
            if let Some(close) = close {
                out.push(if close == '}' { '{' } else { '[' });
                rest.reverse();
                open.push(Open {
                    rest,
                    started: false,
                    close,
                });
            }
        }
        let depth = open.len();
        let Some(group) = open.last_mut() else {
            return Ok(out);
        };
        if let Some((key, field)) = group.rest.pop() {
            if group.started {
                out.push(',');
            }
            group.started = true;
            new_line(&mut out, depth);
            if let Some(key) = key {
                out.push('"');
                out.push_str(key);
                out.push('"');
                out.push_str(colon);
            }
            next = Some(field);
            continue;
        }
        if depth == 1 {
            // The declarations, as an object without its braces.
            let fields = DeclarationFields::new(&declarations);
            let text = if pretty {
                serde_json::to_string_pretty(&fields)?
            } else {
                serde_json::to_string(&fields)?
            };
            let inside = text
                .strip_prefix('{')
                .and_then(|t| t.strip_suffix('}'))
                .unwrap_or_default()
                .trim_end();
            if !inside.is_empty() {
                out.push(',');
                out.push_str(inside);
            }
        }
        if group.started {
            new_line(&mut out, depth - 1);
        }
        out.push(group.close);
        open.pop();
    }
}

impl<'t> Field<'t> {
    /// Writes the field up to its first item, or all of it when it has none.
    fn begin(
        self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> Result<Option<OpenGroup<'t>>, std::fmt::Error> {
        let (head, close, mut rest) = match self {
            Field::Text(text) => {
                write!(f, "{text:?}")?;
                return Ok(None);
            }
            Field::Flags(flags) => {
                write!(f, "{flags}")?;
                return Ok(None);
            }
            Field::Tree(tree) => {
                let (name, fields) = tree.named_fields();
                f.write_str(name)?;
                if fields.is_empty() {
                    return Ok(None);
                }
                let fields = fields.into_iter().map(|(name, field)| (Some(name), field));
                (" {", "}", fields.collect::<Vec<_>>())
            }
            Field::Trees(trees) => {
                let items = trees.iter().map(|t| (None, Field::Tree(t)));
                ("[", "]", items.collect())
            }
            Field::Pairs(pairs) => {
                let items = pairs.iter().map(|p| (None, Field::Pair(p)));
                ("[", "]", items.collect())
            }
            Field::Pair((a, b)) => {
                let items = vec![(None, Field::Tree(a)), (None, Field::Tree(b))];
                ("(", ")", items)
            }
            Field::Maybe(Some(tree)) => ("Some(", ")", vec![(None, Field::Tree(tree))]),
            Field::Maybe(None) => {
                f.write_str("None")?;
                return Ok(None);
            }
        };
        f.write_str(head)?;
        if rest.is_empty() {
            f.write_str(close)?;
            return Ok(None);
        }
        rest.reverse();
        Ok(Some(OpenGroup {
            rest,
            started: false,
            braces: close == "}",
            close,
        }))
    }
}

impl ExprTree {
    /// Has the tree more than `levels` levels?
    fn is_deeper_than(&self, levels: usize) -> bool {
        let mut stack = vec![(Field::Tree(self), 0)];
        while let Some((field, above)) = stack.pop() {
            match field {
                Field::Tree(tree) | Field::Maybe(Some(tree)) => {
                    if above == levels {
                        return true;
                    }
                    let fields = tree.named_fields().1.into_iter();
                    stack.extend(fields.map(|(_, field)| (field, above + 1)));
                }
                Field::Trees(trees) => stack.extend(trees.iter().map(|t| (Field::Tree(t), above))),
                Field::Pairs(pairs) => stack.extend(pairs.iter().map(|p| (Field::Pair(p), above))),
                Field::Pair((a, b)) => {
                    stack.extend([a, b].map(|t| (Field::Tree(t), above)));
                }
                Field::Text(_) | Field::Flags(_) | Field::Maybe(None) => {}
            }
        }
        false
    }

    /// [`named_fields`](Self::named_fields) without an absent one.
    fn written_fields(&self) -> (&'static str, Vec<(&'static str, Field<'_>)>) {
        let (name, mut fields) = self.named_fields();
        fields.retain(|(_, field)| !matches!(field, Field::Maybe(None)));
        (name, fields)
    }

    /// The name of the variant and its fields, in order.
    fn named_fields(&self) -> (&'static str, Vec<(&'static str, Field<'_>)>) {
        use Field::{Flags, Maybe, Pairs, Text, Tree, Trees};
        match self {
            ExprTree::Num { numer, denom } => {
                ("Num", vec![("numer", Text(numer)), ("denom", Text(denom))])
            }
            ExprTree::Symbol { name } => ("Symbol", vec![("name", Text(name))]),
            ExprTree::Pi => ("Pi", vec![]),
            ExprTree::E => ("E", vec![]),
            ExprTree::ImaginaryUnit => ("ImaginaryUnit", vec![]),
            ExprTree::EulerGamma => ("EulerGamma", vec![]),
            ExprTree::Catalan => ("Catalan", vec![]),
            ExprTree::GoldenRatio => ("GoldenRatio", vec![]),
            ExprTree::PhysicalConstant { name, value } => (
                "PhysicalConstant",
                vec![("name", Text(name)), ("value", Tree(value))],
            ),
            ExprTree::Infinity => ("Infinity", vec![]),
            ExprTree::NegInfinity => ("NegInfinity", vec![]),
            ExprTree::ComplexInfinity => ("ComplexInfinity", vec![]),
            ExprTree::NaN => ("NaN", vec![]),
            ExprTree::Add { terms } => ("Add", vec![("terms", Trees(terms))]),
            ExprTree::Mul { factors } => ("Mul", vec![("factors", Trees(factors))]),
            ExprTree::Pow { base, exp } => ("Pow", vec![("base", Tree(base)), ("exp", Tree(exp))]),
            ExprTree::Neg { inner } => ("Neg", vec![("inner", Tree(inner))]),
            ExprTree::Sin { arg } => ("Sin", vec![("arg", Tree(arg))]),
            ExprTree::Cos { arg } => ("Cos", vec![("arg", Tree(arg))]),
            ExprTree::Tan { arg } => ("Tan", vec![("arg", Tree(arg))]),
            ExprTree::Exp { arg } => ("Exp", vec![("arg", Tree(arg))]),
            ExprTree::Ln { arg } => ("Ln", vec![("arg", Tree(arg))]),
            ExprTree::Sqrt { arg } => ("Sqrt", vec![("arg", Tree(arg))]),
            ExprTree::Abs { arg } => ("Abs", vec![("arg", Tree(arg))]),
            ExprTree::Asin { arg } => ("Asin", vec![("arg", Tree(arg))]),
            ExprTree::Acos { arg } => ("Acos", vec![("arg", Tree(arg))]),
            ExprTree::Atan { arg } => ("Atan", vec![("arg", Tree(arg))]),
            ExprTree::Atan2 { y, x } => ("Atan2", vec![("y", Tree(y)), ("x", Tree(x))]),
            ExprTree::Sinh { arg } => ("Sinh", vec![("arg", Tree(arg))]),
            ExprTree::Cosh { arg } => ("Cosh", vec![("arg", Tree(arg))]),
            ExprTree::Tanh { arg } => ("Tanh", vec![("arg", Tree(arg))]),
            ExprTree::Asinh { arg } => ("Asinh", vec![("arg", Tree(arg))]),
            ExprTree::Acosh { arg } => ("Acosh", vec![("arg", Tree(arg))]),
            ExprTree::Atanh { arg } => ("Atanh", vec![("arg", Tree(arg))]),
            ExprTree::Sign { arg } => ("Sign", vec![("arg", Tree(arg))]),
            ExprTree::Heaviside { arg } => ("Heaviside", vec![("arg", Tree(arg))]),
            ExprTree::DiracDelta { arg } => ("DiracDelta", vec![("arg", Tree(arg))]),
            ExprTree::Gamma { arg } => ("Gamma", vec![("arg", Tree(arg))]),
            ExprTree::LogGamma { arg } => ("LogGamma", vec![("arg", Tree(arg))]),
            ExprTree::Digamma { arg } => ("Digamma", vec![("arg", Tree(arg))]),
            ExprTree::Erf { arg } => ("Erf", vec![("arg", Tree(arg))]),
            ExprTree::Erfc { arg } => ("Erfc", vec![("arg", Tree(arg))]),
            ExprTree::LambertW { arg } => ("LambertW", vec![("arg", Tree(arg))]),
            ExprTree::Beta { a, b } => ("Beta", vec![("a", Tree(a)), ("b", Tree(b))]),
            ExprTree::Re { arg } => ("Re", vec![("arg", Tree(arg))]),
            ExprTree::Im { arg } => ("Im", vec![("arg", Tree(arg))]),
            ExprTree::Conjugate { arg } => ("Conjugate", vec![("arg", Tree(arg))]),
            ExprTree::Arg { arg } => ("Arg", vec![("arg", Tree(arg))]),
            ExprTree::Si { arg } => ("Si", vec![("arg", Tree(arg))]),
            ExprTree::Ci { arg } => ("Ci", vec![("arg", Tree(arg))]),
            ExprTree::Ei { arg } => ("Ei", vec![("arg", Tree(arg))]),
            ExprTree::Li { arg } => ("Li", vec![("arg", Tree(arg))]),
            ExprTree::Zeta { arg } => ("Zeta", vec![("arg", Tree(arg))]),
            ExprTree::Polygamma { n, arg } => {
                ("Polygamma", vec![("n", Tree(n)), ("arg", Tree(arg))])
            }
            ExprTree::KroneckerDelta { i, j } => {
                ("KroneckerDelta", vec![("i", Tree(i)), ("j", Tree(j))])
            }
            ExprTree::Floor { arg } => ("Floor", vec![("arg", Tree(arg))]),
            ExprTree::Ceiling { arg } => ("Ceiling", vec![("arg", Tree(arg))]),
            ExprTree::Min { args } => ("Min", vec![("args", Trees(args))]),
            ExprTree::Max { args } => ("Max", vec![("args", Trees(args))]),
            ExprTree::BoolTrue => ("BoolTrue", vec![]),
            ExprTree::BoolFalse => ("BoolFalse", vec![]),
            ExprTree::Gt { lhs, rhs } => ("Gt", vec![("lhs", Tree(lhs)), ("rhs", Tree(rhs))]),
            ExprTree::Ge { lhs, rhs } => ("Ge", vec![("lhs", Tree(lhs)), ("rhs", Tree(rhs))]),
            ExprTree::Eq_ { lhs, rhs } => ("Eq_", vec![("lhs", Tree(lhs)), ("rhs", Tree(rhs))]),
            ExprTree::Ne { lhs, rhs } => ("Ne", vec![("lhs", Tree(lhs)), ("rhs", Tree(rhs))]),
            ExprTree::And { args } => ("And", vec![("args", Trees(args))]),
            ExprTree::Or { args } => ("Or", vec![("args", Trees(args))]),
            ExprTree::Not { arg } => ("Not", vec![("arg", Tree(arg))]),
            ExprTree::Piecewise { pieces } => ("Piecewise", vec![("pieces", Pairs(pieces))]),
            ExprTree::Apply { name, args } => {
                ("Apply", vec![("name", Text(name)), ("args", Trees(args))])
            }
            ExprTree::Derivative { body, var } => {
                ("Derivative", vec![("body", Tree(body)), ("var", Tree(var))])
            }
            ExprTree::Integral { body, var } => {
                ("Integral", vec![("body", Tree(body)), ("var", Tree(var))])
            }
            ExprTree::DefiniteIntegral {
                body,
                var,
                lower,
                upper,
            } => (
                "DefiniteIntegral",
                vec![
                    ("body", Tree(body)),
                    ("var", Tree(var)),
                    ("lower", Tree(lower)),
                    ("upper", Tree(upper)),
                ],
            ),
            ExprTree::Sum {
                body,
                var,
                lower,
                upper,
            } => (
                "Sum",
                vec![
                    ("body", Tree(body)),
                    ("var", Tree(var)),
                    ("lower", Tree(lower)),
                    ("upper", Tree(upper)),
                ],
            ),
            ExprTree::Product_ {
                body,
                var,
                lower,
                upper,
            } => (
                "Product_",
                vec![
                    ("body", Tree(body)),
                    ("var", Tree(var)),
                    ("lower", Tree(lower)),
                    ("upper", Tree(upper)),
                ],
            ),
            ExprTree::EmptySet => ("EmptySet", vec![]),
            ExprTree::UniversalSet => ("UniversalSet", vec![]),
            ExprTree::Interval { start, end, flags } => (
                "Interval",
                vec![
                    ("start", Tree(start)),
                    ("end", Tree(end)),
                    ("flags", Flags(*flags)),
                ],
            ),
            ExprTree::FiniteSet { elements } => ("FiniteSet", vec![("elements", Trees(elements))]),
            ExprTree::SetUnion { sets } => ("SetUnion", vec![("sets", Trees(sets))]),
            ExprTree::SetIntersection { sets } => ("SetIntersection", vec![("sets", Trees(sets))]),
            ExprTree::SetComplement { set, universe } => (
                "SetComplement",
                vec![("set", Tree(set)), ("universe", Tree(universe))],
            ),
            ExprTree::Limit { body, var, point } => (
                "Limit",
                vec![
                    ("body", Tree(body)),
                    ("var", Tree(var)),
                    ("point", Tree(point)),
                ],
            ),
            ExprTree::Series {
                body,
                var,
                point,
                order,
            } => (
                "Series",
                vec![
                    ("body", Tree(body)),
                    ("var", Tree(var)),
                    ("point", Tree(point)),
                    ("order", Tree(order)),
                ],
            ),
            ExprTree::LaplaceTransform { body, t, s } => (
                "LaplaceTransform",
                vec![("body", Tree(body)), ("t", Tree(t)), ("s", Tree(s))],
            ),
            ExprTree::InverseLaplaceTransform { body, s, t } => (
                "InverseLaplaceTransform",
                vec![("body", Tree(body)), ("s", Tree(s)), ("t", Tree(t))],
            ),
            ExprTree::Residue { body, var, point } => (
                "Residue",
                vec![
                    ("body", Tree(body)),
                    ("var", Tree(var)),
                    ("point", Tree(point)),
                ],
            ),
            ExprTree::RootOf { poly, var, index } => (
                "RootOf",
                vec![
                    ("poly", Tree(poly)),
                    ("var", Maybe(var.as_deref())),
                    ("index", Tree(index)),
                ],
            ),
            ExprTree::DSolve { expr, func, var } => (
                "DSolve",
                vec![
                    ("expr", Tree(expr)),
                    ("func", Tree(func)),
                    ("var", Tree(var)),
                ],
            ),
            ExprTree::RootSum { poly, body, sumvar } => (
                "RootSum",
                vec![
                    ("poly", Tree(poly)),
                    ("body", Tree(body)),
                    ("sumvar", Tree(sumvar)),
                ],
            ),
            ExprTree::ConditionSet { var, condition } => (
                "ConditionSet",
                vec![("var", Tree(var)), ("condition", Tree(condition))],
            ),
            ExprTree::Subs { body, var, point } => (
                "Subs",
                vec![
                    ("body", Tree(body)),
                    ("var", Tree(var)),
                    ("point", Tree(point)),
                ],
            ),
            ExprTree::ImageSet { var, body } => {
                ("ImageSet", vec![("var", Tree(var)), ("body", Tree(body))])
            }
        }
    }
}

/// Node by node over an explicit stack (derived, and recursive, up to
/// 0.60.1).
impl PartialEq for ExprTree {
    fn eq(&self, other: &ExprTree) -> bool {
        let (mut left, mut right) = (vec![self], vec![other]);
        while let (Some(a), Some(b)) = (left.pop(), right.pop()) {
            if !a.same_node(b) {
                return false;
            }
            a.push_children(&mut left);
            b.push_children(&mut right);
            if left.len() != right.len() {
                return false;
            }
        }
        true
    }
}

/// Takes the tree apart over an explicit stack: every node is freed with
/// atoms for children (the compiler's own drop called itself once per level
/// up to 0.60.1).  Because of this `Drop`, a field cannot be moved out of an
/// owned `ExprTree` by a pattern: match on a reference, or take the child
/// with [`std::mem::replace`].
impl Drop for ExprTree {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        self.take_compound_children(&mut stack);
        while let Some(mut node) = stack.pop() {
            node.take_compound_children(&mut stack);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// ExprId → ExprTree (serialization direction)
// ═══════════════════════════════════════════════════════════════════════════

/// Convert an arena expression to a standalone [`ExprTree`], node by node
/// over an explicit stack (up to 0.62.0 a function that called itself: a
/// chain of 30,000 functions overflowed a stack of 8 MB).
pub(crate) fn expr_to_tree(arena: &Arena, id: ExprId) -> ExprTree {
    enum Visit {
        Enter(ExprId),
        Leave(ExprId),
    }
    let mut done: Vec<ExprTree> = Vec::new();
    let mut children: Vec<ExprId> = Vec::new();
    let mut stack = vec![Visit::Enter(id)];
    while let Some(visit) = stack.pop() {
        match visit {
            Visit::Enter(id) => {
                let bare = node_to_tree(arena, id, &mut |c| {
                    children.push(c);
                    ExprTree::NaN
                });
                if children.is_empty() {
                    done.push(bare);
                } else {
                    stack.push(Visit::Leave(id));
                    stack.extend(children.drain(..).map(Visit::Enter));
                }
            }
            // The last child was converted first: the first is on top.
            Visit::Leave(id) => {
                let tree = node_to_tree(arena, id, &mut |_| done.pop().unwrap_or(ExprTree::NaN));
                done.push(tree);
            }
        }
    }
    done.pop().unwrap_or(ExprTree::NaN)
}

/// The node `id` as an [`ExprTree`] with the children that `child` gives,
/// asked for in the order of the fields.
///
/// Uses exhaustive matching on [`ExprNode`] — adding a new variant
/// without handling it here is a compile error.
fn node_to_tree(arena: &Arena, id: ExprId, child: &mut dyn FnMut(ExprId) -> ExprTree) -> ExprTree {
    match arena.node(id).clone() {
        ExprNode::Num(nid) => {
            let r = arena.num(nid);
            ExprTree::Num {
                numer: r.numer().to_string(),
                denom: r.denom().to_string(),
            }
        }
        ExprNode::Symbol(sid) => ExprTree::Symbol {
            name: arena.symbol_name(sid).to_owned(),
        },
        ExprNode::Pi => ExprTree::Pi,
        ExprNode::E => ExprTree::E,
        ExprNode::ImaginaryUnit => ExprTree::ImaginaryUnit,
        ExprNode::EulerGamma => ExprTree::EulerGamma,
        ExprNode::Catalan => ExprTree::Catalan,
        ExprNode::GoldenRatio => ExprTree::GoldenRatio,
        ExprNode::PhysicalConstant(name_id, value_id) => ExprTree::PhysicalConstant {
            name: arena.symbol_name(name_id).to_owned(),
            value: Box::new(child(value_id)),
        },
        ExprNode::Infinity => ExprTree::Infinity,
        ExprNode::NegInfinity => ExprTree::NegInfinity,
        ExprNode::ComplexInfinity => ExprTree::ComplexInfinity,
        ExprNode::NaN => ExprTree::NaN,
        ExprNode::Add(children) => ExprTree::Add {
            terms: children.iter().map(|&c| child(c)).collect(),
        },
        ExprNode::Mul(children) => ExprTree::Mul {
            factors: children.iter().map(|&c| child(c)).collect(),
        },
        ExprNode::Pow(base, exp) => ExprTree::Pow {
            base: Box::new(child(base)),
            exp: Box::new(child(exp)),
        },
        ExprNode::Neg(inner) => ExprTree::Neg {
            inner: Box::new(child(inner)),
        },
        ExprNode::Sin(x) => ExprTree::Sin {
            arg: Box::new(child(x)),
        },
        ExprNode::Cos(x) => ExprTree::Cos {
            arg: Box::new(child(x)),
        },
        ExprNode::Tan(x) => ExprTree::Tan {
            arg: Box::new(child(x)),
        },
        ExprNode::Exp(x) => ExprTree::Exp {
            arg: Box::new(child(x)),
        },
        ExprNode::Ln(x) => ExprTree::Ln {
            arg: Box::new(child(x)),
        },
        ExprNode::Abs(x) => ExprTree::Abs {
            arg: Box::new(child(x)),
        },
        ExprNode::Asin(x) => ExprTree::Asin {
            arg: Box::new(child(x)),
        },
        ExprNode::Acos(x) => ExprTree::Acos {
            arg: Box::new(child(x)),
        },
        ExprNode::Atan(x) => ExprTree::Atan {
            arg: Box::new(child(x)),
        },
        ExprNode::Atan2(y, x) => ExprTree::Atan2 {
            y: Box::new(child(y)),
            x: Box::new(child(x)),
        },
        ExprNode::Sinh(x) => ExprTree::Sinh {
            arg: Box::new(child(x)),
        },
        ExprNode::Cosh(x) => ExprTree::Cosh {
            arg: Box::new(child(x)),
        },
        ExprNode::Tanh(x) => ExprTree::Tanh {
            arg: Box::new(child(x)),
        },
        ExprNode::Asinh(x) => ExprTree::Asinh {
            arg: Box::new(child(x)),
        },
        ExprNode::Acosh(x) => ExprTree::Acosh {
            arg: Box::new(child(x)),
        },
        ExprNode::Atanh(x) => ExprTree::Atanh {
            arg: Box::new(child(x)),
        },
        ExprNode::Sign(x) => ExprTree::Sign {
            arg: Box::new(child(x)),
        },
        ExprNode::Heaviside(x) => ExprTree::Heaviside {
            arg: Box::new(child(x)),
        },
        ExprNode::DiracDelta(x) => ExprTree::DiracDelta {
            arg: Box::new(child(x)),
        },
        ExprNode::Gamma(x) => ExprTree::Gamma {
            arg: Box::new(child(x)),
        },
        ExprNode::LogGamma(x) => ExprTree::LogGamma {
            arg: Box::new(child(x)),
        },
        ExprNode::Digamma(x) => ExprTree::Digamma {
            arg: Box::new(child(x)),
        },
        ExprNode::Erf(x) => ExprTree::Erf {
            arg: Box::new(child(x)),
        },
        ExprNode::Erfc(x) => ExprTree::Erfc {
            arg: Box::new(child(x)),
        },
        ExprNode::LambertW(x) => ExprTree::LambertW {
            arg: Box::new(child(x)),
        },
        ExprNode::Beta(a, b) => ExprTree::Beta {
            a: Box::new(child(a)),
            b: Box::new(child(b)),
        },
        ExprNode::Re(x) => ExprTree::Re {
            arg: Box::new(child(x)),
        },
        ExprNode::Im(x) => ExprTree::Im {
            arg: Box::new(child(x)),
        },
        ExprNode::Conjugate(x) => ExprTree::Conjugate {
            arg: Box::new(child(x)),
        },
        ExprNode::Arg(x) => ExprTree::Arg {
            arg: Box::new(child(x)),
        },
        ExprNode::Si(x) => ExprTree::Si {
            arg: Box::new(child(x)),
        },
        ExprNode::Ci(x) => ExprTree::Ci {
            arg: Box::new(child(x)),
        },
        ExprNode::Ei(x) => ExprTree::Ei {
            arg: Box::new(child(x)),
        },
        ExprNode::Li(x) => ExprTree::Li {
            arg: Box::new(child(x)),
        },
        ExprNode::Zeta(x) => ExprTree::Zeta {
            arg: Box::new(child(x)),
        },
        ExprNode::Polygamma(n, x) => ExprTree::Polygamma {
            n: Box::new(child(n)),
            arg: Box::new(child(x)),
        },
        ExprNode::KroneckerDelta(i, j) => ExprTree::KroneckerDelta {
            i: Box::new(child(i)),
            j: Box::new(child(j)),
        },
        ExprNode::Floor(x) => ExprTree::Floor {
            arg: Box::new(child(x)),
        },
        ExprNode::Ceiling(x) => ExprTree::Ceiling {
            arg: Box::new(child(x)),
        },
        ExprNode::Min(children) => ExprTree::Min {
            args: children.iter().map(|&c| child(c)).collect(),
        },
        ExprNode::Max(children) => ExprTree::Max {
            args: children.iter().map(|&c| child(c)).collect(),
        },
        ExprNode::Apply(sid, args) => ExprTree::Apply {
            name: arena.symbol_name(sid).to_owned(),
            args: args.iter().map(|&a| child(a)).collect(),
        },
        ExprNode::Lib(f, args) => ExprTree::Apply {
            name: f.name().to_owned(),
            args: args.iter().map(|&a| child(a)).collect(),
        },
        // The head is reserved: `from_json` refuses it, and `from_tree`
        // reads it as a user function, never as the internal one.
        ExprNode::Internal(f, args) => ExprTree::Apply {
            name: f.name().to_owned(),
            args: args.iter().map(|&a| child(a)).collect(),
        },
        ExprNode::Derivative(body, var) => ExprTree::Derivative {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
        },
        ExprNode::Integral(body, var) => ExprTree::Integral {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
        },
        ExprNode::DefiniteIntegral(body, var, lo, hi) => ExprTree::DefiniteIntegral {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
            lower: Box::new(child(lo)),
            upper: Box::new(child(hi)),
        },
        ExprNode::Sum(body, var, lo, hi) => ExprTree::Sum {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
            lower: Box::new(child(lo)),
            upper: Box::new(child(hi)),
        },
        ExprNode::Product_(body, var, lo, hi) => ExprTree::Product_ {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
            lower: Box::new(child(lo)),
            upper: Box::new(child(hi)),
        },
        ExprNode::Factorial(x) => ExprTree::Apply {
            name: "factorial".to_owned(),
            args: vec![child(x)],
        },
        ExprNode::Binomial(n, k) => ExprTree::Apply {
            name: "binomial".to_owned(),
            args: vec![child(n), child(k)],
        },
        ExprNode::BoolTrue => ExprTree::BoolTrue,
        ExprNode::BoolFalse => ExprTree::BoolFalse,
        ExprNode::Gt(a, b) => ExprTree::Gt {
            lhs: Box::new(child(a)),
            rhs: Box::new(child(b)),
        },
        ExprNode::Ge(a, b) => ExprTree::Ge {
            lhs: Box::new(child(a)),
            rhs: Box::new(child(b)),
        },
        ExprNode::Eq_(a, b) => ExprTree::Eq_ {
            lhs: Box::new(child(a)),
            rhs: Box::new(child(b)),
        },
        ExprNode::Ne(a, b) => ExprTree::Ne {
            lhs: Box::new(child(a)),
            rhs: Box::new(child(b)),
        },
        ExprNode::And(children) => ExprTree::And {
            args: children.iter().map(|&c| child(c)).collect(),
        },
        ExprNode::Or(children) => ExprTree::Or {
            args: children.iter().map(|&c| child(c)).collect(),
        },
        ExprNode::Not(x) => ExprTree::Not {
            arg: Box::new(child(x)),
        },
        ExprNode::Piecewise(children) => ExprTree::Piecewise {
            pieces: children
                .iter()
                .map(|&(val, cond)| (child(val), child(cond)))
                .collect(),
        },
        ExprNode::EmptySet => ExprTree::EmptySet,
        ExprNode::UniversalSet => ExprTree::UniversalSet,
        ExprNode::Interval(start, end, kind) => ExprTree::Interval {
            start: Box::new(child(start)),
            end: Box::new(child(end)),
            flags: kind.flag_bits(),
        },
        ExprNode::FiniteSet(elems) => ExprTree::FiniteSet {
            elements: elems.iter().map(|&e| child(e)).collect(),
        },
        ExprNode::SetUnion(sets) => ExprTree::SetUnion {
            sets: sets.iter().map(|&s| child(s)).collect(),
        },
        ExprNode::SetIntersection(sets) => ExprTree::SetIntersection {
            sets: sets.iter().map(|&s| child(s)).collect(),
        },
        ExprNode::SetComplement(a, b) => ExprTree::SetComplement {
            set: Box::new(child(a)),
            universe: Box::new(child(b)),
        },
        ExprNode::Limit(body, var, point) => ExprTree::Limit {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
            point: Box::new(child(point)),
        },
        ExprNode::Series(body, var, point, order) => ExprTree::Series {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
            point: Box::new(child(point)),
            order: Box::new(child(order)),
        },
        ExprNode::LaplaceTransform(body, t, s) => ExprTree::LaplaceTransform {
            body: Box::new(child(body)),
            t: Box::new(child(t)),
            s: Box::new(child(s)),
        },
        ExprNode::InverseLaplaceTransform(body, s, t) => ExprTree::InverseLaplaceTransform {
            body: Box::new(child(body)),
            s: Box::new(child(s)),
            t: Box::new(child(t)),
        },
        ExprNode::Residue(body, var, point) => ExprTree::Residue {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
            point: Box::new(child(point)),
        },
        ExprNode::RootOf(poly, var, index) => ExprTree::RootOf {
            poly: Box::new(child(poly)),
            var: (crate::base::walk::root_of_implied_var(arena, poly) != Some(var))
                .then(|| Box::new(child(var))),
            index: Box::new(child(index)),
        },
        ExprNode::DSolve(expr, func, var) => ExprTree::DSolve {
            expr: Box::new(child(expr)),
            func: Box::new(child(func)),
            var: Box::new(child(var)),
        },
        ExprNode::RootSum(poly, body, sumvar) => ExprTree::RootSum {
            poly: Box::new(child(poly)),
            body: Box::new(child(body)),
            sumvar: Box::new(child(sumvar)),
        },
        ExprNode::ConditionSet(var, condition) => ExprTree::ConditionSet {
            var: Box::new(child(var)),
            condition: Box::new(child(condition)),
        },
        ExprNode::Subs(body, var, point) => ExprTree::Subs {
            body: Box::new(child(body)),
            var: Box::new(child(var)),
            point: Box::new(child(point)),
        },
        ExprNode::ImageSet(var, body) => ExprTree::ImageSet {
            var: Box::new(child(var)),
            body: Box::new(child(body)),
        },
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// JSON documents: a tree and the declarations of its symbols
// ═══════════════════════════════════════════════════════════════════════════

/// The field of the root of a JSON document that holds the declarations.
const DECLARATIONS: &str = "declarations";

/// The field of the root of a JSON document that holds the kinds of the
/// symbols in [`DECLARATIONS`].  Not a field of their entries: the readers of
/// 0.63 and 0.64 refuse an entry with a field they do not know, and skip one
/// of the root.
const KINDS: &str = "kinds";

/// What is declared about the symbols of an expression: their facts (that
/// `x` is positive), their physical dimensions and the kinds of quantity they
/// stand for (an energy, not a torque), by name.
///
/// [`Expr::declarations`](crate::api::expr::Expr::declarations) collects
/// them, [`Context::declare`](crate::api::context::Context::declare) declares
/// them again, in another context or another program.  In between they are
/// saved with serde, as the list that
/// [`to_json`](crate::api::expr::Expr::to_json) describes under
/// `declarations`; here the entry of a symbol with a kind has it as one more
/// field, `"kind":"Energy"`.  Reading refuses an unknown fact, a malformed
/// dimension, a kind without a dimension and two entries of one name.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::tree::Declarations;
///
/// let ctx = Context::new();
/// let n = ctx.symbol_with("n", &[Assumption::Integer])?;
/// let declared = (&n + ctx.symbol("x")).declarations();
/// assert_eq!(declared.names().collect::<Vec<_>>(), ["n"]);
/// let text = serde_json::to_string(&declared).unwrap();
/// assert_eq!(text, r#"[{"name":"n","facts":["integer"]}]"#);
///
/// let other = Context::new();
/// other.declare(&serde_json::from_str::<Declarations>(&text).unwrap())?;
/// assert_eq!(other.symbol("n").is_integer(), Some(true));
/// # Ok::<(), SymplexError>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Vec<SavedDeclaration>", into = "Vec<SavedDeclaration>")]
pub struct Declarations(
    /// Of different names, in their order when they come from expressions.
    Vec<Declaration>,
);

impl Declarations {
    /// Is nothing declared?
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The names of the symbols about which something is declared.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|d| d.name.as_str())
    }

    pub(crate) fn as_slice(&self) -> &[Declaration] {
        &self.0
    }

    /// These declarations with the kinds of a document, which stand beside
    /// them.
    fn with_kinds(mut self, kinds: Vec<SavedKind>) -> Result<Self, String> {
        let mut places: BTreeMap<String, usize> = self
            .0
            .iter()
            .enumerate()
            .map(|(place, d)| (d.name.clone(), place))
            .collect();
        for SavedKind { name, kind } in kinds {
            // (a name is taken out, so a second kind of it finds none)
            let measure = places
                .remove(&name)
                .and_then(|place| self.0.get_mut(place))
                .and_then(|d| d.measure.as_mut())
                .filter(|m| m.kind.is_none());
            let Some(measure) = measure else {
                return Err(format!(
                    "the kind '{kind}' of '{name}' needs one declaration of '{name}' with a \
                     dimension, and no other kind"
                ));
            };
            measure.kind = Some(read_kind(&name, kind)?);
        }
        Ok(self)
    }
}

/// The name of the kind of the symbol `name`.
fn read_kind(name: &str, kind: String) -> Result<std::borrow::Cow<'static, str>, String> {
    if kind.is_empty() {
        return Err(format!("an empty kind in the declaration of '{name}'"));
    }
    Ok(kind.into())
}

impl From<Declarations> for Vec<SavedDeclaration> {
    fn from(declarations: Declarations) -> Self {
        declarations.0.iter().map(SavedDeclaration::new).collect()
    }
}

impl TryFrom<Vec<SavedDeclaration>> for Declarations {
    type Error = String;

    fn try_from(saved: Vec<SavedDeclaration>) -> Result<Self, String> {
        let mut names = std::collections::BTreeSet::new();
        let mut declarations = Vec::with_capacity(saved.len());
        for declaration in saved {
            if !names.insert(declaration.name.clone()) {
                return Err(format!("two declarations of '{}'", declaration.name));
            }
            declarations.push(declaration.read()?);
        }
        Ok(Declarations(declarations))
    }
}

/// What a JSON document says: an expression, and what is declared about its
/// symbols.
pub(crate) struct Document {
    pub(crate) tree: ExprTree,
    pub(crate) declarations: Declarations,
}

/// The written form of a document: `data`, an object, with one more field,
/// [`DECLARATIONS`], when something is declared about the symbols in it, and
/// another, [`KINDS`], when some of them were declared with a kind.  Without
/// them the text is that of `data`.  A reader that does not know a field
/// (`declarations`: 0.61 and before for a tree, 0.63 and before for a
/// certificate; `kinds`: 0.64 and before) skips it.
#[derive(Serialize)]
pub(crate) struct SavedDocument<T> {
    #[serde(flatten)]
    pub(crate) data: T,
    #[serde(flatten, serialize_with = "write_declarations")]
    pub(crate) declarations: Declarations,
}

/// The fields [`DECLARATIONS`] and [`KINDS`] of a document, each if it has
/// content.
fn write_declarations<S: serde::Serializer>(
    declarations: &Declarations,
    s: S,
) -> Result<S::Ok, S::Error> {
    DeclarationFields::new(declarations).serialize(s)
}

#[derive(Serialize)]
struct DeclarationFields {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    declarations: Vec<SavedDeclaration>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    kinds: Vec<SavedKind>,
}

impl DeclarationFields {
    fn new(declarations: &Declarations) -> Self {
        let mut fields = DeclarationFields {
            declarations: declarations.0.iter().map(SavedDeclaration::new).collect(),
            kinds: Vec::new(),
        };
        for d in &mut fields.declarations {
            if let Some(kind) = d.kind.take() {
                fields.kinds.push(SavedKind {
                    name: d.name.clone(),
                    kind,
                });
            }
        }
        fields
    }
}

/// An entry of [`KINDS`]: `{"name":"E","kind":"Energy"}`.  A list and not a
/// map from the names: the readers before 0.65 look at every object of a
/// document, and a symbol can be called `type` or `declarations`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedKind {
    name: String,
    kind: String,
}

/// The written form of a [`Declaration`]:
/// `{"name":"T","facts":["real","positive"],"dimension":{"time":1}}`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedDeclaration {
    name: String,
    /// By their keywords ([`Assumption::keyword`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    facts: Vec<String>,
    /// The exponents that are not 0, by the key of the base quantity
    /// ([`BASE_QUANTITIES`]), in whole steps: 0.5 for a square root.  Empty
    /// for a pure number, absent when no dimension is declared.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "read_exponents"
    )]
    dimension: Option<BTreeMap<String, serde_json::Number>>,
    /// The name of the kind, `"Energy"`; only with a dimension.  In a document
    /// it stands in [`KINDS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
}

/// The exponents of a dimension.  Two for one base quantity are an error: a
/// map would keep the last without a word.
fn read_exponents<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<BTreeMap<String, serde_json::Number>>, D::Error> {
    struct Exponents;
    impl<'de> serde::de::Visitor<'de> for Exponents {
        type Value = BTreeMap<String, serde_json::Number>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(r#"the exponents of a dimension, as {"length":1,"time":-2}"#)
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut exponents = BTreeMap::new();
            while let Some((key, exponent)) = map.next_entry::<String, _>()? {
                if exponents.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "two exponents of `{key}` in one dimension"
                    )));
                }
                exponents.insert(key, exponent);
            }
            Ok(exponents)
        }
    }
    d.deserialize_map(Exponents).map(Some)
}

impl SavedDeclaration {
    fn new(declaration: &Declaration) -> Self {
        let exponents = |d: DimValue| {
            let bases = BASE_QUANTITIES.iter().zip(d.0);
            bases
                .filter(|&(_, halves)| halves != 0)
                .filter_map(|(base, halves)| {
                    let exponent = if halves % 2 == 0 {
                        Some(serde_json::Number::from(halves / 2))
                    } else {
                        serde_json::Number::from_f64(f64::from(halves) / 2.0)
                    };
                    Some((base.key.to_owned(), exponent?))
                })
                .collect()
        };
        SavedDeclaration {
            name: declaration.name.clone(),
            facts: declaration.facts.iter().map(|f| f.keyword()).collect(),
            dimension: declaration.measure.as_ref().map(|m| exponents(m.dimension)),
            kind: declaration
                .measure
                .as_ref()
                .and_then(|m| m.kind.as_deref().map(str::to_owned)),
        }
    }

    /// What it says, or what is wrong with it.
    fn read(self) -> Result<Declaration, String> {
        let name = self.name;
        let facts = self
            .facts
            .iter()
            .map(|word| {
                Assumption::from_keyword(word)
                    .ok_or_else(|| format!("unknown fact '{word}' in the declaration of '{name}'"))
            })
            .collect::<Result<_, _>>()?;
        let read_dimension = |exponents: BTreeMap<String, serde_json::Number>| {
            let mut dimension = DimValue::default();
            for (key, exponent) in exponents {
                let Some(place) = BASE_QUANTITIES.iter().position(|base| base.key == key) else {
                    let known = BASE_QUANTITIES.map(|base| base.key).join(", ");
                    return Err(format!(
                        "unknown base quantity `{key}` in the declaration of '{name}'; there are {known}"
                    ));
                };
                let halves = exponent
                    .as_f64()
                    .and_then(|x| crate::base::cast::f64_to_i64(2.0 * x))
                    .and_then(|h| i8::try_from(h).ok());
                let Some(halves) = halves else {
                    return Err(format!(
                        "malformed dimension in the declaration of '{name}': {key} to the power {exponent}"
                    ));
                };
                dimension.0[place] = halves;
            }
            Ok(dimension)
        };
        let mut measure = self
            .dimension
            .map(read_dimension)
            .transpose()?
            .map(Measure::from);
        if let Some(kind) = self.kind {
            let Some(measure) = &mut measure else {
                return Err(format!(
                    "a kind without a dimension in the declaration of '{name}'"
                ));
            };
            measure.kind = Some(read_kind(&name, kind)?);
        }
        Ok(Declaration {
            name,
            facts,
            measure,
        })
    }
}

/// What is declared about the symbols of the expressions `roots`, by name:
/// for the symbols that occur (bound ones too) and carry a fact or a
/// dimension, and the unknown functions whose name has a dimension, as `x` in
/// `x(t)`.  Of the facts a few from which the others follow.  The library's
/// own dummy symbols are left out: read by name, their facts would be
/// declared on a symbol of the user's.
pub(crate) fn declarations_in(
    arena: &Arena,
    roots: impl IntoIterator<Item = ExprId>,
) -> Declarations {
    let mut declared: BTreeMap<&str, (Assumptions, Option<&Measure>)> = BTreeMap::new();
    for root in roots {
        for id in crate::base::walk::post_order_ids(arena, root) {
            let (symbol, facts) = match arena.node(id) {
                ExprNode::Symbol(s) => (*s, arena.symbol_assumptions(*s)),
                ExprNode::Apply(s, _) => (*s, Assumptions::default()),
                _ => continue,
            };
            let measure = arena.symbols.measure(symbol);
            if (facts == Assumptions::default() && measure.is_none())
                || arena.is_internal_symbol(symbol)
            {
                continue;
            }
            let entry = declared.entry(arena.symbol_name(symbol)).or_default();
            entry.0.merge(&facts);
            entry.1 = measure;
        }
    }
    Declarations(
        declared
            .into_iter()
            .map(|(name, (facts, measure))| Declaration {
                name: name.to_owned(),
                facts: facts.generators(),
                measure: measure.cloned(),
            })
            .collect(),
    )
}

/// The document of a JSON text: its declarations, and its tree as
/// [`tree_from_value`] checks it.
///
/// # Errors
///
/// The JSON error if the text is not a document, or a custom one for an
/// unknown fact, a malformed dimension, two declarations of one name, or
/// anything [`tree_from_value`] refuses.
pub(crate) fn read_document(json: &str) -> Result<Document, serde_json::Error> {
    let mut value: serde_json::Value = serde_json::from_str(json)?;
    let declarations = take_declarations(json, &mut value)?;
    Ok(Document {
        tree: tree_from_value(value)?,
        declarations,
    })
}

/// The declarations of the JSON document `json`, which `document` is, taken
/// out of its root, with their kinds.
fn take_declarations(
    json: &str,
    document: &mut serde_json::Value,
) -> Result<Declarations, serde_json::Error> {
    use serde::de::Error as _;
    /// Its other fields are skipped.
    #[derive(Deserialize)]
    struct Root {
        #[serde(default)]
        declarations: Declarations,
        #[serde(default)]
        kinds: Vec<SavedKind>,
    }
    let Some(root) = document.as_object_mut() else {
        return Ok(Declarations::default());
    };
    let (declarations, kinds) = (root.remove(DECLARATIONS), root.remove(KINDS));
    if declarations.is_none() && kinds.is_none() {
        return Ok(Declarations::default());
    }
    // From the text: a value has lost what stands there twice.
    let root: Root = serde_json::from_str(json)?;
    root.declarations
        .with_kinds(root.kinds)
        .map_err(serde_json::Error::custom)
}

/// The data of a JSON document that holds trees in a structure of its own
/// (a certificate), and its declarations.  Its trees are checked as
/// [`tree_from_value`] checks one.
///
/// # Errors
///
/// As [`read_document`].
pub(crate) fn read_data<T: serde::de::DeserializeOwned>(
    json: &str,
) -> Result<(T, Declarations), serde_json::Error> {
    // From the text, not from the value: that has lost a field that stands
    // there twice.
    let data = serde_json::from_str(json)?;
    let mut value: serde_json::Value = serde_json::from_str(json)?;
    let declarations = take_declarations(json, &mut value)?;
    check_trees(&value)?;
    Ok((data, declarations))
}

// ═══════════════════════════════════════════════════════════════════════════
// ExprTree → ExprId (deserialization direction)
// ═══════════════════════════════════════════════════════════════════════════

/// The [`ExprTree`] of a JSON value that [`check_trees`] accepts.
///
/// # Errors
///
/// The JSON error if the value is not an `ExprTree`, or that of
/// [`check_trees`].
fn tree_from_value(value: serde_json::Value) -> Result<ExprTree, serde_json::Error> {
    check_trees(&value)?;
    serde_json::from_value(value)
}

/// Check the trees in a JSON value.  Every `Num`: its
/// numerator and denominator must be decimal integers and the denominator
/// nonzero.  ([`tree_to_expr`] reads a malformed number as 0.)  Every
/// `Apply` is checked too: its head must not be one of the reserved names
/// of the limit engine's internal functions (`__ei_asym`, which would take
/// on its asymptotic semantics), and a library function must have an
/// argument count it takes.
///
/// [`DECLARATIONS`] stand in the root, where [`take_declarations`] has taken
/// them out.  One document pasted into another has them further down, where they
/// would be lost without a word.
///
/// # Errors
///
/// One for a malformed number or `Apply` and for declarations below the root.
fn check_trees(value: &serde_json::Value) -> Result<(), serde_json::Error> {
    use serde::de::Error as _;
    let mut stack: Vec<&serde_json::Value> = vec![value];
    while let Some(v) = stack.pop() {
        match v {
            serde_json::Value::Object(map) => {
                if map.contains_key(DECLARATIONS) {
                    return Err(serde_json::Error::custom(
                        "'declarations' below the root: they are read in the root only",
                    ));
                }
                if map.get("type").and_then(serde_json::Value::as_str) == Some("Num") {
                    let part = |key: &str| {
                        map.get(key)
                            .and_then(serde_json::Value::as_str)
                            .and_then(|s| s.parse::<Integer>().ok())
                    };
                    match (part("numer"), part("denom")) {
                        (Some(_), Some(d)) if d != 0 => {}
                        _ => {
                            return Err(serde_json::Error::custom(format!(
                                "malformed number (decimal numerator and nonzero denominator \
                                 expected): {v}"
                            )));
                        }
                    }
                }
                if map.get("type").and_then(serde_json::Value::as_str) == Some("Apply")
                    && let Some(name) = map.get("name").and_then(serde_json::Value::as_str)
                {
                    let n = map
                        .get("args")
                        .and_then(serde_json::Value::as_array)
                        .map_or(0, Vec::len);
                    if crate::base::func::Func::is_internal_name(name) {
                        return Err(serde_json::Error::custom(format!(
                            "function name '{name}' is reserved for internal use"
                        )));
                    }
                    if let Some(f) = crate::base::libfn::LibFn::from_name(name)
                        && !f.arity().accepts(n)
                    {
                        return Err(serde_json::Error::custom(format!(
                            "{name} takes {}, got {n}",
                            crate::base::func::Func::from(f).spec().arity
                        )));
                    }
                }
                stack.extend(map.values());
            }
            serde_json::Value::Array(items) => stack.extend(items),
            _ => {}
        }
    }
    Ok(())
}

/// Convert a standalone [`ExprTree`] back into an arena expression.
///
/// The resulting expression is fully canonicalized (it goes through
/// the arena's canonical constructors).  A malformed number reads as 0
/// ([`tree_from_value`] rejects one), and `n/0` is `n·0⁻¹` (`zoo`, or
/// `nan` for `0/0`), not a panic.
///
/// Post-order over an explicit stack: the children of a node
/// ([`ExprTree::head_and_children`]) are converted before the node, which
/// finds their expressions by their addresses ([`child_expr`]).  Up to 0.58
/// the conversion called itself once per level, and a tree nested 100,000
/// deep (built in code: JSON text has serde's depth limit) overflowed the
/// stack, which aborts the process.
pub(crate) fn tree_to_expr(arena: &mut Arena, tree: &ExprTree) -> ExprId {
    enum Visit<'t> {
        Enter(&'t ExprTree),
        Leave(&'t ExprTree, Vec<&'t ExprTree>),
    }
    let mut done = Converted::default();
    let mut last = arena.nan;
    let mut stack = vec![Visit::Enter(tree)];
    while let Some(visit) = stack.pop() {
        match visit {
            Visit::Enter(node) => {
                let children = node.head_and_children().1.unwrap_or_default();
                stack.push(Visit::Leave(node, children.clone()));
                stack.extend(children.into_iter().map(Visit::Enter));
            }
            Visit::Leave(node, children) => {
                last = node_to_expr(arena, &done, node);
                // Only the parent asks for a child: the map stays as small
                // as the frontier.
                for child in children {
                    done.remove(&std::ptr::from_ref(child));
                }
                done.insert(std::ptr::from_ref(node), last);
            }
        }
    }
    // The root is the last node left.
    last
}

/// The expressions of the nodes converted so far whose parent is still to
/// come, by the address of the node (a tree owns its nodes: no two share
/// one).
type Converted = rustc_hash::FxHashMap<*const ExprTree, ExprId>;

/// The expression of a child of the node being converted.  A child that
/// [`ExprTree::head_and_children`] did not list is converted here (the
/// result is the same; only the depth is then bounded by the stack).
fn child_expr(arena: &mut Arena, done: &Converted, child: &ExprTree) -> ExprId {
    match done.get(&std::ptr::from_ref(child)) {
        Some(&id) => id,
        None => {
            debug_assert!(
                false,
                "head_and_children missed a child of an ExprTree node"
            );
            tree_to_expr(arena, child)
        }
    }
}

/// One node of [`tree_to_expr`], its children already converted.
fn node_to_expr(arena: &mut Arena, done: &Converted, tree: &ExprTree) -> ExprId {
    match tree {
        ExprTree::Num { numer, denom } => {
            let n: Integer = numer.parse().unwrap_or_default();
            let d: Integer = denom.parse().unwrap_or_else(|_| Integer::from(1));
            if d == 0 {
                let n = arena.num_ratio(Rational::from(n));
                let inv = arena.pow(arena.zero, arena.neg_one);
                return arena.mul(&[n, inv]);
            }
            let r = Rational::from_parts(n, d);
            let nid = arena.intern_num(r);
            arena.make(ExprNode::Num(nid))
        }
        ExprTree::Symbol { name } => arena.symbol(name),
        ExprTree::Pi => arena.pi,
        ExprTree::E => arena.e_const,
        ExprTree::ImaginaryUnit => arena.i_unit,
        ExprTree::EulerGamma => arena.euler_gamma,
        ExprTree::Catalan => arena.catalan,
        ExprTree::GoldenRatio => arena.golden_ratio,
        ExprTree::PhysicalConstant { name, value } => {
            let val_id = child_expr(arena, done, value);
            arena.physical_constant(name, val_id)
        }
        ExprTree::Infinity => arena.infinity,
        ExprTree::NegInfinity => arena.neg_infinity,
        ExprTree::ComplexInfinity => arena.complex_infinity,
        ExprTree::NaN => arena.nan,
        ExprTree::Add { terms } => {
            let ids: Vec<ExprId> = terms.iter().map(|t| child_expr(arena, done, t)).collect();
            arena.add(&ids)
        }
        ExprTree::Mul { factors } => {
            let ids: Vec<ExprId> = factors.iter().map(|f| child_expr(arena, done, f)).collect();
            arena.mul(&ids)
        }
        ExprTree::Pow { base, exp } => {
            let b = child_expr(arena, done, base);
            let e = child_expr(arena, done, exp);
            arena.pow(b, e)
        }
        ExprTree::Neg { inner } => {
            let x = child_expr(arena, done, inner);
            arena.neg(x)
        }
        ExprTree::Sin { arg } => {
            let x = child_expr(arena, done, arg);
            arena.sin(x)
        }
        ExprTree::Cos { arg } => {
            let x = child_expr(arena, done, arg);
            arena.cos(x)
        }
        ExprTree::Tan { arg } => {
            let x = child_expr(arena, done, arg);
            arena.tan(x)
        }
        ExprTree::Exp { arg } => {
            let x = child_expr(arena, done, arg);
            arena.exp(x)
        }
        ExprTree::Ln { arg } => {
            let x = child_expr(arena, done, arg);
            arena.ln(x)
        }
        ExprTree::Sqrt { arg } => {
            // Legacy compatibility: convert to Pow(arg, 1/2)
            let x = child_expr(arena, done, arg);
            arena.sqrt(x) // which now produces Pow(x, 1/2)
        }
        ExprTree::Abs { arg } => {
            let x = child_expr(arena, done, arg);
            arena.abs(x)
        }
        ExprTree::Asin { arg } => {
            let x = child_expr(arena, done, arg);
            arena.asin(x)
        }
        ExprTree::Acos { arg } => {
            let x = child_expr(arena, done, arg);
            arena.acos(x)
        }
        ExprTree::Atan { arg } => {
            let x = child_expr(arena, done, arg);
            arena.atan(x)
        }
        ExprTree::Atan2 { y, x } => {
            let yid = child_expr(arena, done, y);
            let xid = child_expr(arena, done, x);
            arena.atan2(yid, xid)
        }
        ExprTree::Sinh { arg } => {
            let x = child_expr(arena, done, arg);
            arena.sinh(x)
        }
        ExprTree::Cosh { arg } => {
            let x = child_expr(arena, done, arg);
            arena.cosh(x)
        }
        ExprTree::Tanh { arg } => {
            let x = child_expr(arena, done, arg);
            arena.tanh(x)
        }
        ExprTree::Asinh { arg } => {
            let x = child_expr(arena, done, arg);
            arena.asinh(x)
        }
        ExprTree::Acosh { arg } => {
            let x = child_expr(arena, done, arg);
            arena.acosh(x)
        }
        ExprTree::Atanh { arg } => {
            let x = child_expr(arena, done, arg);
            arena.atanh(x)
        }
        ExprTree::Sign { arg } => {
            let x = child_expr(arena, done, arg);
            arena.sign(x)
        }
        ExprTree::Heaviside { arg } => {
            let x = child_expr(arena, done, arg);
            arena.heaviside(x)
        }
        ExprTree::DiracDelta { arg } => {
            let x = child_expr(arena, done, arg);
            arena.dirac_delta(x)
        }
        ExprTree::Gamma { arg } => {
            let x = child_expr(arena, done, arg);
            arena.gamma(x)
        }
        ExprTree::LogGamma { arg } => {
            let x = child_expr(arena, done, arg);
            arena.log_gamma(x)
        }
        ExprTree::Digamma { arg } => {
            let x = child_expr(arena, done, arg);
            arena.digamma(x)
        }
        ExprTree::Erf { arg } => {
            let x = child_expr(arena, done, arg);
            arena.erf(x)
        }
        ExprTree::Erfc { arg } => {
            let x = child_expr(arena, done, arg);
            arena.erfc(x)
        }
        ExprTree::LambertW { arg } => {
            let x = child_expr(arena, done, arg);
            arena.lambertw(x)
        }
        ExprTree::Beta { a, b } => {
            let aid = child_expr(arena, done, a);
            let bid = child_expr(arena, done, b);
            arena.beta(aid, bid)
        }
        ExprTree::Re { arg } => {
            let x = child_expr(arena, done, arg);
            arena.re(x)
        }
        ExprTree::Im { arg } => {
            let x = child_expr(arena, done, arg);
            arena.im(x)
        }
        ExprTree::Conjugate { arg } => {
            let x = child_expr(arena, done, arg);
            arena.conjugate(x)
        }
        ExprTree::Arg { arg } => {
            let x = child_expr(arena, done, arg);
            arena.arg(x)
        }
        ExprTree::Si { arg } => {
            let x = child_expr(arena, done, arg);
            arena.si(x)
        }
        ExprTree::Ci { arg } => {
            let x = child_expr(arena, done, arg);
            arena.ci(x)
        }
        ExprTree::Ei { arg } => {
            let x = child_expr(arena, done, arg);
            arena.ei(x)
        }
        ExprTree::Li { arg } => {
            let x = child_expr(arena, done, arg);
            arena.li(x)
        }
        ExprTree::Zeta { arg } => {
            let x = child_expr(arena, done, arg);
            arena.zeta(x)
        }
        ExprTree::Polygamma { n, arg } => {
            let nid = child_expr(arena, done, n);
            let x = child_expr(arena, done, arg);
            arena.polygamma(nid, x)
        }
        ExprTree::KroneckerDelta { i, j } => {
            let iid = child_expr(arena, done, i);
            let jid = child_expr(arena, done, j);
            arena.kronecker_delta(iid, jid)
        }
        ExprTree::Floor { arg } => {
            let x = child_expr(arena, done, arg);
            arena.floor(x)
        }
        ExprTree::Ceiling { arg } => {
            let x = child_expr(arena, done, arg);
            arena.ceiling(x)
        }
        ExprTree::Min { args } => {
            let ids: smallvec::SmallVec<[ExprId; 4]> =
                args.iter().map(|a| child_expr(arena, done, a)).collect();
            arena.make(ExprNode::Min(ids))
        }
        ExprTree::Max { args } => {
            let ids: smallvec::SmallVec<[ExprId; 4]> =
                args.iter().map(|a| child_expr(arena, done, a)).collect();
            arena.make(ExprNode::Max(ids))
        }
        // `to_tree` writes the built-in `Factorial` / `Binomial` nodes as
        // `Apply` (as the parser reads them); map them back so the round
        // trip is the identity.
        ExprTree::Apply { name, args } if name == "factorial" && args.len() == 1 => {
            let x = child_expr(arena, done, &args[0]);
            arena.factorial(x)
        }
        ExprTree::Apply { name, args } if name == "binomial" && args.len() == 2 => {
            let n = child_expr(arena, done, &args[0]);
            let k = child_expr(arena, done, &args[1]);
            arena.binomial(n, k)
        }
        // The branch `k` of Lambert W (`W(x, 0)` is the principal-branch node).
        ExprTree::Apply { name, args } if name == "lambertw" && args.len() == 2 => {
            let x = child_expr(arena, done, &args[0]);
            let k = child_expr(arena, done, &args[1]);
            arena.lambertw_branch(x, k)
        }
        // A built-in name is the built-in function, as `Context::apply` and
        // the parser read it (a library function's JSON form is its name);
        // any other name, or a built-in name with an argument count the
        // function does not take (which `from_json` refuses), is an
        // undefined function.
        ExprTree::Apply { name, args } => {
            let arg_ids: Vec<ExprId> = args.iter().map(|a| child_expr(arena, done, a)).collect();
            if let Some(Ok(id)) = crate::output::parse::builtin_call(arena, name, &arg_ids) {
                return id;
            }
            let sym_id = arena.symbols.intern(name);
            let sv: smallvec::SmallVec<[ExprId; 2]> = arg_ids.into_iter().collect();
            arena.make(ExprNode::Apply(sym_id, sv))
        }
        ExprTree::Derivative { body, var } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            arena.make(ExprNode::Derivative(b, v))
        }
        ExprTree::Integral { body, var } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            arena.make(ExprNode::Integral(b, v))
        }
        ExprTree::DefiniteIntegral {
            body,
            var,
            lower,
            upper,
        } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            let lo = child_expr(arena, done, lower);
            let hi = child_expr(arena, done, upper);
            arena.definite_integral(b, v, lo, hi)
        }
        ExprTree::Sum {
            body,
            var,
            lower,
            upper,
        } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            let lo = child_expr(arena, done, lower);
            let hi = child_expr(arena, done, upper);
            arena.make(ExprNode::Sum(b, v, lo, hi))
        }
        ExprTree::Product_ {
            body,
            var,
            lower,
            upper,
        } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            let lo = child_expr(arena, done, lower);
            let hi = child_expr(arena, done, upper);
            arena.make(ExprNode::Product_(b, v, lo, hi))
        }
        ExprTree::BoolTrue => arena.bool_true,
        ExprTree::BoolFalse => arena.bool_false,
        ExprTree::Gt { lhs, rhs } => {
            let l = child_expr(arena, done, lhs);
            let r = child_expr(arena, done, rhs);
            arena.gt(l, r)
        }
        ExprTree::Ge { lhs, rhs } => {
            let l = child_expr(arena, done, lhs);
            let r = child_expr(arena, done, rhs);
            arena.ge(l, r)
        }
        ExprTree::Eq_ { lhs, rhs } => {
            let l = child_expr(arena, done, lhs);
            let r = child_expr(arena, done, rhs);
            arena.eq_(l, r)
        }
        ExprTree::Ne { lhs, rhs } => {
            let l = child_expr(arena, done, lhs);
            let r = child_expr(arena, done, rhs);
            arena.ne_(l, r)
        }
        ExprTree::And { args } => {
            let ids: Vec<ExprId> = args.iter().map(|a| child_expr(arena, done, a)).collect();
            arena.and(&ids)
        }
        ExprTree::Or { args } => {
            let ids: Vec<ExprId> = args.iter().map(|a| child_expr(arena, done, a)).collect();
            arena.or(&ids)
        }
        ExprTree::Not { arg } => {
            let x = child_expr(arena, done, arg);
            arena.not(x)
        }
        ExprTree::Piecewise { pieces } => {
            let pairs: smallvec::SmallVec<[(ExprId, ExprId); 3]> = pieces
                .iter()
                .map(|(val, cond)| (child_expr(arena, done, val), child_expr(arena, done, cond)))
                .collect();
            arena.piecewise(&pairs)
        }
        ExprTree::EmptySet => arena.make(ExprNode::EmptySet),
        ExprTree::UniversalSet => arena.make(ExprNode::UniversalSet),
        // The set constructors are canonical: a tree edited (or written by
        // hand) to `{1, 1}` or `[5, 3]` reads back as `{1}` or `∅`, `==` to
        // the set built directly.
        ExprTree::Interval { start, end, flags } => {
            let s = child_expr(arena, done, start);
            let e = child_expr(arena, done, end);
            arena.make(ExprNode::Interval(
                s,
                e,
                IntervalKind::from_flag_bits(*flags),
            ))
        }
        ExprTree::FiniteSet { elements } => {
            let ids: smallvec::SmallVec<[ExprId; 4]> = elements
                .iter()
                .map(|e| child_expr(arena, done, e))
                .collect();
            arena.finite_set(&ids)
        }
        ExprTree::SetUnion { sets } => {
            let ids: smallvec::SmallVec<[ExprId; 4]> =
                sets.iter().map(|s| child_expr(arena, done, s)).collect();
            arena.set_union(&ids)
        }
        ExprTree::SetIntersection { sets } => {
            let ids: smallvec::SmallVec<[ExprId; 4]> =
                sets.iter().map(|s| child_expr(arena, done, s)).collect();
            arena.set_intersection(&ids)
        }
        ExprTree::SetComplement { set, universe } => {
            let s = child_expr(arena, done, set);
            let u = child_expr(arena, done, universe);
            arena.set_complement(s, u)
        }
        ExprTree::Limit { body, var, point } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            let p = child_expr(arena, done, point);
            arena.make(ExprNode::Limit(b, v, p))
        }
        ExprTree::Series {
            body,
            var,
            point,
            order,
        } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            let p = child_expr(arena, done, point);
            let o = child_expr(arena, done, order);
            arena.make(ExprNode::Series(b, v, p, o))
        }
        ExprTree::LaplaceTransform { body, t, s } => {
            let b = child_expr(arena, done, body);
            let ti = child_expr(arena, done, t);
            let si = child_expr(arena, done, s);
            arena.make(ExprNode::LaplaceTransform(b, ti, si))
        }
        ExprTree::InverseLaplaceTransform { body, s, t } => {
            let b = child_expr(arena, done, body);
            let si = child_expr(arena, done, s);
            let ti = child_expr(arena, done, t);
            arena.make(ExprNode::InverseLaplaceTransform(b, si, ti))
        }
        ExprTree::Residue { body, var, point } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            let p = child_expr(arena, done, point);
            arena.make(ExprNode::Residue(b, v, p))
        }
        ExprTree::RootOf { poly, var, index } => {
            let p = child_expr(arena, done, poly);
            let v = match var {
                Some(v) => child_expr(arena, done, v),
                None => root_of_legacy_var(arena, p),
            };
            let i = child_expr(arena, done, index);
            arena.make(ExprNode::RootOf(p, v, i))
        }
        ExprTree::DSolve { expr, func, var } => {
            let e = child_expr(arena, done, expr);
            let f = child_expr(arena, done, func);
            let v = child_expr(arena, done, var);
            arena.make(ExprNode::DSolve(e, f, v))
        }
        ExprTree::RootSum { poly, body, sumvar } => {
            let p = child_expr(arena, done, poly);
            let b = child_expr(arena, done, body);
            let s = child_expr(arena, done, sumvar);
            arena.make(ExprNode::RootSum(p, b, s))
        }
        ExprTree::ConditionSet { var, condition } => {
            let v = child_expr(arena, done, var);
            let c = child_expr(arena, done, condition);
            arena.make(ExprNode::ConditionSet(v, c))
        }
        ExprTree::Subs { body, var, point } => {
            let b = child_expr(arena, done, body);
            let v = child_expr(arena, done, var);
            let p = child_expr(arena, done, point);
            crate::transforms::subs::subs(arena, b, v, p)
        }
        ExprTree::ImageSet { var, body } => {
            let v = child_expr(arena, done, var);
            let b = child_expr(arena, done, body);
            arena.make(ExprNode::ImageSet(v, b))
        }
    }
}

/// The variable of a `RootOf` tree that does not name one: the only
/// symbol of `poly`; for a tree written before 0.29 whose polynomial has
/// several, the first met (the one evaluation used then); for a constant
/// polynomial, which has no roots, a symbol `x` (bound, so it cannot clash
/// with an `x` outside).
fn root_of_legacy_var(arena: &mut Arena, poly: ExprId) -> ExprId {
    match crate::base::walk::free_symbols(arena, poly).first() {
        Some(&v) => v,
        None => arena.symbol("x"),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// srepr and DOT (0.9.1)
// ═══════════════════════════════════════════════════════════════════════════

/// A name between single quotes, as Python's `repr` writes it.
fn quoted(name: &str) -> String {
    name.replace('\\', "\\\\").replace('\'', "\\'")
}

impl ExprTree {
    /// The constructor head and the ordered children of this node.
    ///
    /// `None` children marks an atom (printed as the bare head); `Some`
    /// marks a compound node (printed as `head(child, …)`, even with zero
    /// children).  Heads follow SymPy's `srepr` where SymPy has the node
    /// (`Integer`, `Rational`, `Symbol('x')`, `Add`, `Mul`, `Pow`, `sin`,
    /// `log`, `StrictGreaterThan`, `Interval`, …) and the symplex name
    /// otherwise (`Neg`, `DefiniteIntegral`, `Series`, `RootSum`).
    fn head_and_children(&self) -> (String, Option<Vec<&ExprTree>>) {
        type Parts<'t> = (String, Option<Vec<&'t ExprTree>>);
        fn one<'t>(head: &str, a: &'t ExprTree) -> Parts<'t> {
            (head.to_string(), Some(vec![a]))
        }
        fn two<'t>(head: &str, a: &'t ExprTree, b: &'t ExprTree) -> Parts<'t> {
            (head.to_string(), Some(vec![a, b]))
        }
        fn many<'t>(head: &str, items: &'t [ExprTree]) -> Parts<'t> {
            (head.to_string(), Some(items.iter().collect()))
        }
        fn atom<'t>(head: &str) -> Parts<'t> {
            (head.to_string(), None)
        }
        match self {
            ExprTree::Num { numer, denom } => {
                if denom == "1" {
                    atom(&format!("Integer({numer})"))
                } else {
                    atom(&format!("Rational({numer}, {denom})"))
                }
            }
            ExprTree::Symbol { name } => atom(&format!("Symbol('{}')", quoted(name))),
            ExprTree::Pi => atom("pi"),
            ExprTree::E => atom("E"),
            ExprTree::ImaginaryUnit => atom("I"),
            ExprTree::EulerGamma => atom("EulerGamma"),
            ExprTree::Catalan => atom("Catalan"),
            ExprTree::GoldenRatio => atom("GoldenRatio"),
            ExprTree::PhysicalConstant { name, value } => {
                one(&format!("PhysicalConstant('{}')", quoted(name)), value)
            }
            ExprTree::Infinity => atom("oo"),
            ExprTree::NegInfinity => atom("-oo"),
            ExprTree::ComplexInfinity => atom("zoo"),
            ExprTree::NaN => atom("nan"),
            ExprTree::Add { terms } => many("Add", terms),
            ExprTree::Mul { factors } => many("Mul", factors),
            ExprTree::Pow { base, exp } => two("Pow", base, exp),
            ExprTree::Neg { inner } => one("Neg", inner),
            ExprTree::Sin { arg } => one("sin", arg),
            ExprTree::Cos { arg } => one("cos", arg),
            ExprTree::Tan { arg } => one("tan", arg),
            ExprTree::Exp { arg } => one("exp", arg),
            ExprTree::Ln { arg } => one("log", arg),
            ExprTree::Sqrt { arg } => one("sqrt", arg),
            ExprTree::Abs { arg } => one("Abs", arg),
            ExprTree::Asin { arg } => one("asin", arg),
            ExprTree::Acos { arg } => one("acos", arg),
            ExprTree::Atan { arg } => one("atan", arg),
            ExprTree::Atan2 { y, x } => two("atan2", y, x),
            ExprTree::Sinh { arg } => one("sinh", arg),
            ExprTree::Cosh { arg } => one("cosh", arg),
            ExprTree::Tanh { arg } => one("tanh", arg),
            ExprTree::Asinh { arg } => one("asinh", arg),
            ExprTree::Acosh { arg } => one("acosh", arg),
            ExprTree::Atanh { arg } => one("atanh", arg),
            ExprTree::Sign { arg } => one("sign", arg),
            ExprTree::Heaviside { arg } => one("Heaviside", arg),
            ExprTree::DiracDelta { arg } => one("DiracDelta", arg),
            ExprTree::Gamma { arg } => one("gamma", arg),
            ExprTree::LogGamma { arg } => one("loggamma", arg),
            ExprTree::Digamma { arg } => one("digamma", arg),
            ExprTree::Erf { arg } => one("erf", arg),
            ExprTree::Erfc { arg } => one("erfc", arg),
            ExprTree::LambertW { arg } => one("LambertW", arg),
            ExprTree::Beta { a, b } => two("beta", a, b),
            ExprTree::Re { arg } => one("re", arg),
            ExprTree::Im { arg } => one("im", arg),
            ExprTree::Conjugate { arg } => one("conjugate", arg),
            ExprTree::Arg { arg } => one("arg", arg),
            ExprTree::Si { arg } => one("Si", arg),
            ExprTree::Ci { arg } => one("Ci", arg),
            ExprTree::Ei { arg } => one("Ei", arg),
            ExprTree::Li { arg } => one("li", arg),
            ExprTree::Zeta { arg } => one("zeta", arg),
            ExprTree::Polygamma { n, arg } => two("polygamma", n, arg),
            ExprTree::KroneckerDelta { i, j } => two("KroneckerDelta", i, j),
            ExprTree::Floor { arg } => one("floor", arg),
            ExprTree::Ceiling { arg } => one("ceiling", arg),
            ExprTree::Min { args } => many("Min", args),
            ExprTree::Max { args } => many("Max", args),
            ExprTree::BoolTrue => atom("true"),
            ExprTree::BoolFalse => atom("false"),
            ExprTree::Gt { lhs, rhs } => two("StrictGreaterThan", lhs, rhs),
            ExprTree::Ge { lhs, rhs } => two("GreaterThan", lhs, rhs),
            ExprTree::Eq_ { lhs, rhs } => two("Equality", lhs, rhs),
            ExprTree::Ne { lhs, rhs } => two("Unequality", lhs, rhs),
            ExprTree::And { args } => many("And", args),
            ExprTree::Or { args } => many("Or", args),
            ExprTree::Not { arg } => one("Not", arg),
            ExprTree::Piecewise { pieces } => (
                "Piecewise".to_string(),
                Some(pieces.iter().flat_map(|(v, c)| [v, c]).collect()),
            ),
            // SymPy's head for the branch `k` of Lambert W, `LambertW(x, k)`.
            ExprTree::Apply { name, args } if name == "lambertw" => many("LambertW", args),
            ExprTree::Apply { name, args } => many(name, args),
            ExprTree::Derivative { body, var } => two("Derivative", body, var),
            ExprTree::Integral { body, var } => two("Integral", body, var),
            ExprTree::DefiniteIntegral {
                body,
                var,
                lower,
                upper,
            } => (
                "DefiniteIntegral".to_string(),
                Some(vec![body, var, lower, upper]),
            ),
            ExprTree::Sum {
                body,
                var,
                lower,
                upper,
            } => ("Sum".to_string(), Some(vec![body, var, lower, upper])),
            ExprTree::Product_ {
                body,
                var,
                lower,
                upper,
            } => ("Product".to_string(), Some(vec![body, var, lower, upper])),
            ExprTree::EmptySet => atom("EmptySet"),
            ExprTree::UniversalSet => atom("UniversalSet"),
            ExprTree::Interval { start, end, .. } => two("Interval", start, end),
            ExprTree::FiniteSet { elements } => many("FiniteSet", elements),
            ExprTree::SetUnion { sets } => many("Union", sets),
            ExprTree::SetIntersection { sets } => many("Intersection", sets),
            ExprTree::SetComplement { set, universe } => two("Complement", set, universe),
            ExprTree::Limit { body, var, point } => {
                ("Limit".to_string(), Some(vec![body, var, point]))
            }
            ExprTree::Series {
                body,
                var,
                point,
                order,
            } => ("Series".to_string(), Some(vec![body, var, point, order])),
            ExprTree::LaplaceTransform { body, t, s } => {
                ("LaplaceTransform".to_string(), Some(vec![body, t, s]))
            }
            ExprTree::InverseLaplaceTransform { body, s, t } => (
                "InverseLaplaceTransform".to_string(),
                Some(vec![body, s, t]),
            ),
            ExprTree::Residue { body, var, point } => {
                ("Residue".to_string(), Some(vec![body, var, point]))
            }
            ExprTree::RootOf {
                poly,
                var: None,
                index,
            } => two("RootOf", poly, index),
            ExprTree::RootOf {
                poly,
                var: Some(var),
                index,
            } => ("RootOf".to_string(), Some(vec![poly, var, index])),
            ExprTree::DSolve { expr, func, var } => {
                ("DSolve".to_string(), Some(vec![expr, func, var]))
            }
            ExprTree::RootSum { poly, body, sumvar } => {
                ("RootSum".to_string(), Some(vec![poly, body, sumvar]))
            }
            ExprTree::ConditionSet { var, condition } => two("ConditionSet", var, condition),
            ExprTree::Subs { body, var, point } => {
                ("Subs".to_string(), Some(vec![body, var, point]))
            }
            // `ImageSet(Lambda(var, body), Integers)`: the rest of the head is
            // `srepr_trailing`.
            ExprTree::ImageSet { var, body } => two("ImageSet(Lambda", var, body),
        }
    }

    /// Extra literal arguments printed after the children in `to_srepr`
    /// (the open/closed flags of an `Interval`).
    fn srepr_trailing(&self) -> Option<String> {
        match self {
            ExprTree::Interval { flags, .. } => {
                let kind = IntervalKind::from_flag_bits(*flags);
                Some(format!(", {}, {}", kind.lower_open(), kind.upper_open()))
            }
            ExprTree::ImageSet { .. } => Some("), Integers".to_string()),
            _ => None,
        }
    }

    /// SymPy-`srepr`-style constructor form of this tree — unambiguous and
    /// total (every variant prints).  See [`Ex::to_srepr`](crate::api::expr::Ex::to_srepr).
    ///
    /// ```
    /// use symplex::tree::ExprTree;
    ///
    /// let t = ExprTree::Pow {
    ///     base: Box::new(ExprTree::Symbol { name: "x".into() }),
    ///     exp: Box::new(ExprTree::Num { numer: "1".into(), denom: "2".into() }),
    /// };
    /// assert_eq!(t.to_srepr(), "Pow(Symbol('x'), Rational(1, 2))");
    /// ```
    #[must_use]
    pub fn to_srepr(&self) -> String {
        enum Item<'t> {
            Text(String),
            Node(&'t ExprTree),
        }
        let mut out = String::new();
        let mut stack: Vec<Item<'_>> = vec![Item::Node(self)];
        while let Some(item) = stack.pop() {
            match item {
                Item::Text(s) => out.push_str(&s),
                Item::Node(node) => {
                    let (head, children) = node.head_and_children();
                    out.push_str(&head);
                    let Some(children) = children else { continue };
                    out.push('(');
                    // Pushed in reverse so that popping yields left-to-right.
                    let mut close = String::new();
                    if let Some(trailing) = node.srepr_trailing() {
                        close.push_str(&trailing);
                    }
                    close.push(')');
                    stack.push(Item::Text(close));
                    let pairwise = matches!(node, ExprTree::Piecewise { .. });
                    for (i, child) in children.iter().enumerate().rev() {
                        if pairwise {
                            // `Piecewise((v1, c1), (v2, c2))`
                            if i % 2 == 1 {
                                stack.push(Item::Text(")".into()));
                                stack.push(Item::Node(child));
                                stack.push(Item::Text(", ".into()));
                            } else {
                                stack.push(Item::Node(child));
                                stack.push(Item::Text(if i == 0 { "(" } else { ", (" }.into()));
                            }
                        } else {
                            stack.push(Item::Node(child));
                            if i > 0 {
                                stack.push(Item::Text(", ".into()));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Graphviz `digraph` of this tree (SymPy: `dotprint`).  See
    /// [`Ex::to_dot`](crate::api::expr::Ex::to_dot).
    ///
    /// Node ids are assigned in pre-order (`n0` is the root, children
    /// left to right), so the output is deterministic; labels are the
    /// node kind with its value for atoms (`Symbol('x')`, `Integer(2)`).
    #[must_use]
    pub fn to_dot(&self) -> String {
        let mut nodes: Vec<String> = Vec::new();
        let mut edges: Vec<String> = Vec::new();
        // (node, parent id); pre-order with children pushed in reverse.
        let mut stack: Vec<(&ExprTree, Option<usize>)> = vec![(self, None)];
        while let Some((node, parent)) = stack.pop() {
            let id = nodes.len();
            let (head, children) = node.head_and_children();
            let label = match node {
                ExprTree::Interval { flags, .. } => {
                    let kind = IntervalKind::from_flag_bits(*flags);
                    format!(
                        "Interval('{}{}')",
                        if kind.lower_open() { '(' } else { '[' },
                        if kind.upper_open() { ')' } else { ']' }
                    )
                }
                ExprTree::ImageSet { .. } => "ImageSet".to_string(),
                _ => head,
            };
            nodes.push(format!(
                "    n{id} [label=\"{}\"];",
                label.replace('\\', "\\\\").replace('"', "\\\"")
            ));
            if let Some(p) = parent {
                edges.push(format!("    n{p} -> n{id};"));
            }
            if let Some(children) = children {
                for child in children.into_iter().rev() {
                    stack.push((child, Some(id)));
                }
            }
        }
        let mut out = String::from("digraph {\n    ordering=out;\n    rankdir=TD;\n");
        for n in &nodes {
            out.push_str(n);
            out.push('\n');
        }
        for e in &edges {
            out.push_str(e);
            out.push('\n');
        }
        out.push_str("}\n");
        out
    }
}

impl<S: crate::api::expr::Sort> crate::api::expr::Expr<S> {
    /// SymPy-`srepr`-style constructor form: an unambiguous, parseable-by-eye
    /// rendering of the exact tree, derived from [`to_tree`](Self::to_tree)
    /// so it is total (SymPy: `srepr(expr)`).
    ///
    /// Atoms print as `Integer(2)`, `Rational(1, 2)`, `Symbol('x')`, `pi`,
    /// `E`, `I`, `oo`; compound nodes as `Head(child, …)` with SymPy's
    /// heads where they exist (`Add`, `Mul`, `Pow`, `sin`, `log`, `Abs`,
    /// `StrictGreaterThan`, `Interval(a, b, false, true)`, …) and symplex's
    /// otherwise (`Neg`, `DefiniteIntegral(f, x, a, b)`).  Library and
    /// user functions print as `name(args)`.  Children appear in the
    /// arena's canonical order (numbers first in a sum), not display order:
    /// this is the exact tree, as `to_tree`/`to_json` see it.
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// assert_eq!((2 * &x + 1).to_srepr(), "Add(Integer(1), Mul(Integer(2), Symbol('x')))");
    /// assert_eq!((&x / 2).to_srepr(), "Mul(Rational(1, 2), Symbol('x'))");
    /// assert_eq!(x.sin().powi(2).to_srepr(), "Pow(sin(Symbol('x')), Integer(2))");
    /// assert_eq!(x.gt(&ctx.int(0)).to_srepr(), "StrictGreaterThan(Symbol('x'), Integer(0))");
    /// ```
    #[must_use = "returns the rendered string; does not modify in place"]
    pub fn to_srepr(&self) -> String {
        match self.oversize_note() {
            Some(note) => format!("<{note}>"),
            None => self.written_out().to_srepr(),
        }
    }

    /// What stands for a formula that is too large to write out, as in its
    /// printed text.
    fn oversize_note(&self) -> Option<String> {
        use super::common::{beyond_print, oversize_note};
        let inner = self.inner.read();
        beyond_print(&inner.arena, &[self.raw_id()])
            .map(|size| oversize_note(&inner.arena, self.raw_id(), size))
    }

    /// Graphviz DOT source for the expression tree (SymPy: `dotprint`).
    ///
    /// One node per tree position (labelled with the node kind and, for
    /// atoms, the value), one edge per child, ids `n0`, `n1`, … assigned
    /// in pre-order so the output is deterministic.  Render with
    /// `dot -Tsvg`.
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// assert_eq!(
    ///     (2 * &x + 1).to_dot(),
    ///     "digraph {\n\
    ///     \x20   ordering=out;\n\
    ///     \x20   rankdir=TD;\n\
    ///     \x20   n0 [label=\"Add\"];\n\
    ///     \x20   n1 [label=\"Integer(1)\"];\n\
    ///     \x20   n2 [label=\"Mul\"];\n\
    ///     \x20   n3 [label=\"Integer(2)\"];\n\
    ///     \x20   n4 [label=\"Symbol('x')\"];\n\
    ///     \x20   n0 -> n1;\n\
    ///     \x20   n0 -> n2;\n\
    ///     \x20   n2 -> n3;\n\
    ///     \x20   n2 -> n4;\n\
    ///     }\n"
    /// );
    /// ```
    #[must_use = "returns the rendered string; does not modify in place"]
    pub fn to_dot(&self) -> String {
        match self.oversize_note() {
            Some(note) => format!("digraph {{\n    n0 [label=\"{note}\"];\n}}\n"),
            None => self.written_out().to_dot(),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::arena::Arena;

    fn display(a: &Arena, id: ExprId) -> String {
        a.display(id).to_string()
    }

    #[test]
    fn roundtrip_integer() {
        let mut a = Arena::new();
        let expr = a.int(42);
        let tree = expr_to_tree(&a, expr);
        let back = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, back), "42");
    }

    #[test]
    fn roundtrip_rational() {
        let mut a = Arena::new();
        let expr = a.rational(3, 7);
        let tree = expr_to_tree(&a, expr);
        let back = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, back), "3/7");
    }

    #[test]
    fn roundtrip_symbol() {
        let mut a = Arena::new();
        let expr = a.symbol("x");
        let tree = expr_to_tree(&a, expr);
        let back = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, back), "x");
    }

    #[test]
    fn roundtrip_polynomial() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let two_id = a.int(2);
        let two_x = a.mul(&[two_id, x]);
        let one = a.one;
        let expr = a.add(&[x2, two_x, one]);
        let tree = expr_to_tree(&a, expr);
        let back = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, expr), display(&a, back));
    }

    #[test]
    fn roundtrip_sin() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let expr = a.sin(x);
        let tree = expr_to_tree(&a, expr);
        let back = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, back), "sin(x)");
    }

    #[test]
    fn roundtrip_pi() {
        let a = Arena::new();
        let tree = expr_to_tree(&a, a.pi);
        let mut a2 = Arena::new();
        let back = tree_to_expr(&mut a2, &tree);
        assert_eq!(display(&a2, back), "pi");
    }

    #[test]
    fn json_roundtrip() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let two = a.int(2);
        let expr = a.pow(x, two);
        let tree = expr_to_tree(&a, expr);
        let json = serde_json::to_string(&tree).unwrap();
        let tree2: ExprTree = serde_json::from_str(&json).unwrap();
        assert_eq!(tree, tree2);
        let back = tree_to_expr(&mut a, &tree2);
        assert_eq!(display(&a, back), "x^2");
    }

    #[test]
    fn json_deserialize_from_scratch() {
        // Simulate receiving JSON from an external source
        let json = r#"{"type":"Add","terms":[{"type":"Num","numer":"1","denom":"1"},{"type":"Symbol","name":"x"}]}"#;
        let tree: ExprTree = serde_json::from_str(json).unwrap();
        let mut a = Arena::new();
        let expr = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, expr), "x + 1");
    }

    #[test]
    fn roundtrip_all_functions() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let funcs = [
            a.sin(x),
            a.cos(x),
            a.tan(x),
            a.exp(x),
            a.ln(x),
            a.sqrt(x),
            a.abs(x),
            a.asin(x),
            a.acos(x),
            a.atan(x),
            a.sinh(x),
            a.cosh(x),
            a.tanh(x),
        ];
        for &expr in &funcs {
            let tree = expr_to_tree(&a, expr);
            let back = tree_to_expr(&mut a, &tree);
            assert_eq!(
                display(&a, expr),
                display(&a, back),
                "roundtrip failed for {}",
                display(&a, expr)
            );
        }
    }

    #[test]
    fn roundtrip_derivative() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let body = a.sin(x);
        let expr = a.intern(ExprNode::Derivative(body, x));
        let tree = expr_to_tree(&a, expr);
        let back = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, back), "Derivative(sin(x), x)");
    }

    #[test]
    fn roundtrip_integral() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let body = a.sin(x);
        let expr = a.intern(ExprNode::Integral(body, x));
        let tree = expr_to_tree(&a, expr);
        let back = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, back), "Integral(sin(x), x)");
    }

    #[test]
    fn roundtrip_definite_integral() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let body = a.pow(x, x);
        let one = a.one;
        let expr = a.definite_integral(body, x, a.zero, one);
        let tree = expr_to_tree(&a, expr);
        let json = serde_json::to_string(&tree).unwrap();
        let tree2: ExprTree = serde_json::from_str(&json).unwrap();
        assert_eq!(tree2, tree);
        assert_eq!(tree_to_expr(&mut a, &tree2), expr);
        assert_eq!(display(&a, expr), "Integral(x^x, x, 0, 1)");
    }

    // ── 0.2 nodes ──────────────────────────────────────────────────────────

    #[test]
    fn roundtrip_named_constants() {
        let mut a = Arena::new();
        for id in [a.euler_gamma, a.catalan, a.golden_ratio] {
            let tree = expr_to_tree(&a, id);
            let json = serde_json::to_string(&tree).unwrap();
            let tree2: ExprTree = serde_json::from_str(&json).unwrap();
            assert_eq!(tree2, tree);
            assert_eq!(tree_to_expr(&mut a, &tree2), id);
        }
        assert_eq!(expr_to_tree(&a, a.euler_gamma), ExprTree::EulerGamma);
        assert_eq!(expr_to_tree(&a, a.catalan), ExprTree::Catalan);
        assert_eq!(expr_to_tree(&a, a.golden_ratio), ExprTree::GoldenRatio);
    }

    #[test]
    fn roundtrip_complex_and_special_nodes() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let n = a.symbol("n");
        let nodes = [
            a.intern(ExprNode::Re(x)),
            a.intern(ExprNode::Im(x)),
            a.intern(ExprNode::Conjugate(x)),
            a.intern(ExprNode::Arg(x)),
            a.intern(ExprNode::Si(x)),
            a.intern(ExprNode::Ci(x)),
            a.intern(ExprNode::Ei(x)),
            a.intern(ExprNode::Li(x)),
            a.intern(ExprNode::Zeta(x)),
            a.intern(ExprNode::Polygamma(n, x)),
            a.intern(ExprNode::KroneckerDelta(n, x)),
        ];
        for id in nodes {
            let tree = expr_to_tree(&a, id);
            let json = serde_json::to_string(&tree).unwrap();
            let tree2: ExprTree = serde_json::from_str(&json).unwrap();
            let back = tree_to_expr(&mut a, &tree2);
            assert_eq!(back, id, "round trip of {}", display(&a, id));
        }
    }

    #[test]
    fn tree_to_expr_uses_canonical_constructors() {
        // Deserialising `Zeta(2)` folds to π²/6, like the constructor does.
        let mut a = Arena::new();
        let two = a.int(2);
        let tree = ExprTree::Zeta {
            arg: Box::new(expr_to_tree(&a, two)),
        };
        let id = tree_to_expr(&mut a, &tree);
        assert_eq!(display(&a, id), "1/6*pi^2");
    }
}
