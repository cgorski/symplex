//! Rust source code generation from symbolic expressions.
//!
//! Converts an expression tree into a Rust function body string.
//! Uses CSE (common subexpression elimination) for efficiency.

use crate::base::arena::Arena;
use crate::base::errors::SymplexError;
use crate::base::func::{Backend, Func, Kernel};
use crate::base::node::{ExprId, ExprNode};
use rustc_hash::FxHashMap;

/// C99 code generation.
pub(crate) mod codegen_c;
/// Python (`math`), NumPy and Julia code generation (0.9.1).
pub(crate) mod codegen_py;
/// The constants of a formula in single precision.
/// The names that a language takes.
pub(crate) mod names;
/// Shared `f64` special-function runtime (also embedded into generated code).
pub(crate) mod numeric_rt;
/// Extraction of runtime sections for embedding into generated Rust code.
pub(crate) mod rt_embed;
mod single;
/// Units at the border of a generated function.
pub(crate) mod units;

pub use self::units::UnitLabel;
use self::units::{Borders, Crossing, Sides};
use crate::num::{Integer, Rational};

// ═══════════════════════════════════════════════════════════════════════════
// Constants the emitted formula cannot compute
// ═══════════════════════════════════════════════════════════════════════════

/// Folded constants are named `__cse_{FOLD_INDEX_BASE + k}`: far above any
/// CSE binding index, so the Rust emitter's lookup of CSE symbols resolved
/// to constants prints them as literals.
pub(crate) const FOLD_INDEX_BASE: usize = usize::MAX / 2;

/// An expression prepared for emission by [`fold_constants_for_emission`].
pub(crate) struct EmissionFolds {
    /// The expression, each folded constant replaced by a fresh symbol.
    pub(crate) expr: ExprId,
    /// Folded symbol → its `f64` value.
    pub(crate) values: FxHashMap<ExprId, f64>,
    /// The same values by the index `k + FOLD_INDEX_BASE` in the symbol's
    /// name (the Rust emitter's CSE-constant table).
    pub(crate) by_index: FxHashMap<usize, f64>,
}

/// Replace every symbol-free subexpression whose formula the emitted code
/// would evaluate to a non-finite value by its value from the certified
/// evaluator, as `compile()` does (`abs(atanh(9))` = 1.5747… went through
/// the complex `atanh(9)`: `math.atanh(9)` raised `ValueError` in Python,
/// C and Rust returned NaN), and refuse a constant that is not real.
///
/// A maximal symbol-free compound subexpression is lowered operation by
/// operation by the real `f64` VM ([`compile_raw`], the semantics shared by
/// the back ends); when that gives a finite value within a few ulps of the
/// certified one its formula is kept (`math.sqrt(2)`, `math.pi/2`),
/// otherwise the evaluator decides: a real value is folded to a literal
/// (also where no back end has the function: `zeta(3)`, and where the
/// formula cancels: `√(10²⁰ + 1) − 10¹⁰` is 5·10⁻¹¹, its formula gave 0),
/// a non-real one (`atanh(9)`, `asin(2)`, `ln(−1)`, the principal
/// `(−8)^(1/3)`) is an error, anything else keeps its formula and its parts
/// are examined.  Iterative (explicit stack).
///
/// For [`Precision::F32`] the constants must survive in `f32` as well, or be
/// written as one number; one that no `f32` holds is an error (`single.rs`).
///
/// The back ends follow one rule: the emitted code computes the value
/// `evalf` gives, or NaN where that value is not real — `x^(p/q)` of a
/// negative `x` is NaN for every non-integer exponent (before 0.30 an odd
/// denominator took the real root; that is `real_root`,
/// `sign(x)·|x|^(1/q)`), and `loggamma(x)` is NaN for a negative
/// non-integer `x` (`ln(abs(gamma(x)))` is the real `lgamma`).
///
/// [`compile_raw`]: crate::output::lambdify::compile_raw
pub(crate) fn fold_constants_for_emission(
    arena: &mut Arena,
    root: ExprId,
    operation: &'static str,
    precision: Precision,
) -> Result<EmissionFolds, SymplexError> {
    refuse_bound_variable_nodes(arena, root, operation)?;
    refuse_valueless_deltas(arena, root, operation)?;
    let single = precision == Precision::F32;
    let root = if single {
        single::constants_out_of_powers(arena, root)
    } else {
        root
    };
    // What each number stands for, to name it in an error.
    let mut folded: FxHashMap<ExprId, (ExprId, f64)> = FxHashMap::default();
    let mut values: FxHashMap<ExprId, f64> = FxHashMap::default();
    let mut by_index: FxHashMap<usize, f64> = FxHashMap::default();
    let mut next_k = FOLD_INDEX_BASE;
    let mut fresh = |arena: &mut Arena, group: ExprId, v: f64| {
        let sym = arena.symbol(&format!("__cse_{next_k}"));
        values.insert(sym, v);
        by_index.insert(next_k, v);
        folded.insert(sym, (group, v));
        next_k += 1;
        sym
    };
    let root = group_constant_parts(arena, root, precision, &mut fresh);
    // Symbol-freeness of every node, bottom-up (a `RootOf` of a numeric
    // polynomial is a constant: its own variable is not free).
    let has_symbol = symbol_dependence(arena, root);
    let mut replacements: Vec<(ExprId, ExprId)> = Vec::new();
    let mut stack = vec![root];
    let mut seen = rustc_hash::FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = arena.node(id).clone();
        let atom = matches!(
            node,
            ExprNode::Num(_)
                | ExprNode::Symbol(_)
                | ExprNode::Pi
                | ExprNode::E
                | ExprNode::EulerGamma
                | ExprNode::Catalan
                | ExprNode::GoldenRatio
                | ExprNode::Infinity
                | ExprNode::NegInfinity
                | ExprNode::NaN
                | ExprNode::ComplexInfinity
                | ExprNode::ImaginaryUnit
        );
        let boolean = matches!(
            node,
            ExprNode::BoolTrue
                | ExprNode::BoolFalse
                | ExprNode::Gt(_, _)
                | ExprNode::Ge(_, _)
                | ExprNode::Eq_(_, _)
                | ExprNode::Ne(_, _)
                | ExprNode::And(_)
                | ExprNode::Or(_)
                | ExprNode::Not(_)
        );
        if atom || boolean || has_symbol.get(&id).copied().unwrap_or(true) {
            node.for_each_child(|c| stack.push(c));
            continue;
        }
        let naive = crate::output::lambdify::compile_raw(arena, id, &[])
            .ok()
            .map(|f| f.call(&[]))
            .filter(|v| v.is_finite());
        let certified = crate::transforms::evalf::evalf_f64(arena, id);
        let survives = !single || single::survives(arena, id);
        if let Some(n) = naive.filter(|_| survives) {
            // The formula is kept when it evaluates to the value; one that
            // loses it to cancellation or underflow is folded below.
            match certified {
                Ok(v) if v.is_finite() && !f64_close(n, v) => {}
                _ => continue,
            }
        }
        match certified {
            Ok(v) if v.is_finite() => {
                let k = next_k;
                next_k += 1;
                let sym = arena.symbol(&format!("__cse_{k}"));
                replacements.push((id, sym));
                values.insert(sym, v);
                by_index.insert(k, v);
                folded.insert(sym, (id, v));
            }
            Ok(v) if !survives => return Err(single::does_not_fit(arena, id, v, operation)),
            Ok(_) => {}
            // Float evidence: a certified nonzero imaginary part only refuses.
            Err(_) => match crate::transforms::evalf::evalf_complex64(arena, id) {
                Ok(z) if z.im != 0.0 && z.re.is_finite() && z.im.is_finite() => {
                    return Err(SymplexError::unsupported(format!(
                        "{operation}: the constant `{}` is not real ({} {} {}i); \
                         a real-valued function cannot represent it",
                        arena.display(id),
                        z.re,
                        if z.im < 0.0 { '-' } else { '+' },
                        z.im.abs()
                    )));
                }
                _ => node.for_each_child(|c| stack.push(c)),
            },
        }
    }
    let expr = crate::transforms::subs::subs_map(arena, root, &replacements);
    if single {
        single::refuse_what_does_not_fit(arena, expr, &folded, operation)?;
    }
    Ok(EmissionFolds {
        expr,
        values,
        by_index,
    })
}

/// Refuse a `DiracDelta` of a constant without a value (`δ(0)`), or
/// without one `evalf` can certify, as `compile()` does: the Rust, C and
/// Python emitters write the `δ` of a constant as `0.0` (its value off the
/// origin, which `evalf` certifies here) and the `δ` of anything else as
/// its pointwise value at run time — 0 off the origin, NaN at it and for a
/// NaN argument ([`delta_of_constant`]).  Up to 0.49 they wrote every `δ`
/// as `0.0`: `ln(√2 + δ(0)).to_rust_fn(..)` was
/// `(0.5_f64.exp2() + 0.0_f64).ln()`.
fn refuse_valueless_deltas(
    arena: &Arena,
    root: ExprId,
    operation: &str,
) -> Result<(), SymplexError> {
    let has_symbol = symbol_dependence(arena, root);
    for id in crate::base::walk::post_order_ids(arena, root) {
        if let ExprNode::DiracDelta(x) = *arena.node(id)
            && !has_symbol.get(&x).copied().unwrap_or(true)
            && let Err(e) = crate::transforms::evalf::evalf_f64(arena, id)
        {
            return Err(SymplexError::unevaluable(format!(
                "{operation}: `{}`: {e}",
                arena.display(id)
            )));
        }
    }
    Ok(())
}

/// Is `δ(x)` the `δ` of a constant, emitted as the literal `0.0`?  Such a
/// `δ` has the value 0: [`fold_constants_for_emission`] refused it
/// otherwise ([`refuse_valueless_deltas`]).
pub(crate) fn delta_of_constant(arena: &Arena, x: ExprId) -> bool {
    crate::base::walk::free_symbols(arena, x).is_empty()
}

/// Symbol-freeness of every node of `root`.  A `RootOf` counts its free
/// symbols only (its own variable is bound): one of a numeric polynomial
/// is a constant, decided like any other (it was refused).  Other nodes
/// with a bound variable (integrals, sums, …) keep counting it, so they
/// are never folded and stay refused by the back ends.
pub(crate) fn symbol_dependence(arena: &Arena, root: ExprId) -> FxHashMap<ExprId, bool> {
    let mut has_symbol: FxHashMap<ExprId, bool> = FxHashMap::default();
    for id in crate::base::walk::post_order_ids(arena, root) {
        let node = arena.node(id);
        let any = if matches!(node, ExprNode::RootOf(..)) {
            !crate::base::walk::free_symbols(arena, id).is_empty()
        } else {
            let mut any = matches!(node, ExprNode::Symbol(_));
            node.for_each_child(|c| any |= has_symbol.get(&c).copied().unwrap_or(true));
            any
        };
        has_symbol.insert(id, any);
    }
    has_symbol
}

/// Fold the constant part of sums and products whose formula loses it.
///
/// The canonical form flattens constant factors and terms into the
/// enclosing `Mul`/`Add` (`x·2⁻²⁰⁰⁰·C(2000, 1000)`,
/// `x·e⁻⁸⁰⁰·e⁸⁰⁰`, `x + √(10²⁰ + 1) − 10¹⁰`), where no symbol-free
/// subtree holds their combined value: each part alone overflows,
/// underflows or cancels (0·∞ = NaN, `x + 0`).  When the `f64`
/// combination of the parts is not within a few ulps of the certified
/// value of their sum or product, the node is rebuilt with that value as
/// one constant, a symbol made by `fresh` from the parts and their value
/// (which records it).  A node whose constant part is right is left alone, so
/// is everything else.  For [`Precision::F32`] the parts must give it in `f32`
/// too.  Iterative (post-order).
pub(crate) fn group_constant_parts(
    arena: &mut Arena,
    root: ExprId,
    precision: Precision,
    fresh: &mut dyn FnMut(&mut Arena, ExprId, f64) -> ExprId,
) -> ExprId {
    let has_symbol = symbol_dependence(arena, root);
    let dep = |c: &ExprId| has_symbol.get(c).copied().unwrap_or(true);
    let mut map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut at_edges: FxHashMap<(ExprId, ExprId), ExprId> = FxHashMap::default();
    for id in crate::base::walk::post_order_ids(arena, root) {
        let node = arena.node(id).clone();
        // Where a function jumps or ends, a quotient that is whole must be
        // whole: `floor(x/49)` at 49 was 0 with the rounded number 1/49, and
        // `sqrt(x/49 - 1)` NaN.
        let edges: Vec<ExprId> = match &node {
            ExprNode::Floor(x)
            | ExprNode::Ceiling(x)
            | ExprNode::Sign(x)
            | ExprNode::Heaviside(x) => vec![*x],
            ExprNode::Gt(a, b) | ExprNode::Ge(a, b) | ExprNode::Eq_(a, b) | ExprNode::Ne(a, b) => {
                vec![*a, *b]
            }
            ExprNode::Pow(b, e)
                if matches!(arena.node(*b), ExprNode::Add(_))
                    && arena.as_num(*e).is_some_and(|r| !r.is_integer()) =>
            {
                vec![*b]
            }
            _ => Vec::new(),
        };
        for x in edges.into_iter().filter(dep) {
            let now = map.get(&x).copied().unwrap_or(x);
            if let Some(divided) = as_quotient(arena, now, fresh) {
                at_edges.insert((id, x), divided);
            }
        }
        let (children, is_mul) = match &node {
            ExprNode::Add(ch) => (ch, false),
            ExprNode::Mul(ch) => (ch, true),
            _ => {
                let new = crate::base::walk::rebuild_with(arena, id, &|c| {
                    let at_edge = at_edges.get(&(id, c)).copied();
                    at_edge.or_else(|| map.get(&c).copied()).unwrap_or(c)
                });
                if new != id {
                    map.insert(id, new);
                }
                continue;
            }
        };
        let consts: Vec<ExprId> = children.iter().copied().filter(|c| !dep(c)).collect();
        if dep(&id) && consts.len() >= 2 {
            let mut naive = if is_mul { 1.0 } else { 0.0 };
            let mut parts = Vec::with_capacity(consts.len());
            for &c in &consts {
                let v = crate::output::lambdify::compile_raw(arena, c, &[])
                    .map(|f| f.call(&[]))
                    .unwrap_or(f64::NAN);
                naive = if is_mul { naive * v } else { naive + v };
                parts.push(v);
            }
            let is_one = precision == Precision::F32
                && single::is_one_number(arena, &consts, &parts, is_mul);
            let group = if is_mul {
                arena.make(ExprNode::Mul(consts.iter().copied().collect()))
            } else {
                arena.make(ExprNode::Add(consts.iter().copied().collect()))
            };
            if let Ok(v) = crate::transforms::evalf::evalf_f64(arena, group)
                && v.is_finite()
                && (is_one || !(naive.is_finite() && f64_close(naive, v)))
            {
                let sym = fresh(arena, group, v);
                let mut parts = vec![sym];
                parts.extend(
                    children
                        .iter()
                        .copied()
                        .filter(dep)
                        .map(|c| map.get(&c).copied().unwrap_or(c)),
                );
                let new = if is_mul {
                    arena.mul(&parts)
                } else {
                    arena.add(&parts)
                };
                map.insert(id, new);
                continue;
            }
        }
        let new =
            crate::base::walk::rebuild_with(arena, id, &|c| map.get(&c).copied().unwrap_or(c));
        if new != id {
            map.insert(id, new);
        }
    }
    map.get(&root).copied().unwrap_or(root)
}

/// Nodes with a bound variable (`RootOf`, `RootSum`, sums, integrals, …).
pub(crate) fn binds_variable(node: &ExprNode) -> bool {
    matches!(
        node,
        ExprNode::RootOf(..)
            | ExprNode::RootSum(..)
            | ExprNode::Sum(..)
            | ExprNode::Product_(..)
            | ExprNode::Integral(..)
            | ExprNode::DefiniteIntegral(..)
            | ExprNode::Derivative(..)
            | ExprNode::Limit(..)
            | ExprNode::Series(..)
            | ExprNode::Subs(..)
            | ExprNode::ConditionSet(..)
            | ExprNode::ImageSet(..)
            | ExprNode::LaplaceTransform(..)
            | ExprNode::InverseLaplaceTransform(..)
            | ExprNode::Residue(..)
            | ExprNode::DSolve(..)
    )
}

/// No back end evaluates a node with a bound variable that depends on the
/// arguments (`RootSum(…, λ t: ln(x − t))`, `Integral(f(x, t), t)`): refuse it
/// by name.  Before, common-subexpression elimination lifted parts of its
/// body out of their scope first, and the error named the bound variable
/// ("free symbol `__rs_t`").  One without free symbols is left alone: a
/// `RootOf` of a numeric polynomial is a constant (see
/// [`symbol_dependence`]), the others are refused by the back end.
pub(crate) fn refuse_bound_variable_nodes(
    arena: &Arena,
    root: ExprId,
    operation: &str,
) -> Result<(), SymplexError> {
    let mut stack = vec![root];
    let mut seen = rustc_hash::FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = arena.node(id);
        if binds_variable(node) {
            if !crate::base::walk::free_symbols(arena, id).is_empty() {
                return Err(SymplexError::unsupported(format!(
                    "{operation}: cannot generate code for `{}` (a {} depending on the arguments)",
                    arena.display(id),
                    crate::output::common::describe(node)
                )));
            }
            continue;
        }
        node.for_each_child(|c| stack.push(c));
    }
    Ok(())
}

/// `a` is within a few ulps of the certified value `v` (both finite).
fn f64_close(a: f64, v: f64) -> bool {
    (a - v).abs() <= 4.0 * f64::EPSILON * v.abs().max(f64::MIN_POSITIVE)
}

/// The `f64` nearest an exact rational (correctly rounded, as `compile()`
/// lowers it), ±∞ beyond the range: `numer as f64 / denom as f64` was
/// ∞/∞ = NaN for 10⁴⁰⁰/(10⁴⁰⁰ + 1) and rounded twice for parts
/// beyond 2⁵³.
pub(crate) fn rational_to_f64(r: &Rational) -> f64 {
    crate::base::numeric::ratio_to_f64(r).unwrap_or(if r.is_negative() {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// CodegenOptions types
// ═══════════════════════════════════════════════════════════════════════════

/// Math function dispatch strategy for generated code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathBackend {
    /// Use `f64::sin()` method syntax. Works on std targets.
    Std,
    /// Use `libm::sin(x)` function syntax. Works on no_std with libm.
    Libm,
    /// Emit cfg-gated wrapper module. Works everywhere.
    CfgGated,
}

/// Floating-point precision for generated code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// 64-bit floating point.
    F64,
    /// 32-bit floating point.
    ///
    /// The numbers of an `f32` end at 1.2e-38 and 3.4e38, and products of
    /// constants of nature soon leave them.  The constants of a product are
    /// therefore multiplied when the code is written, in `f64`, and a constant
    /// that does not fit is an error that names it.  An intermediate result
    /// that depends on an argument is not checked: `x^8` is ∞ from `x` = 65536
    /// on.
    F32,
}

/// How generated code says the units of its arguments and of its results.
///
/// The units come from the types of the quantities (`Quantity::to_rust_fn`,
/// `QuantityFn` in `symplex::quantities`), or for a bare expression from [`CodegenOptions::param_unit`] and [`CodegenOptions::return_unit`];
/// where neither names one, the number stays a plain float.  The numbers
/// inside of a function are plain floats in every style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum UnitAnnotation {
    /// Not at all.
    None,
    /// In comments, `m: f64 /* kg */` and `double m /* kg */`: for C, and for
    /// Rust without a dependency.
    #[default]
    Comments,
    /// With the types of this crate, `m: ::symplex::quantities::Mass<f64>`:
    /// for programs that have symplex when they run.  Rust and `f64` only.
    Symplex,
    /// With the types of the crate `uom` (0.36), `m: ::uom::si::f32::Mass`:
    /// for firmware, `f32` and `f64`, `no_std`.  Rust only.  The features
    /// `si` and `f32` or `f64` of `uom` are needed; with
    /// [`CodegenOptions::embedded_f32`] or [`CodegenOptions::no_std`] the crate
    /// `libm` as well, and a feature `std` of your own crate.
    Uom,
}

/// Configuration for Rust code generation.
#[derive(Debug, Clone)]
pub struct CodegenOptions {
    /// Math function dispatch strategy.
    pub math_backend: MathBackend,
    /// Floating-point precision.
    pub precision: Precision,
    /// Add `#[inline]` annotation to generated functions.
    pub inline: bool,
    /// Add `#[must_use]` annotation.
    pub must_use: bool,
    /// Run CSE before code generation.
    pub cse: bool,
    /// How the units of arguments and results are written (default: in
    /// comments, where they are known).
    pub unit_annotation: UnitAnnotation,
    /// The units of the parameters of a bare expression or a matrix, by name;
    /// see [`param_unit`](Self::param_unit).
    pub param_units: Vec<(String, UnitLabel)>,
    /// The unit of the value of a bare expression, or of every entry of a
    /// matrix; see [`return_unit`](Self::return_unit).
    pub return_unit: Option<UnitLabel>,
    /// Fuse `a*b + c` patterns into `mul_add` / `fma` calls (default `true`).
    ///
    /// Fused multiply-add rounds once instead of twice, so results can differ
    /// from a plain `a*b + c` in the last bit; disable for bit-exact
    /// reproduction of unfused arithmetic.  A sum that subtracts one product
    /// from another (`a*d - b*c`) is never fused: equal products must leave 0.
    pub use_mul_add: bool,
    /// Emit `debug_assert!` domain checks (e.g. `ln(x)` requires `x > 0`,
    /// `sqrt(x)` requires `x >= 0`, `lambertw(x)` requires `x >= -1/e`).
    /// Default `false`.  Checks compile away in release builds.
    pub checked_domain: bool,
    /// Emit the `mod symplex_rt { … }` special-function runtime preamble when
    /// the generated function needs it (default `true`).
    ///
    /// Set to `false` when concatenating many generated functions into one
    /// file and emit the runtime once via [`CodegenOptions::runtime_module`].
    pub emit_runtime: bool,
}

impl Default for CodegenOptions {
    fn default() -> Self {
        Self {
            math_backend: MathBackend::Std,
            precision: Precision::F64,
            inline: false,
            must_use: true,
            cse: true,
            unit_annotation: UnitAnnotation::default(),
            param_units: Vec::new(),
            return_unit: None,
            use_mul_add: true,
            checked_domain: false,
            emit_runtime: true,
        }
    }
}

impl CodegenOptions {
    /// The complete special-function runtime module (`mod symplex_rt { … }`)
    /// for this configuration's math backend, containing *every* helper.
    ///
    /// Generated functions only embed the helpers they use.  When many
    /// functions are concatenated into one file, set
    /// [`emit_runtime`](Self::emit_runtime) to `false` and place the output
    /// of this method once at the top of the file instead.
    ///
    /// ```
    /// use symplex::matrix::CodegenOptions;
    ///
    /// let rt = CodegenOptions::default().runtime_module();
    /// assert!(rt.starts_with("#[allow(dead_code, clippy::all)]\nmod symplex_rt {"));
    /// assert!(rt.contains("pub fn gamma("));
    /// assert!(rt.contains("pub fn bessel_k("));
    /// ```
    #[must_use]
    pub fn runtime_module(&self) -> String {
        let all = rt_embed::all_helper_fns();
        let refs: Vec<&str> = all.iter().map(String::as_str).collect();
        rt_embed::runtime_module(self.math_backend, &refs).unwrap_or_default()
    }

    /// The `mod symplex_rt { … }` block containing exactly the helpers that
    /// `generated_code` references as `symplex_rt::name(…)` (plus their
    /// transitive dependencies), or `None` when the code uses none.
    ///
    /// This is what a single [`Ex::to_rust_fn`](crate::api::expr::Expr::to_rust_fn)
    /// embeds when [`emit_runtime`](Self::emit_runtime) is set; use it to
    /// emit one shared runtime for a file assembled from several functions
    /// generated with `emit_runtime: false`.
    ///
    /// ```
    /// use symplex::matrix::CodegenOptions;
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let opts = CodegenOptions { emit_runtime: false, ..Default::default() };
    /// let g = x.gamma().to_rust_fn_with_options("g", &["x"], &opts).unwrap();
    /// let e = x.erf().to_rust_fn_with_options("e", &["x"], &opts).unwrap();
    /// let body = format!("{g}\n{e}");
    /// let rt = opts.runtime_module_for(&body).expect("gamma/erf need the runtime");
    /// assert!(rt.contains("pub fn gamma(") && rt.contains("pub fn erf("));
    /// assert!(!rt.contains("pub fn bessel_k("));
    /// assert!(opts.runtime_module_for("fn f(x: f64) -> f64 { x }").is_none());
    /// ```
    #[must_use]
    pub fn runtime_module_for(&self, generated_code: &str) -> Option<String> {
        let used = rt_embed::used_helpers(generated_code);
        if used.is_empty() {
            return None;
        }
        let refs: Vec<&str> = used.iter().map(String::as_str).collect();
        rt_embed::runtime_module(self.math_backend, &refs)
    }

    /// The complete C99 helper library (`static inline symplex_*` functions)
    /// used by [`Ex::to_c_fn`](crate::api::expr::Expr::to_c_fn), with its
    /// `#include <math.h>`.
    ///
    /// Generated C functions only embed the helpers they use; when several
    /// functions share one translation unit, set
    /// [`emit_runtime`](Self::emit_runtime) to `false` and paste this once.
    ///
    /// ```
    /// use symplex::matrix::CodegenOptions;
    ///
    /// let rt = CodegenOptions::default().c_runtime();
    /// assert!(rt.contains("#include <math.h>"));
    /// assert!(rt.contains("static inline double symplex_lambert_w0(double x)"));
    /// ```
    #[must_use]
    pub fn c_runtime(&self) -> String {
        codegen_c::c_runtime_source()
    }

    /// The cfg-gated `mod math { … }` wrapper that code generated with
    /// [`MathBackend::CfgGated`] calls (`math::sin`, `math::min`, …): a
    /// `std` variant over the inherent float methods and a `no_std` one
    /// over the `libm` crate, for this configuration's precision.
    ///
    /// Each generated function embeds it; a file assembled from several
    /// functions (as `symplex-build` does) keeps one copy.  `min`/`max`
    /// propagate NaN like `compile()`.
    ///
    /// ```
    /// use symplex::matrix::{CodegenOptions, MathBackend};
    ///
    /// let m = CodegenOptions::no_std().cfg_gated_math_module();
    /// assert!(m.starts_with("#[cfg(feature = \"std\")]\nmod math {"));
    /// assert!(m.contains("pub fn min(a: f64, b: f64) -> f64 { if a <= b || a.is_nan() { a } else { b } }"));
    /// assert!(m.contains("#[cfg(not(feature = \"std\"))]\nmod math {"));
    /// ```
    #[must_use]
    pub fn cfg_gated_math_module(&self) -> String {
        let mut lines = Vec::new();
        append_cfg_gated_module(&mut lines, self.precision);
        lines.join("\n")
    }
    /// Configuration for no_std embedded targets.
    /// Uses cfg-gated math backend and adds `#[inline]`.
    pub fn no_std() -> Self {
        Self {
            math_backend: MathBackend::CfgGated,
            inline: true,
            ..Default::default()
        }
    }

    /// Configuration for embedded f32 targets (e.g., Cortex-M4F).
    /// Uses cfg-gated math backend, f32 precision, and `#[inline]`.
    pub fn embedded_f32() -> Self {
        Self {
            math_backend: MathBackend::CfgGated,
            precision: Precision::F32,
            inline: true,
            ..Default::default()
        }
    }

    /// Writes the units in this style.
    ///
    /// ```
    /// use symplex::codegen::{CodegenOptions, UnitAnnotation};
    ///
    /// let chip = CodegenOptions::embedded_f32().with_units(UnitAnnotation::Uom);
    /// assert_eq!(chip.unit_annotation, UnitAnnotation::Uom);
    /// ```
    #[must_use]
    pub fn with_units(mut self, style: UnitAnnotation) -> Self {
        self.unit_annotation = style;
        self
    }

    /// The unit of a parameter of a bare expression or a matrix.  Quantities
    /// know theirs: `Quantity::to_rust_fn`.
    ///
    /// ```
    /// use symplex::codegen::CodegenOptions;
    /// use symplex::prelude::*;
    /// use symplex::quantities::unit::*;
    ///
    /// let ctx = Context::new();
    /// let (l, theta) = (ctx.symbol("l"), ctx.symbol("theta"));
    /// let units = CodegenOptions::default()
    ///     .param_unit("l", METER)
    ///     .param_unit("theta", RADIAN)
    ///     .return_unit(METER);
    /// let code = (&l * theta.cos()).to_rust_fn_with_options("reach", &["l", "theta"], &units)?;
    /// assert!(code.contains("pub fn reach(l: f64 /* m */, theta: f64 /* rad */) -> f64 /* m */ {"));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// The number is taken as it comes: a comment may say any unit, a type of
    /// [`Symplex`](UnitAnnotation::Symplex) or
    /// [`Uom`](UnitAnnotation::Uom) only the coherent SI unit.  A name that
    /// the function does not have is skipped, so that one set of options
    /// serves several functions.
    #[must_use]
    pub fn param_unit(mut self, name: &str, unit: impl Into<UnitLabel>) -> Self {
        self.param_units.push((name.to_string(), unit.into()));
        self
    }

    /// The unit of the value of a bare expression, or of every entry of a
    /// matrix; as [`param_unit`](Self::param_unit).
    #[must_use]
    pub fn return_unit(mut self, unit: impl Into<UnitLabel>) -> Self {
        self.return_unit = Some(unit.into());
        self
    }
}

impl Precision {
    /// The float type name, e.g. `"f64"` or `"f32"`.
    pub(crate) fn type_name(self) -> &'static str {
        match self {
            Precision::F64 => "f64",
            Precision::F32 => "f32",
        }
    }

    /// The suffix for float literals, e.g. `"_f64"` or `"_f32"`.
    fn suffix(self) -> &'static str {
        match self {
            Precision::F64 => "_f64",
            Precision::F32 => "_f32",
        }
    }

    /// The consts module path, e.g. `"std::f64::consts"` or `"std::f32::consts"`.
    fn consts_mod(self) -> &'static str {
        match self {
            Precision::F64 => "std::f64::consts",
            Precision::F32 => "std::f32::consts",
        }
    }

    /// The infinity constant, e.g. `"f64::INFINITY"`.
    fn infinity(self) -> &'static str {
        match self {
            Precision::F64 => "f64::INFINITY",
            Precision::F32 => "f32::INFINITY",
        }
    }

    /// The negative infinity constant.
    fn neg_infinity(self) -> &'static str {
        match self {
            Precision::F64 => "f64::NEG_INFINITY",
            Precision::F32 => "f32::NEG_INFINITY",
        }
    }

    /// The NaN constant.
    fn nan(self) -> &'static str {
        match self {
            Precision::F64 => "f64::NAN",
            Precision::F32 => "f32::NAN",
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Public API
// ═══════════════════════════════════════════════════════════════════════════

/// Generate a Rust function as a string from an expression.
///
/// The generated function takes `f64` arguments and returns `f64`.
///
/// # Example output
/// ```text
/// pub fn my_func(x: f64, y: f64) -> f64 {
///     let t0 = x * x;
///     t0 * y.sin() + x.cos()
/// }
/// ```
pub(crate) fn to_rust_fn(
    arena: &mut Arena,
    expr: ExprId,
    name: &str,
    args: &[&str],
) -> Result<String, SymplexError> {
    to_rust_fn_with_options(arena, expr, name, args, &CodegenOptions::default())
}

/// Generate a Rust function as a string from an expression, with custom options.
pub(crate) fn to_rust_fn_with_options(
    arena: &mut Arena,
    expr: ExprId,
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    let borders = Borders::of_options(args, 1, options);
    scalar_to_rust_fn(arena, expr, name, args, options, &borders)
}

/// [`to_rust_fn_with_options`] with the units of the arguments and the value.
pub(crate) fn scalar_to_rust_fn(
    arena: &mut Arena,
    expr: ExprId,
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
    borders: &Borders,
) -> Result<String, SymplexError> {
    names::check_rust("to_rust_fn", name, args)?;
    let (signature, value) = signature(name, args, options, borders, Shape::Tuple)?;
    let folds = fold_constants_for_emission(arena, expr, "to_rust_fn", options.precision)?;
    let expr = folds.expr;

    // Run CSE if requested
    let (bindings_list, final_expr) = if options.cse {
        // A checked part is not computed before the condition that guards it.
        let cse_result = if options.checked_domain {
            crate::output::cse::cse_unconditional(arena, expr, args)
        } else {
            crate::output::cse::cse_for_args(arena, expr, args)
        };
        (cse_result.bindings, cse_result.expr)
    } else {
        (Vec::new(), expr)
    };

    check_body(arena, &bindings_list, &[final_expr], "to_rust_fn")?;
    let parts = crate::output::cse::CseMultiResult {
        bindings: bindings_list,
        exprs: vec![final_expr],
    };
    let cut = crate::output::cse::cut_deep(arena, parts, args, options.checked_domain);
    let bindings_list = cut.bindings;
    let final_expr = cut.exprs.first().copied().unwrap_or(expr);

    // Post-CSE constant propagation: evaluate pure-constant bindings
    let mut cse_constants = Temporaries::of(arena, &bindings_list, folds.by_index);
    let mut kept_bindings: Vec<(usize, ExprId)> = Vec::new();
    for (position, (name, binding_expr)) in bindings_list.iter().enumerate() {
        let i = temporary_of(arena, *name).unwrap_or(position);
        if is_pure_constant(arena, *binding_expr, &cse_constants)
            && let Some(val) = constant_binding_value(arena, *binding_expr, &cse_constants)
        {
            cse_constants.constants.insert(i, val);
            continue;
        }
        kept_bindings.push((i, *binding_expr));
    }

    let mut lines = Vec::new();

    // Annotations
    if options.inline {
        lines.push("#[inline]".to_string());
    }
    if options.must_use {
        lines.push("#[must_use]".to_string());
    }

    // Function signature, and the numbers out of typed arguments
    lines.extend(signature);
    let temp = temporaries(args);

    // Detect sin/cos pairs for combined emission (not for Libm — no sincos intrinsic)
    let (sin_cos_emit, sin_cos_skip) = if options.math_backend != MathBackend::Libm {
        detect_sin_cos_pairs(arena, &kept_bindings)
    } else {
        (FxHashMap::default(), vec![false; kept_bindings.len()])
    };

    // CSE bindings (skip pure-constant ones, with sin_cos pairing)
    for (pos, &(i, binding_expr)) in kept_bindings.iter().enumerate() {
        if sin_cos_skip.get(pos).copied().unwrap_or(false) {
            continue;
        }
        if let Some(&(sin_idx, cos_idx, arg)) = sin_cos_emit.get(&pos) {
            let line =
                emit_sin_cos_binding(arena, sin_idx, cos_idx, arg, args, options, &cse_constants)?;
            lines.push(line);
            continue;
        }
        let code = expr_to_rust_cse(arena, binding_expr, args, options, &cse_constants)?;
        lines.push(format!("    let {temp}{i} = {code};"));
    }

    // Final expression (strip unnecessary outer parens)
    let result_code = expr_to_rust_cse(arena, final_expr, args, options, &cse_constants)?;
    // A tail expression starting with a block that does not span it parses
    // as a statement (`{ let _p2 = x * x; _p2 * _p2 * x } * y.powi(-5)` did
    // not compile): it keeps its parentheses.
    let stripped = strip_outer_parens(&result_code);
    let result_code = if starts_with_partial_block(stripped) {
        result_code.as_str()
    } else {
        stripped
    };
    match value.first() {
        Some(value) => lines.push(format!("    {}", value.given(result_code))),
        None => lines.push(format!("    {result_code}")),
    }
    lines.push("}".to_string());
    if borders.are_known() {
        allow_parentheses(&mut lines);
    }

    Ok(assemble_with_preambles(lines, options))
}

/// The size error for a function body whose bindings and result are beyond
/// what is printed: with common parts in bindings of their own only a
/// formula that is large in memory is, without them (`cse: false`) also a
/// small one whose parts are shared.
fn check_body(
    arena: &Arena,
    bindings: &[(ExprId, ExprId)],
    results: &[ExprId],
    operation: &'static str,
) -> Result<(), SymplexError> {
    let mut written: Vec<ExprId> = bindings.iter().map(|&(_, value)| value).collect();
    written.extend_from_slice(results);
    super::common::check_printable(arena, &written, operation)
}

/// Prepend the cfg-gated `mod math` block (for [`MathBackend::CfgGated`]) and
/// the `mod symplex_rt` special-function runtime (when the body uses it and
/// [`CodegenOptions::emit_runtime`] is set) to an emitted function.
///
/// The order is always `mod math`, then `mod symplex_rt`, then the function,
/// so tooling that strips the cfg-gated block keeps working.
fn assemble_with_preambles(body: Vec<String>, options: &CodegenOptions) -> String {
    let body_text = body.join("\n");
    let mut out = String::new();
    if options.math_backend == MathBackend::CfgGated {
        let mut lines = Vec::new();
        append_cfg_gated_module(&mut lines, options.precision);
        out.push_str(&lines.join("\n"));
        out.push_str("\n\n");
    }
    if options.emit_runtime {
        let used = rt_embed::used_helpers(&body_text);
        if !used.is_empty() {
            let refs: Vec<&str> = used.iter().map(String::as_str).collect();
            if let Some(module) = rt_embed::runtime_module(options.math_backend, &refs) {
                out.push_str(&module);
                out.push_str("\n\n");
            }
        }
    }
    out.push_str(&body_text);
    out
}

/// Generate a Rust function that computes a matrix and returns a flat array.
///
/// Uses `cse_multi` across all matrix entries for cross-entry CSE.
pub(crate) fn matrix_to_rust_fn(
    arena: &mut Arena,
    entries: &[ExprId],
    nrows: usize,
    ncols: usize,
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    let borders = Borders::of_options(args, nrows * ncols, options);
    several_to_rust_fn(arena, entries, name, args, options, &borders, Shape::Array)
}

/// What a function with several values returns.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// `[f64; 4]`, all of one type.
    Array,
    /// `(f64, f64)`, each with its own; one value stands alone.
    Tuple,
}

/// The first line of a generated function and those that take the numbers out
/// of its arguments; and how its values are given back.
fn signature(
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
    borders: &Borders,
    shape: Shape,
) -> Result<(Vec<String>, Vec<Crossing>), SymplexError> {
    let Sides {
        params,
        results: values,
    } = borders.in_rust(args, options)?;
    let given: Vec<String> = args
        .iter()
        .zip(&params)
        .map(|(arg, param)| format!("{arg}: {}", param.ty))
        .collect();
    let types: Vec<&str> = values.iter().map(|value| value.ty.as_str()).collect();
    let returned = match (shape, &types[..]) {
        (Shape::Tuple, [one]) => (*one).to_string(),
        (Shape::Tuple, all) => format!("({})", all.join(", ")),
        // An empty matrix has no entry to ask.
        (Shape::Array, all) => format!(
            "[{}; {}]",
            all.first().unwrap_or(&options.precision.type_name()),
            all.len()
        ),
    };
    let mut lines = Vec::new();
    // `V` and `R` are the names of physics.
    if borders.are_known() && args.iter().any(|arg| arg.chars().any(char::is_uppercase)) {
        lines.push("#[allow(non_snake_case)]".to_string());
    }
    let line = format!("pub fn {name}({}) -> {returned} {{", given.join(", "));
    if borders.are_known() && line.len() > 100 && !given.is_empty() {
        // An argument a line, as rustfmt breaks it.
        lines.push(format!("pub fn {name}("));
        lines.extend(given.iter().map(|one| format!("    {one},")));
        lines.push(format!(") -> {returned} {{"));
    } else {
        lines.push(line);
    }
    let numbers = args.iter().zip(&params);
    lines.extend(numbers.filter_map(|(arg, param)| param.taken(arg)));
    Ok((lines, values))
}

/// Generated expressions stand in more parentheses than they need, and rustc
/// warns of some: say that it is meant, where it may be.  (For a function
/// with units; the text of a bare formula is as it was.)
fn allow_parentheses(lines: &mut Vec<String>) {
    let may_warn = |line: &String| {
        let bound = line
            .trim_start()
            .strip_prefix("let ")
            .and_then(|rest| rest.split_once(" = "))
            .is_some_and(|(_, value)| value.starts_with('('));
        bound || ["if (", "((", ", ("].iter().any(|open| line.contains(open))
    };
    let body = lines.iter().skip_while(|line| !line.ends_with('{')).skip(1);
    if body.into_iter().any(may_warn) {
        lines.insert(0, "#[allow(unused_parens)]".to_string());
    }
}

/// What the emitter knows of the temporaries, by the numbers in their names:
/// the values of those that are constants, and which hold a product.
#[derive(Default)]
struct Temporaries {
    constants: FxHashMap<usize, f64>,
    products: rustc_hash::FxHashSet<usize>,
}

impl Temporaries {
    fn of(arena: &Arena, bindings: &[(ExprId, ExprId)], constants: FxHashMap<usize, f64>) -> Self {
        let is_product = |&(name, value): &(ExprId, ExprId)| {
            temporary_of(arena, name).filter(|_| is_rounded_product(arena, value))
        };
        Temporaries {
            constants,
            products: bindings.iter().filter_map(is_product).collect(),
        }
    }
}

impl std::ops::Deref for Temporaries {
    type Target = FxHashMap<usize, f64>;
    fn deref(&self) -> &Self::Target {
        &self.constants
    }
}

/// Is `id` a product of at least two factors besides a number, or a whole power
/// from the square up?
pub(crate) fn is_rounded_product(arena: &Arena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Neg(x) => is_rounded_product(arena, *x),
        ExprNode::Mul(factors) => {
            let numbers = factors.iter().filter(|&&f| arena.as_num(f).is_some());
            factors.len() > numbers.count() + 1
                || factors.iter().any(|&f| is_rounded_product(arena, f))
        }
        ExprNode::Pow(_, e) => arena.as_num(*e).is_some_and(|r| r.is_integer() && *r > 1),
        _ => false,
    }
}

/// The factors of a product above and below the line: `(b, n)` for `b^(-n)`,
/// n from 1 to 10.
pub(crate) fn quotient(arena: &Arena, factors: &[ExprId]) -> (Vec<ExprId>, Vec<(ExprId, i32)>) {
    let mut above = Vec::with_capacity(factors.len());
    let mut below = Vec::new();
    for &f in factors {
        let power = match arena.node(f) {
            ExprNode::Pow(b, e) => arena
                .as_num(*e)
                .filter(|r| r.is_integer())
                .and_then(|r| r.numer().to_i32())
                .filter(|n| (-10..0).contains(n))
                .map(|n| (*b, -n)),
            _ => None,
        };
        match power {
            Some(one) => below.push(one),
            None => above.push(f),
        }
    }
    (above, below)
}

/// Is `id` a product with something below the line and something above it?
pub(crate) fn is_quotient(arena: &Arena, id: ExprId) -> bool {
    let ExprNode::Mul(factors) = arena.node(id) else {
        return false;
    };
    let (above, below) = quotient(arena, factors);
    !above.is_empty() && !below.is_empty()
}

/// A sum or product with factors `p/q` that no float holds, as a quotient of
/// whole numbers: `x/49 + 1/49` is `(x + 1)/49`.  A number that stands alone and
/// has another denominator stays: `2/3 - d` is 0 where `d` is the float 2/3.
/// `None`: nothing to divide by.
fn as_quotient(
    arena: &mut Arena,
    id: ExprId,
    fresh: &mut dyn FnMut(&mut Arena, ExprId, f64) -> ExprId,
) -> Option<ExprId> {
    let one = || Rational::from(1);
    let terms: Vec<ExprId> = match arena.node(id) {
        ExprNode::Add(terms) => terms.to_vec(),
        ExprNode::Mul(_) => vec![id],
        _ => return None,
    };
    let mut parts: Vec<(ExprId, Rational, Vec<ExprId>)> = Vec::with_capacity(terms.len());
    for &term in &terms {
        let (number, rest) = match arena.node(term) {
            ExprNode::Num(_) => (arena.as_num(term)?.clone(), Vec::new()),
            ExprNode::Mul(factors) => match factors.first().and_then(|&f| arena.as_num(f)) {
                Some(r) => (r.clone(), factors[1..].to_vec()),
                None => (one(), vec![term]),
            },
            _ => (one(), vec![term]),
        };
        parts.push((term, number, rest));
    }
    let common = |parts: &[(ExprId, Rational, Vec<ExprId>)]| {
        let factors = parts.iter().filter(|(_, _, rest)| !rest.is_empty());
        factors.fold(Integer::from(1), |l, (_, number, _)| l.lcm(number.denom()))
    };
    // Below 2²⁴ an `f32` holds every whole number; a power of two divides
    // without a rounding.
    let small = |n: &Integer| n.magnitude().bits() <= 24;
    let mut divide = |arena: &mut Arena, parts: &[(ExprId, Rational, Vec<ExprId>)]| {
        let below = common(parts);
        if below.magnitude().count_ones() == 1 || !small(&below) {
            return None;
        }
        let mut above = Vec::with_capacity(parts.len());
        for (_, number, rest) in parts {
            let whole = number * &below;
            if !whole.is_integer() || !small(whole.numer()) {
                return None;
            }
            let nid = arena.intern_num(whole);
            let mut factors = vec![arena.intern(ExprNode::Num(nid))];
            factors.extend(rest);
            above.push(arena.mul(&factors));
        }
        let above = match above.as_slice() {
            [one] => *one,
            all => arena.add(all),
        };
        let nid = arena.intern_num(Rational::from(below.clone()));
        let number = arena.intern(ExprNode::Num(nid));
        let below = fresh(arena, number, below.to_f64());
        let minus_one = arena.int(-1);
        let inverse = arena.pow(below, minus_one);
        Some(arena.mul(&[above, inverse]))
    };
    if let Some(all) = divide(arena, &parts) {
        return Some(all);
    }
    let mut changed = false;
    let mut sum = Vec::with_capacity(parts.len());
    for part in parts {
        let quotient = divide(arena, std::slice::from_ref(&part));
        changed |= quotient.is_some();
        sum.push(quotient.unwrap_or(part.0));
    }
    changed.then(|| arena.add(&sum))
}

/// Does the sum subtract one rounded product from another (`a*b - c*d`,
/// `b^2 - 3*a*c`)?  Then nothing in it is fused: `a.mul_add(b, -(c*d))`
/// rounds `c*d` and not `a*b`, so equal products leave the rounding error of
/// one, 1e-17, where the difference is 0: `sqrt(a*b - c*d)` at `a = c`,
/// `b = d` was NaN or 5e-9, the determinant of a singular matrix was not 0.
/// Two products rounded alike cancel exactly.  `is_product` says it of a
/// temporary.
pub(crate) fn subtracts_products(
    arena: &Arena,
    terms: &[ExprId],
    is_product: &dyn Fn(ExprId) -> bool,
) -> bool {
    let (mut plus, mut minus) = (false, false);
    for &term in terms {
        let (negative, product) = match arena.node(term) {
            ExprNode::Neg(x) => (true, is_rounded_product(arena, *x) || is_product(*x)),
            ExprNode::Mul(factors) => {
                let coefficient = factors.first().and_then(|&f| arena.as_num(f));
                (
                    coefficient.is_some_and(Rational::is_negative),
                    is_rounded_product(arena, term) || factors.iter().any(|&f| is_product(f)),
                )
            }
            _ => (false, is_rounded_product(arena, term) || is_product(term)),
        };
        if product && negative {
            minus = true;
        } else if product {
            plus = true;
        }
    }
    plus && minus
}

/// Can the code for `y` in `atan2(y, x)` make a `-0.0` out of ordinary
/// arguments?  `x*z` does at x = 0, z < 0, and `atan2(-0.0, -3)` is -π where
/// the formula says π: 0 is added to it, which makes it `+0.0`.  A number and an
/// argument are taken as they come.
pub(crate) fn may_be_negative_zero(arena: &Arena, y: ExprId) -> bool {
    match arena.node(y) {
        ExprNode::Symbol(_) => temporary_of(arena, y).is_some_and(|i| i < FOLD_INDEX_BASE),
        node => !node.is_atom(),
    }
}

/// The number of the temporary that the symbol `id` stands for.
fn temporary_of(arena: &Arena, id: ExprId) -> Option<usize> {
    match arena.node(id) {
        ExprNode::Symbol(sid) => crate::output::cse::temporary_index(arena.symbol_name(*sid)),
        _ => None,
    }
}

/// The word before the number of a temporary: `t`, for `t0`, `t1`, …; `t_` if
/// an argument has such a name.  `let t0 = t0 * x;` made every later `t0` of
/// the formula the temporary: `3*t0 + sin(t0*x) + …` was computed with
/// `t0*x` for `t0`.
pub(crate) fn temporaries(args: &[&str]) -> String {
    let mut word = String::from("t");
    let is_numbered = |arg: &&str, word: &str| {
        arg.strip_prefix(word)
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
    };
    while args.iter().any(|arg| is_numbered(arg, &word)) {
        word.push('_');
    }
    word
}

/// [`fold_constants_for_emission`] for the formulas of one function: the
/// formulas, and the constants by the number in their names.
pub(crate) fn fold_each(
    arena: &mut Arena,
    entries: &[ExprId],
    operation: &'static str,
    precision: Precision,
) -> Result<(Vec<ExprId>, FxHashMap<usize, f64>), SymplexError> {
    let mut folded_entries: Vec<ExprId> = Vec::with_capacity(entries.len());
    let mut folded_values: FxHashMap<usize, f64> = FxHashMap::default();
    for &e in entries {
        let folds = fold_constants_for_emission(arena, e, operation, precision)?;
        // Renumber so the symbols of different entries stay distinct.
        let mut renames: Vec<(ExprId, ExprId)> = Vec::new();
        for (&sym, &v) in &folds.values {
            let k = FOLD_INDEX_BASE + folded_values.len();
            let fresh = arena.symbol(&format!("__cse_{k}"));
            renames.push((sym, fresh));
            folded_values.insert(k, v);
        }
        folded_entries.push(crate::transforms::subs::subs_map(
            arena, folds.expr, &renames,
        ));
    }
    Ok((folded_entries, folded_values))
}

/// Several formulas in one function, with the units of the arguments and of
/// each value.  Common subexpressions are shared among all.
pub(crate) fn several_to_rust_fn(
    arena: &mut Arena,
    entries: &[ExprId],
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
    borders: &Borders,
    shape: Shape,
) -> Result<String, SymplexError> {
    names::check_rust("to_rust_fn", name, args)?;
    let (signature, values) = signature(name, args, options, borders, shape)?;
    let total = entries.len();
    let operation = match shape {
        Shape::Array => "matrix_to_rust_fn",
        Shape::Tuple => "to_rust_fn",
    };
    let (folded_entries, folded_values) = fold_each(arena, entries, operation, options.precision)?;
    let entries = &folded_entries[..];

    // Run multi-expression CSE if requested
    let (bindings_list, final_entries) = if options.cse {
        let cse_result =
            crate::output::cse::cse_multi_for_args(arena, entries, args, options.checked_domain);
        (cse_result.bindings, cse_result.exprs)
    } else {
        (Vec::new(), entries.to_vec())
    };
    check_body(arena, &bindings_list, &final_entries, "to_rust_fn")?;
    let parts = crate::output::cse::CseMultiResult {
        bindings: bindings_list,
        exprs: final_entries,
    };
    let cut = crate::output::cse::cut_deep(arena, parts, args, options.checked_domain);
    let (bindings_list, final_entries) = (cut.bindings, cut.exprs);

    // Post-CSE constant propagation: evaluate pure-constant bindings
    let mut cse_constants = Temporaries::of(arena, &bindings_list, folded_values);
    let mut kept_bindings: Vec<(usize, ExprId)> = Vec::new();
    for (position, (name, binding_expr)) in bindings_list.iter().enumerate() {
        let i = temporary_of(arena, *name).unwrap_or(position);
        if is_pure_constant(arena, *binding_expr, &cse_constants)
            && let Some(val) = constant_binding_value(arena, *binding_expr, &cse_constants)
        {
            cse_constants.constants.insert(i, val);
            continue;
        }
        kept_bindings.push((i, *binding_expr));
    }

    let mut lines = Vec::new();

    // Annotations
    if options.inline {
        lines.push("#[inline]".to_string());
    }
    if options.must_use {
        lines.push("#[must_use]".to_string());
    }

    // Function signature: returns a flat array, or a tuple
    lines.extend(signature);
    let temp = temporaries(args);

    // Detect sin/cos pairs for combined emission (not for Libm)
    let (sin_cos_emit, sin_cos_skip) = if options.math_backend != MathBackend::Libm {
        detect_sin_cos_pairs(arena, &kept_bindings)
    } else {
        (FxHashMap::default(), vec![false; kept_bindings.len()])
    };

    // CSE bindings (skip pure-constant ones, with sin_cos pairing)
    for (pos, &(i, binding_expr)) in kept_bindings.iter().enumerate() {
        if sin_cos_skip.get(pos).copied().unwrap_or(false) {
            continue;
        }
        if let Some(&(sin_idx, cos_idx, arg)) = sin_cos_emit.get(&pos) {
            let line =
                emit_sin_cos_binding(arena, sin_idx, cos_idx, arg, args, options, &cse_constants)?;
            lines.push(line);
            continue;
        }
        let code = expr_to_rust_cse(arena, binding_expr, args, options, &cse_constants)?;
        lines.push(format!("    let {temp}{i} = {code};"));
    }

    // Matrix entries
    let (open, close) = match shape {
        Shape::Array => ('[', ']'),
        Shape::Tuple => ('(', ')'),
    };
    for (i, (&entry_id, value)) in final_entries.iter().zip(&values).enumerate() {
        let code = value.given(&expr_to_rust_cse(
            arena,
            entry_id,
            args,
            options,
            &cse_constants,
        )?);
        if total == 1 {
            lines.push(format!("    {open}{code}{close}"));
        } else if i == 0 {
            lines.push(format!("    {open}{code},"));
        } else if i + 1 == total {
            lines.push(format!("     {code}{close}"));
        } else {
            lines.push(format!("     {code},"));
        }
    }

    lines.push("}".to_string());
    if borders.are_known() {
        allow_parentheses(&mut lines);
    }

    Ok(assemble_with_preambles(lines, options))
}

// ═══════════════════════════════════════════════════════════════════════════
// Cfg-gated math module
// ═══════════════════════════════════════════════════════════════════════════

fn append_cfg_gated_module(lines: &mut Vec<String>, precision: Precision) {
    let ft = precision.type_name();
    lines.push("#[cfg(feature = \"std\")]".to_string());
    lines.push("mod math {".to_string());
    for func in &[
        "sin", "cos", "tan", "exp", "ln", "abs", "sqrt", "cbrt", "asin", "acos", "atan", "sinh",
        "cosh", "tanh", "asinh", "acosh", "atanh", "floor", "ceil", "signum",
    ] {
        let method = *func;
        // Odd by hand: see the arm of `ExprNode::Atanh`.
        let call = match method {
            "atanh" => "abs().atanh().copysign(x)",
            _ => &format!("{method}()"),
        };
        lines.push(format!(
            "    #[inline] pub fn {method}(x: {ft}) -> {ft} {{ x.{call} }}"
        ));
    }
    lines.push(format!(
        "    #[inline] pub fn atan2(y: {ft}, x: {ft}) -> {ft} {{ y.atan2(x) }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn powf(base: {ft}, exp: {ft}) -> {ft} {{ base.powf(exp) }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn powi(base: {ft}, exp: i32) -> {ft} {{ base.powi(exp) }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn min(a: {ft}, b: {ft}) -> {ft} {{ if a <= b || a.is_nan() {{ a }} else {{ b }} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn max(a: {ft}, b: {ft}) -> {ft} {{ if a >= b || a.is_nan() {{ a }} else {{ b }} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn expm1(x: {ft}) -> {ft} {{ x.exp_m1() }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn log1p(x: {ft}) -> {ft} {{ x.ln_1p() }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn log2(x: {ft}) -> {ft} {{ x.log2() }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn exp2(x: {ft}) -> {ft} {{ x.exp2() }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn fma(a: {ft}, b: {ft}, c: {ft}) -> {ft} {{ a.mul_add(b, c) }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn sin_cos(x: {ft}) -> ({ft}, {ft}) {{ x.sin_cos() }}"
    ));
    lines.push("}".to_string());
    lines.push(String::new());
    lines.push("#[cfg(not(feature = \"std\"))]".to_string());
    lines.push("mod math {".to_string());
    // Same names as the std module; `libm` spells a few differently
    // (`ln` → `log`, `abs` → `fabs`), which `libm_function_name` resolves.
    for func in &[
        "sin", "cos", "tan", "exp", "ln", "abs", "sqrt", "cbrt", "asin", "acos", "atan", "sinh",
        "cosh", "tanh", "asinh", "acosh", "atanh", "floor", "ceil",
    ] {
        let method = *func;
        let libm_fn = libm_function_name(method);
        lines.push(format!(
            "    #[inline] pub fn {method}(x: {ft}) -> {ft} {{ libm::{libm_fn}(x as f64) as {ft} }}"
        ));
    }
    lines.push(format!(
        "    #[inline] pub fn signum(x: {ft}) -> {ft} {{ if x > 0.0 {{ 1.0 }} else if x < 0.0 {{ -1.0 }} else if x == 0.0 {{ 0.0 }} else {{ x }} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn atan2(y: {ft}, x: {ft}) -> {ft} {{ libm::atan2(y as f64, x as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn powf(base: {ft}, exp: {ft}) -> {ft} {{ libm::pow(base as f64, exp as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn powi(base: {ft}, exp: i32) -> {ft} {{ libm::pow(base as f64, exp as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn min(a: {ft}, b: {ft}) -> {ft} {{ if a <= b || a.is_nan() {{ a }} else {{ b }} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn max(a: {ft}, b: {ft}) -> {ft} {{ if a >= b || a.is_nan() {{ a }} else {{ b }} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn expm1(x: {ft}) -> {ft} {{ libm::expm1(x as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn log1p(x: {ft}) -> {ft} {{ libm::log1p(x as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn log2(x: {ft}) -> {ft} {{ libm::log2(x as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn exp2(x: {ft}) -> {ft} {{ libm::exp2(x as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn fma(a: {ft}, b: {ft}, c: {ft}) -> {ft} {{ libm::fma(a as f64, b as f64, c as f64) as {ft} }}"
    ));
    lines.push(format!(
        "    #[inline] pub fn sin_cos(x: {ft}) -> ({ft}, {ft}) {{ (libm::sin(x as f64) as {ft}, libm::cos(x as f64) as {ft}) }}"
    ));
    lines.push("}".to_string());
}

// ═══════════════════════════════════════════════════════════════════════════
// Expression-to-Rust code generator
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
fn expr_to_rust(
    arena: &Arena,
    id: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    expr_to_rust_cse(arena, id, var_names, options, &Temporaries::default())
}

fn expr_to_rust_cse(
    arena: &Arena,
    id: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    let prec = options.precision;
    let suffix = prec.suffix();

    // Check for numerical optimization patterns before the main match.
    if let Some(optimized) = try_numopt(arena, id, var_names, options, cse_constants) {
        return optimized;
    }

    match arena.node(id).clone() {
        ExprNode::Num(nid) => {
            let r = arena.num(nid);
            let val = rational_to_f64(r);
            if r.is_integer() && in_precision_range(val, prec) {
                let n = r.numer();
                Ok(format!("{n}{suffix}"))
            } else {
                // Correctly rounded; beyond the range ±∞ (an integer literal
                // past f64::MAX does not compile: `overflowing_literals`).
                Ok(float_lit(val, prec))
            }
        }
        ExprNode::Symbol(sid) => {
            let sym_name = arena.symbols.name(sid);
            if var_names.contains(&sym_name) {
                Ok(sym_name.to_string())
            } else if let Some(idx_str) = sym_name.strip_prefix("__cse_") {
                let idx: usize = idx_str.parse().map_err(|_| {
                    SymplexError::unsupported(format!("invalid CSE variable name: {sym_name}"))
                })?;
                // Check if this CSE variable was resolved to a constant
                if let Some(&val) = cse_constants.get(&idx) {
                    Ok(float_lit(val, prec))
                } else {
                    Ok(format!("{}{idx}", temporaries(var_names)))
                }
            } else {
                Err(SymplexError::free_symbol(sym_name.to_string()))
            }
        }
        ExprNode::Pi => Ok(format!("{}::PI", consts_mod(options))),
        ExprNode::E => Ok(format!("{}::E", consts_mod(options))),
        // Named constants without a `std::f64::consts` entry: emit the
        // runtime's literals (`Display` of an `f64` is its shortest exact
        // round-trip form, so the text is unchanged).
        ExprNode::EulerGamma => Ok(format!("{}{suffix}", numeric_rt::EULER_GAMMA_F64)),
        ExprNode::Catalan => Ok(format!("{}{suffix}", numeric_rt::CATALAN_F64)),
        ExprNode::GoldenRatio => Ok(format!("{}{suffix}", numeric_rt::GOLDEN_RATIO_F64)),
        ExprNode::PhysicalConstant(_, value_id) => {
            // Emit the exact numeric value as Rust code
            expr_to_rust_cse(arena, value_id, var_names, options, cse_constants)
        }
        ExprNode::Infinity => Ok(prec.infinity().to_string()),
        ExprNode::NegInfinity => Ok(prec.neg_infinity().to_string()),
        ExprNode::NaN | ExprNode::ComplexInfinity => Ok(prec.nan().to_string()),
        ExprNode::Add(ref children) => {
            if children.is_empty() {
                return Ok(format!("0.0{suffix}"));
            }
            // Filter out zero-valued children (from CSE constant propagation;
            // float evidence: the emitted f64 constant is 0.0, so is the term).
            let live: Vec<ExprId> = children
                .iter()
                .copied()
                .filter(|&c| try_resolve_constant(arena, c, cse_constants).is_none_or(|v| v != 0.0))
                .collect();
            if live.is_empty() {
                return Ok(format!("0.0{suffix}"));
            }
            if live.len() == 1 {
                return expr_to_rust_cse(arena, live[0], var_names, options, cse_constants);
            }
            // FMA detection: partition children into FMA-eligible Mul nodes and others
            let mut fma_children: Vec<ExprId> = Vec::new();
            let mut non_fma_children: Vec<ExprId> = Vec::new();
            for &child in &live {
                if let ExprNode::Mul(factors) = arena.node(child)
                    && !is_neg_one_mul_codegen(arena, child)
                    && factors.len() >= 2
                    && !is_quotient(arena, child)
                {
                    fma_children.push(child);
                    continue;
                }
                non_fma_children.push(child);
            }

            let is_product =
                |x| temporary_of(arena, x).is_some_and(|i| cse_constants.products.contains(&i));
            if options.use_mul_add
                && !fma_children.is_empty()
                && (!non_fma_children.is_empty() || fma_children.len() >= 2)
                && !subtracts_products(arena, &live, &is_product)
            {
                return emit_fma_chain(
                    arena,
                    &fma_children,
                    &non_fma_children,
                    var_names,
                    options,
                    cse_constants,
                );
            }

            // Build parts with subtraction detection
            let mut parts = Vec::new();
            for (i, &child) in live.iter().enumerate() {
                let (is_neg, code) = if let ExprNode::Neg(inner) = *arena.node(child) {
                    (
                        true,
                        expr_to_rust_cse(arena, inner, var_names, options, cse_constants)?,
                    )
                } else if is_neg_one_mul_codegen(arena, child) {
                    (
                        true,
                        emit_mul_without_neg_one(arena, child, var_names, options, cse_constants)?,
                    )
                } else {
                    (
                        false,
                        expr_to_rust_cse(arena, child, var_names, options, cse_constants)?,
                    )
                };
                if i == 0 {
                    if is_neg {
                        parts.push(format!("-{code}"));
                    } else {
                        parts.push(code);
                    }
                } else if is_neg {
                    parts.push(format!(" - {code}"));
                } else {
                    parts.push(format!(" + {code}"));
                }
            }
            Ok(format!("({})", parts.join("")))
        }
        ExprNode::Mul(ref children) => {
            if children.is_empty() {
                return Ok(format!("1.0{suffix}"));
            }
            // Check for zero-valued children → whole product is 0 (float evidence:
            // the emitted f64 constant is 0.0)
            for &c in children.iter() {
                if let Some(v) = try_resolve_constant(arena, c, cse_constants)
                    && v == 0.0
                {
                    return Ok(format!("0.0{suffix}"));
                }
            }
            // Filter out 1.0-valued children
            let live: Vec<ExprId> = children
                .iter()
                .copied()
                .filter(|&c| try_resolve_constant(arena, c, cse_constants).is_none_or(|v| v != 1.0))
                .collect();
            if live.is_empty() {
                return Ok(format!("1.0{suffix}"));
            }
            if live.len() == 1 {
                return expr_to_rust_cse(arena, live[0], var_names, options, cse_constants);
            }
            // A quotient is a division (`floor(x/y)` at (49, 49) was 0 with
            // `x * y.powi(-1)`), and `-1` above the line a sign.
            let (above, below) = quotient(arena, &live);
            if !above.is_empty() && !below.is_empty() {
                return emit_quotient(arena, &above, &below, var_names, options, cse_constants);
            }
            // Detect leading -1 coefficient: emit -(rest) instead of (-1_f64 * rest)
            if live.len() >= 2
                && let Some(r) = arena.as_num(live[0])
                && r.is_integer()
                && r.numer().to_i64() == Some(-1)
            {
                let rest: Result<Vec<String>, _> = live[1..]
                    .iter()
                    .map(|&c| expr_to_rust_cse(arena, c, var_names, options, cse_constants))
                    .collect();
                let rest = rest?;
                return if rest.len() == 1 {
                    Ok(format!("(-{})", rest[0]))
                } else {
                    Ok(format!("-({})", rest.join(" * ")))
                };
            }
            let parts: Result<Vec<String>, _> = live
                .iter()
                .map(|&c| expr_to_rust_cse(arena, c, var_names, options, cse_constants))
                .collect();
            Ok(format!("({})", parts?.join(" * ")))
        }
        ExprNode::Pow(base, exp) => {
            let b = expr_to_rust_cse(arena, base, var_names, options, cse_constants)?;
            if let Some(r) = arena.as_num(exp) {
                if r.is_integer()
                    && let Some(n) = r.numer().to_i64()
                    && (-10..=10).contains(&n)
                {
                    // `{ let _p2 = b * b; _p2 * _p2 * b }` with an argument
                    // `_p2` in `b`: its last factor was the helper.
                    let bind = has_duplicating_emission(arena, base, options)
                        || var_names.contains(&"_p2");
                    return emit_powi(&b, n, bind, options);
                }
                if let Some(e) = odd_integer_beyond_f64(r) {
                    // The exponent rounds to an even `f64`: keep the sign of
                    // the odd power, |b|^e with the sign of b.
                    let ab = emit_unary_call("__b", "abs", options)?;
                    let p = emit_powf(&ab, &float_lit(e, prec), options)?;
                    let s = options.precision.suffix();
                    return Ok(format!(
                        "({{ let __b = {b}; let __m = {p}; if __b < 0.0{s} {{ -__m }} else {{ __m }} }})"
                    ));
                }
                // sqrt: exponent == 1/2
                if *r.numer() == 1 && *r.denom() == 2 {
                    return emit_unary_call(&b, "sqrt", options);
                }
                // cbrt: exponent == 1/3, the principal root, as `compile()`:
                // NaN for a negative base (its value `1 + √3·i` for −8 is
                // not real).  Any other rational exponent is `powf`, NaN for
                // a negative base; before 0.30 an odd denominator was the
                // real root (`real_root` builds that: `sign(x)·|x|^(1/q)`).
                if *r.numer() == 1 && *r.denom() == 3 {
                    let s = options.precision.suffix();
                    let nan = options.precision.nan();
                    let root = emit_unary_call("__b", "cbrt", options)?;
                    return Ok(format!(
                        "({{ let __b = {b}; if __b < 0.0{s} {{ {nan} }} else {{ {root} }} }})"
                    ));
                }
            }
            let e = expr_to_rust_cse(arena, exp, var_names, options, cse_constants)?;
            emit_powf(&b, &e, options)
        }
        ExprNode::Neg(inner) => {
            let inner_code = expr_to_rust_cse(arena, inner, var_names, options, cse_constants)?;
            Ok(format!("(-{inner_code})"))
        }
        ExprNode::Sin(x) => emit_unary(arena, x, "sin", var_names, options, cse_constants),
        ExprNode::Cos(x) => emit_unary(arena, x, "cos", var_names, options, cse_constants),
        ExprNode::Tan(x) => emit_unary(arena, x, "tan", var_names, options, cse_constants),
        ExprNode::Exp(x) => emit_unary(arena, x, "exp", var_names, options, cse_constants),
        // ln|Γ(u)| is the runtime's `lgamma`, which does not overflow.
        ExprNode::Ln(x) => match abs_gamma_arg(arena, x) {
            Some(u) => emit_rt_unary(arena, u, "lgamma", var_names, options, cse_constants),
            None => emit_unary(arena, x, "ln", var_names, options, cse_constants),
        },
        ExprNode::Abs(x) => emit_unary(arena, x, "abs", var_names, options, cse_constants),
        ExprNode::Asin(x) => emit_unary(arena, x, "asin", var_names, options, cse_constants),
        ExprNode::Acos(x) => emit_unary(arena, x, "acos", var_names, options, cse_constants),
        ExprNode::Atan(x) => emit_unary(arena, x, "atan", var_names, options, cse_constants),
        ExprNode::Atan2(y, x) => {
            let mut y_code = expr_to_rust_cse(arena, y, var_names, options, cse_constants)?;
            if may_be_negative_zero(arena, y) {
                y_code = format!("({y_code} + 0.0{suffix})");
            }
            let x_code = expr_to_rust_cse(arena, x, var_names, options, cse_constants)?;
            emit_atan2(&y_code, &x_code, options)
        }
        ExprNode::Sinh(x) => emit_unary(arena, x, "sinh", var_names, options, cse_constants),
        ExprNode::Cosh(x) => emit_unary(arena, x, "cosh", var_names, options, cse_constants),
        ExprNode::Tanh(x) => emit_unary(arena, x, "tanh", var_names, options, cse_constants),
        ExprNode::Asinh(x) => emit_unary(arena, x, "asinh", var_names, options, cse_constants),
        ExprNode::Acosh(x) => emit_unary(arena, x, "acosh", var_names, options, cse_constants),
        // std's `atanh` loses digits next to −1 (−8.40562138993 for
        // −8.40562139102 at −0.9999999), not next to 1: odd by hand.
        ExprNode::Atanh(x)
            if options.math_backend == MathBackend::Std
                && try_const_eval_f64(arena, x).is_none() =>
        {
            let code = expr_to_rust_cse(arena, x, var_names, options, cse_constants)?;
            let call = "__a.abs().atanh().copysign(__a)";
            Ok(format!(
                "({{ let __a = {code}; {} }})",
                wrap_domain_check(call, "__a", "atanh", options)
            ))
        }
        ExprNode::Atanh(x) => emit_unary(arena, x, "atanh", var_names, options, cse_constants),
        // A NaN argument gives NaN (it gave 0 and 0.5), as in `compile()`.
        // The argument is bound once when its own code repeats a
        // subexpression: nested `sign(sign(…))` grew as 3ⁿ.
        ExprNode::Sign(x) | ExprNode::Heaviside(x) => {
            let code = expr_to_rust_cse(arena, x, var_names, options, cse_constants)?;
            let s = options.precision.suffix();
            let nan = options.precision.nan();
            let (neg, zero) = if matches!(arena.node(id), ExprNode::Sign(_)) {
                ("-1.0", "0.0")
            } else {
                ("0.0", "0.5")
            };
            let chain = |v: &str| {
                format!(
                    "if {v} > 0.0{s} {{ 1.0{s} }} else if {v} < 0.0{s} {{ {neg}{s} }} else if {v} == 0.0{s} {{ {zero}{s} }} else {{ {nan} }}"
                )
            };
            if has_duplicating_emission(arena, x, options) || ends_with_cast(&code) {
                Ok(format!("({{ let __s = {code}; {} }})", chain("__s")))
            } else {
                Ok(format!("({})", chain(&code)))
            }
        }
        // 0 off the origin, NaN at it (and for NaN), as in `compile()`; the
        // `δ` of a constant is 0 (`fold_constants_for_emission` refuses
        // `δ(0)`).
        ExprNode::DiracDelta(x) => {
            let s = options.precision.suffix();
            if delta_of_constant(arena, x) {
                return Ok(format!("0.0{s}"));
            }
            let a = emit_unary(arena, x, "abs", var_names, options, cse_constants)?;
            let nan = options.precision.nan();
            Ok(format!("(if {a} > 0.0{s} {{ 0.0{s} }} else {{ {nan} }})"))
        }
        ExprNode::Floor(x) => emit_unary(arena, x, "floor", var_names, options, cse_constants),
        ExprNode::Ceiling(x) => emit_unary(arena, x, "ceil", var_names, options, cse_constants),
        ExprNode::Min(ref children) => {
            if children.is_empty() {
                return Ok(prec.infinity().to_string());
            }
            let mut code = expr_to_rust_cse(arena, children[0], var_names, options, cse_constants)?;
            for &c in &children[1..] {
                let c_code = expr_to_rust_cse(arena, c, var_names, options, cse_constants)?;
                code = emit_min(&code, &c_code, options);
            }
            Ok(code)
        }
        ExprNode::Max(ref children) => {
            if children.is_empty() {
                return Ok(prec.neg_infinity().to_string());
            }
            let mut code = expr_to_rust_cse(arena, children[0], var_names, options, cse_constants)?;
            for &c in &children[1..] {
                let c_code = expr_to_rust_cse(arena, c, var_names, options, cse_constants)?;
                code = emit_max(&code, &c_code, options);
            }
            Ok(code)
        }
        // Special functions → shared runtime helpers
        ExprNode::Gamma(x) => emit_rt_unary(arena, x, "gamma", var_names, options, cse_constants),
        // SymPy's `loggamma`: NaN for a negative non-integer argument.
        ExprNode::LogGamma(x) => {
            emit_rt_unary(arena, x, "loggamma", var_names, options, cse_constants)
        }
        ExprNode::Digamma(x) => {
            emit_rt_unary(arena, x, "digamma", var_names, options, cse_constants)
        }
        ExprNode::Erf(x) => emit_rt_unary(arena, x, "erf", var_names, options, cse_constants),
        ExprNode::Erfc(x) => emit_rt_unary(arena, x, "erfc", var_names, options, cse_constants),
        ExprNode::LambertW(x) => {
            emit_rt_unary(arena, x, "lambert_w0", var_names, options, cse_constants)
        }
        ExprNode::Factorial(x) => {
            emit_rt_unary(arena, x, "factorial", var_names, options, cse_constants)
        }
        ExprNode::Beta(a, b) => {
            emit_rt_binary(arena, a, b, "beta", var_names, options, cse_constants)
        }
        ExprNode::Binomial(n, k) => {
            emit_rt_binary(arena, n, k, "binomial", var_names, options, cse_constants)
        }
        ExprNode::Lib(f, ref apply_args) => emit_rt_func(
            arena,
            Func::from(f),
            apply_args,
            var_names,
            options,
            cse_constants,
        ),
        ExprNode::Internal(f, ref apply_args) => emit_rt_func(
            arena,
            Func::from(f),
            apply_args,
            var_names,
            options,
            cse_constants,
        ),
        ExprNode::Apply(sid, _) => Err(SymplexError::unsupported(format!(
            "cannot generate Rust code for user-defined Apply node `{}`",
            arena.symbols.name(sid)
        ))),
        // Unsupported nodes
        ExprNode::ImaginaryUnit => Err(SymplexError::unsupported(
            "cannot generate Rust code for imaginary unit",
        )),
        // Every value is real (NaN standing for one that is not): `re` is
        // the value, `im` is 0 — as in `compile()` (`real_root` of a symbol
        // not known to be real is a `Piecewise` on `im(x) = 0`).
        ExprNode::Re(x) => expr_to_rust_cse(arena, x, var_names, options, cse_constants),
        ExprNode::Im(x) => {
            let code = expr_to_rust_cse(arena, x, var_names, options, cse_constants)?;
            let s = options.precision.suffix();
            let nan = options.precision.nan();
            Ok(format!(
                "(if ({code}).is_nan() {{ {nan} }} else {{ 0.0{s} }})"
            ))
        }
        // Through the `rt` facet: the runtime helper, or the refusal.
        ExprNode::Conjugate(_)
        | ExprNode::Arg(_)
        | ExprNode::Si(_)
        | ExprNode::Ci(_)
        | ExprNode::Ei(_)
        | ExprNode::Li(_)
        | ExprNode::Zeta(_)
        | ExprNode::Polygamma(_, _)
        | ExprNode::KroneckerDelta(_, _) => match arena.node(id).func(arena) {
            Some((f, args)) => emit_rt_func(arena, f, &args, var_names, options, cse_constants),
            None => Err(SymplexError::unsupported(format!(
                "cannot generate Rust code for `{}`",
                arena.display(id)
            ))),
        },
        ExprNode::Derivative(_, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated Derivative",
        )),
        ExprNode::Integral(_, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated Integral",
        )),
        ExprNode::DefiniteIntegral(_, _, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated DefiniteIntegral",
        )),
        ExprNode::Sum(_, _, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for symbolic Sum",
        )),
        ExprNode::Product_(_, _, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for symbolic Product",
        )),
        ExprNode::Limit(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated Limit",
        )),
        ExprNode::Series(_, _, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated Series",
        )),
        ExprNode::LaplaceTransform(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated LaplaceTransform",
        )),
        ExprNode::InverseLaplaceTransform(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated InverseLaplaceTransform",
        )),
        ExprNode::Residue(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated Residue",
        )),
        ExprNode::RootOf(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for RootOf",
        )),
        ExprNode::DSolve(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated DSolve",
        )),
        ExprNode::RootSum(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for RootSum (implicit sum over polynomial roots)",
        )),
        ExprNode::ConditionSet(_, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for ConditionSet",
        )),
        ExprNode::Subs(_, _, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for unevaluated Subs",
        )),
        ExprNode::Piecewise(ref branches) => {
            codegen_piecewise(arena, branches, var_names, options, cse_constants)
        }
        // Boolean node in numeric position: 1.0 when true, 0.0 otherwise.
        ExprNode::BoolTrue
        | ExprNode::BoolFalse
        | ExprNode::Gt(_, _)
        | ExprNode::Ge(_, _)
        | ExprNode::Eq_(_, _)
        | ExprNode::Ne(_, _)
        | ExprNode::And(_)
        | ExprNode::Or(_)
        | ExprNode::Not(_) => {
            let cond = bool_to_rust(arena, id, var_names, options, cse_constants)?;
            Ok(format!(
                "(if {cond} {{ 1.0{suffix} }} else {{ 0.0{suffix} }})"
            ))
        }
        ExprNode::EmptySet
        | ExprNode::UniversalSet
        | ExprNode::Interval(_, _, _)
        | ExprNode::FiniteSet(_)
        | ExprNode::SetUnion(_)
        | ExprNode::SetIntersection(_)
        | ExprNode::SetComplement(_, _)
        | ExprNode::ImageSet(_, _) => Err(SymplexError::unsupported(
            "cannot generate Rust code for set-valued expressions",
        )),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Constant-folding helpers
// ═══════════════════════════════════════════════════════════════════════════

// Try to extract a concrete `f64` value from an expression node.
//
// Returns `Some(v)` when the node is a numeric literal (`Num`), `Pi`, or `E`.
// ═══════════════════════════════════════════════════════════════════════════
// Numerical optimization pattern detection
// ═══════════════════════════════════════════════════════════════════════════

/// Try to detect numerical optimization patterns and emit more precise code.
///
/// Returns `Some(Ok(code))` if a pattern matched, `Some(Err(..))` on error,
/// or `None` if no pattern matched (fall through to the normal emitter).
fn try_numopt(
    arena: &Arena,
    id: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Option<Result<String, SymplexError>> {
    let node = arena.node(id);

    // Pattern 1: exp(x) - 1 → x.exp_m1()
    // Scans Add children for an Exp(x) and a −1 constant, even in N-ary sums.
    if let ExprNode::Add(children) = node
        && children.len() >= 2
    {
        let mut exp_idx = None;
        let mut neg_one_idx = None;
        for (i, &child) in children.iter().enumerate() {
            if exp_idx.is_none()
                && let ExprNode::Exp(_) = arena.node(child)
            {
                exp_idx = Some(i);
            }
            if neg_one_idx.is_none() && numopt_resolves_to(arena, child, cse_constants, -1.0) {
                neg_one_idx = Some(i);
            }
        }
        if let (Some(ei), Some(ni)) = (exp_idx, neg_one_idx)
            && ei != ni
            && let ExprNode::Exp(x) = *arena.node(children[ei])
        {
            return Some(emit_exp_m1_in_add(
                arena,
                children,
                ei,
                ni,
                x,
                var_names,
                options,
                cse_constants,
            ));
        }
    }

    // Pattern 2: ln(1 + x) → x.ln_1p()
    if let ExprNode::Ln(inner) = node
        && let Some(r) = try_ln_1p(arena, *inner, var_names, options, cse_constants)
    {
        return Some(r);
    }

    // Pattern 3: ln(x) / ln(2) → x.log2()
    if let ExprNode::Mul(children) = node
        && children.len() == 2
    {
        if let Some(r) = try_log2(
            arena,
            children[0],
            children[1],
            var_names,
            options,
            cse_constants,
        ) {
            return Some(r);
        }
        if let Some(r) = try_log2(
            arena,
            children[1],
            children[0],
            var_names,
            options,
            cse_constants,
        ) {
            return Some(r);
        }
    }

    // Pattern 4: 2^x → x.exp2()
    if let ExprNode::Pow(base, exp) = node
        && let Some(val) = try_resolve_constant(arena, *base, cse_constants)
        && val == 2.0
    {
        let exp = *exp;
        let x_code = expr_to_rust_cse(arena, exp, var_names, options, cse_constants);
        return Some(x_code.and_then(|code| emit_numopt_call(&code, "exp2", "exp2", options)));
    }

    None
}

/// Check if the inner of `Ln` is `Add([1, x])` and emit `x.ln_1p()`.
fn try_ln_1p(
    arena: &Arena,
    inner: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Option<Result<String, SymplexError>> {
    if let ExprNode::Add(children) = arena.node(inner)
        && children.len() == 2
    {
        if numopt_resolves_to(arena, children[0], cse_constants, 1.0) {
            let x = children[1];
            let x_code = expr_to_rust_cse(arena, x, var_names, options, cse_constants);
            return Some(
                x_code.and_then(|code| emit_numopt_call(&code, "ln_1p", "log1p", options)),
            );
        }
        if numopt_resolves_to(arena, children[1], cse_constants, 1.0) {
            let x = children[0];
            let x_code = expr_to_rust_cse(arena, x, var_names, options, cse_constants);
            return Some(
                x_code.and_then(|code| emit_numopt_call(&code, "ln_1p", "log1p", options)),
            );
        }
    }
    None
}

/// Check if `maybe_ln` is `Ln(x)` and `maybe_inv` is `Pow(Ln(2), −1)`.
fn try_log2(
    arena: &Arena,
    maybe_ln: ExprId,
    maybe_inv_ln2: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Option<Result<String, SymplexError>> {
    // maybe_ln must be Ln(x)
    let x = match arena.node(maybe_ln) {
        ExprNode::Ln(x) => *x,
        _ => return None,
    };

    // maybe_inv_ln2 must be Pow(Ln(2), −1)
    if let ExprNode::Pow(base, exp) = arena.node(maybe_inv_ln2) {
        let base = *base;
        let exp = *exp;
        if !numopt_resolves_to(arena, exp, cse_constants, -1.0) {
            return None;
        }
        if let ExprNode::Ln(ln_arg) = arena.node(base)
            && let Some(val) = try_resolve_constant(arena, *ln_arg, cse_constants)
            && val == 2.0
        {
            let x_code = expr_to_rust_cse(arena, x, var_names, options, cse_constants);
            return Some(x_code.and_then(|code| emit_numopt_call(&code, "log2", "log2", options)));
        }
    }
    None
}

/// Check if an expression resolves to a specific constant value.
///
/// An exact rational must equal it exactly: `−1 − 10⁻²⁰` rounds to −1.0,
/// and `exp(x) − 1 − 10⁻²⁰` became `x.exp_m1()`.
fn numopt_resolves_to(
    arena: &Arena,
    id: ExprId,
    cse_constants: &FxHashMap<usize, f64>,
    expected: f64,
) -> bool {
    if let Some(r) = arena.as_num(id) {
        return rational_to_f64(r) == expected
            && r.is_integer()
            && r.numer().to_f64() == (expected);
    }
    if let Some(val) = try_resolve_constant(arena, id, cse_constants) {
        return val == expected;
    }
    // Also check Neg(inner) for negative expected values.
    if expected < 0.0
        && let ExprNode::Neg(inner) = arena.node(id)
        && let Some(val) = try_resolve_constant(arena, *inner, cse_constants)
    {
        return val == -expected;
    }
    false
}

/// Emit an `exp_m1` call inside an N-ary Add, combining with the remaining children.
#[allow(clippy::too_many_arguments)]
fn emit_exp_m1_in_add(
    arena: &Arena,
    children: &[ExprId],
    exp_idx: usize,
    neg_one_idx: usize,
    x: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    let x_code = expr_to_rust_cse(arena, x, var_names, options, cse_constants)?;
    let exp_m1_code = emit_numopt_call(&x_code, "exp_m1", "expm1", options)?;

    // Collect remaining children (everything except the Exp and −1).
    let remaining: Vec<ExprId> = children
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != exp_idx && i != neg_one_idx)
        .map(|(_, &c)| c)
        .collect();

    if remaining.is_empty() {
        return Ok(exp_m1_code);
    }

    // Build parts: exp_m1 first, then remaining children with sign detection.
    let mut parts = Vec::new();
    parts.push(exp_m1_code);

    for &child in &remaining {
        let (is_neg, code) = if let ExprNode::Neg(inner) = *arena.node(child) {
            (
                true,
                expr_to_rust_cse(arena, inner, var_names, options, cse_constants)?,
            )
        } else if is_neg_one_mul_codegen(arena, child) {
            (
                true,
                emit_mul_without_neg_one(arena, child, var_names, options, cse_constants)?,
            )
        } else {
            (
                false,
                expr_to_rust_cse(arena, child, var_names, options, cse_constants)?,
            )
        };

        if is_neg {
            parts.push(format!(" - {code}"));
        } else {
            parts.push(format!(" + {code}"));
        }
    }

    Ok(format!("({})", parts.join("")))
}

/// Emit a numerical optimization function call with the correct backend syntax.
fn emit_numopt_call(
    arg_code: &str,
    std_method: &str,
    libm_name: &str,
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    let call = match options.math_backend {
        MathBackend::Std => format!("{}.{std_method}()", receiver(arg_code)),
        MathBackend::Libm => {
            let ft = options.precision.type_name();
            format!("libm::{libm_name}({arg_code} as f64) as {ft}")
        }
        MathBackend::CfgGated => format!("math::{libm_name}({arg_code})"),
    };
    Ok(wrap_domain_check(&call, arg_code, std_method, options))
}

fn try_const_eval_f64(arena: &Arena, id: ExprId) -> Option<f64> {
    match arena.node(id) {
        ExprNode::Num(nid) => Some(rational_to_f64(arena.num(*nid))),
        ExprNode::Pi => Some(std::f64::consts::PI),
        ExprNode::E => Some(std::f64::consts::E),
        _ => None,
    }
}

/// Evaluate a named unary math function on a concrete `f64` value.
fn eval_unary_f64(func: &str, val: f64) -> Option<f64> {
    Some(match func {
        "sin" => val.sin(),
        "cos" => val.cos(),
        "tan" => val.tan(),
        "exp" => val.exp(),
        "ln" => val.ln(),
        "abs" => val.abs(),
        "asin" => val.asin(),
        "acos" => val.acos(),
        "atan" => val.atan(),
        "sinh" => val.sinh(),
        "cosh" => val.cosh(),
        "tanh" => val.tanh(),
        "asinh" => val.asinh(),
        "acosh" => val.acosh(),
        "atanh" => val.abs().atanh().copysign(val),
        "signum" => {
            if val > 0.0 {
                1.0
            } else if val < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "floor" => val.floor(),
        "ceil" => val.ceil(),
        "sqrt" => val.sqrt(),
        // The principal cube root (`x^(1/3)`): not real for x < 0.
        "cbrt" if val < 0.0 => f64::NAN,
        "cbrt" => val.cbrt(),
        _ => return None,
    })
}

/// An `f64` as a Rust expression of the configured precision: a suffixed
/// literal, or the type's `INFINITY`/`NEG_INFINITY`/`NAN` constant
/// (`format_float` printed `inf.0_f64` and `NaN.0_f64`, which do not
/// compile).
fn float_lit(v: f64, prec: Precision) -> String {
    if v.is_nan() {
        prec.nan().to_string()
    } else if !in_precision_range(v, prec) {
        if v > 0.0 {
            prec.infinity().to_string()
        } else {
            prec.neg_infinity().to_string()
        }
    } else {
        format!("{}{}", format_float(v), prec.suffix())
    }
}

/// `v` is finite in the configured float type (a literal past `f32::MAX`
/// does not compile either).
fn in_precision_range(v: f64, prec: Precision) -> bool {
    match prec {
        Precision::F64 => v.is_finite(),
        Precision::F32 => v.abs() <= f64::from(f32::MAX),
    }
}

/// The path of the float constants (`PI`, `E`): `core::` for the `no_std`
/// back ends (`std::f64::consts` does not resolve without `std`), `std::`
/// otherwise.
fn consts_mod(options: &CodegenOptions) -> &'static str {
    match (options.math_backend, options.precision) {
        (MathBackend::Std, p) => p.consts_mod(),
        (_, Precision::F64) => "core::f64::consts",
        (_, Precision::F32) => "core::f32::consts",
    }
}

/// `e` as an `f64` when `r` is an odd integer of magnitude beyond 2⁵³: its
/// nearest `f64` is even, so `b^e` would lose the sign of a negative base
/// (`(−1)^(2⁵³ + 1)` evaluated to 1).
pub(crate) fn odd_integer_beyond_f64(r: &Rational) -> Option<f64> {
    if !r.is_integer() || r.numer().is_even() || r.numer().magnitude().bits() <= 53 {
        return None;
    }
    Some(rational_to_f64(r))
}

/// The functions emitted with a domain precondition when
/// `checked_domain` is set (it names the argument twice more): `ln`,
/// `asin`, `acos`, `acosh`, `atanh`, `Γ`, `ln Γ`, `ψ`, `n!`, `W`, and the
/// library functions.
fn domain_checked(f: Func) -> bool {
    f.family() == crate::base::func::Family::Lib
        || matches!(
            f,
            Func::Ln
                | Func::Asin
                | Func::Acos
                | Func::Acosh
                | Func::Atanh
                | Func::Gamma
                | Func::LogGamma
                | Func::Digamma
                | Func::Factorial
                | Func::LambertW0
        )
}

/// Whether the Rust code of `id` repeats the code of a subexpression
/// (`sign`/`Heaviside` test their argument three times, `x³`…`x⁶` expand
/// to repeated products, a checked domain names the argument twice more):
/// a node that repeats its operand binds it to a local when this holds, so
/// nested repetition stays linear instead of growing as 3ⁿ.
fn has_duplicating_emission(arena: &Arena, id: ExprId, options: &CodegenOptions) -> bool {
    let mut stack = vec![id];
    let mut seen = rustc_hash::FxHashSet::default();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let node = arena.node(cur);
        let dup = match node {
            ExprNode::Sign(_) | ExprNode::Heaviside(_) => true,
            ExprNode::Pow(_, e) => arena.as_num(*e).is_some_and(|r| {
                r.is_integer() && r.numer().to_i64().is_some_and(|n| (3..=6).contains(&n))
            }),
            ExprNode::Apply(_, _) => options.checked_domain,
            node if node.func_head().is_some_and(domain_checked) => options.checked_domain,
            _ => false,
        };
        if dup {
            return true;
        }
        node.for_each_child(|c| stack.push(c));
    }
    false
}

/// Format an `f64` as a Rust literal (always includes a decimal point).
fn format_float(v: f64) -> String {
    // Float evidence: the spelling of the f64 literal itself.
    if v == 0.0 {
        "0.0".to_string()
    } else if v == 1.0 {
        "1.0".to_string()
    } else if v == -1.0 {
        "-1.0".to_string()
    } else {
        // Ensure a decimal point so Rust sees it as a float literal.
        let s = format!("{v}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// CSE constant propagation helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Check if an expression tree consists entirely of constant leaves.
///
/// Returns `true` when every leaf is a `Num`, `Pi`, or `E` node — or a CSE
/// symbol that was already resolved to a constant value.
fn is_pure_constant(arena: &Arena, id: ExprId, resolved: &FxHashMap<usize, f64>) -> bool {
    let mut stack = vec![id];
    while let Some(cur) = stack.pop() {
        match arena.node(cur) {
            ExprNode::Num(_) | ExprNode::Pi | ExprNode::E | ExprNode::PhysicalConstant(_, _) => {}
            ExprNode::Symbol(sid) => {
                let name = arena.symbols.name(*sid);
                if let Some(idx_str) = name.strip_prefix("__cse_")
                    && let Ok(idx) = idx_str.parse::<usize>()
                    && resolved.contains_key(&idx)
                {
                    continue;
                }
                return false;
            }
            other => {
                for child in other.children() {
                    stack.push(child);
                }
            }
        }
    }
    true
}

/// The value of a pure-constant CSE binding: its `f64` evaluation by
/// [`eval_constant_f64`] when that is within a few ulps of the certified
/// value (so the literal of an accurate formula is unchanged), the
/// certified value otherwise.  The naive evaluation alone lost what the
/// emitted formula keeps: a shared `exp(10⁻²⁰) − 1` (`exp_m1` in the
/// formula) became the literal 0, and `cot` of it NaN.
fn constant_binding_value(
    arena: &mut Arena,
    binding: ExprId,
    resolved: &FxHashMap<usize, f64>,
) -> Option<f64> {
    let naive = eval_constant_f64(arena, binding, resolved)?;
    // Earlier bindings and folded constants by their exact values.
    let mut reps: Vec<(ExprId, ExprId)> = Vec::new();
    for id in crate::base::walk::post_order_ids(arena, binding) {
        if let ExprNode::Symbol(sid) = arena.node(id)
            && let Some(idx) = arena.symbols.name(*sid).strip_prefix("__cse_")
            && let Ok(idx) = idx.parse::<usize>()
            && let Some(&v) = resolved.get(&idx)
            && let Some(r) = crate::base::numeric::f64_to_ratio_exact(v)
        {
            let nid = arena.intern_num(r);
            let num = arena.intern(ExprNode::Num(nid));
            reps.push((id, num));
        }
    }
    let exact = crate::transforms::subs::subs_map(arena, binding, &reps);
    match crate::transforms::evalf::evalf_f64(arena, exact) {
        Ok(v) if v.is_finite() && !(naive.is_finite() && f64_close(naive, v)) => Some(v),
        _ => Some(naive),
    }
}

/// Recursively evaluate a pure-constant expression to `f64`.
fn eval_constant_f64(
    arena: &Arena,
    id: ExprId,
    cse_constants: &FxHashMap<usize, f64>,
) -> Option<f64> {
    match arena.node(id).clone() {
        ExprNode::Num(nid) => Some(rational_to_f64(arena.num(nid))),
        ExprNode::Pi => Some(std::f64::consts::PI),
        ExprNode::E => Some(std::f64::consts::E),
        ExprNode::PhysicalConstant(_, value_id) => {
            eval_constant_f64(arena, value_id, cse_constants)
        }
        ExprNode::Symbol(sid) => {
            let name = arena.symbols.name(sid);
            let idx_str = name.strip_prefix("__cse_")?;
            let idx: usize = idx_str.parse().ok()?;
            cse_constants.get(&idx).copied()
        }
        ExprNode::Add(ref children) => {
            let mut sum = 0.0;
            for &c in children {
                sum += eval_constant_f64(arena, c, cse_constants)?;
            }
            Some(sum)
        }
        ExprNode::Mul(ref children) => {
            let mut prod = 1.0;
            for &c in children {
                prod *= eval_constant_f64(arena, c, cse_constants)?;
            }
            Some(prod)
        }
        ExprNode::Neg(inner) => eval_constant_f64(arena, inner, cse_constants).map(|v| -v),
        ExprNode::Pow(base, exp) => {
            let b = eval_constant_f64(arena, base, cse_constants)?;
            let e = eval_constant_f64(arena, exp, cse_constants)?;
            Some(b.powf(e))
        }
        ExprNode::Sin(x) => eval_constant_f64(arena, x, cse_constants).map(|v| v.sin()),
        ExprNode::Cos(x) => eval_constant_f64(arena, x, cse_constants).map(|v| v.cos()),
        ExprNode::Tan(x) => eval_constant_f64(arena, x, cse_constants).map(|v| v.tan()),
        ExprNode::Exp(x) => eval_constant_f64(arena, x, cse_constants).map(|v| v.exp()),
        ExprNode::Ln(x) => eval_constant_f64(arena, x, cse_constants).map(|v| v.ln()),
        ExprNode::Abs(x) => eval_constant_f64(arena, x, cse_constants).map(|v| v.abs()),
        _ => None,
    }
}

/// Try to resolve an expression to a known constant `f64`.
///
/// Checks direct numeric literals, Pi, E, and CSE symbols that were previously
/// resolved to constant values.
fn try_resolve_constant(
    arena: &Arena,
    id: ExprId,
    cse_constants: &FxHashMap<usize, f64>,
) -> Option<f64> {
    if let Some(v) = try_const_eval_f64(arena, id) {
        return Some(v);
    }
    if let ExprNode::Symbol(sid) = arena.node(id)
        && let Some(idx_str) = arena.symbols.name(*sid).strip_prefix("__cse_")
        && let Ok(idx) = idx_str.parse::<usize>()
    {
        return cse_constants.get(&idx).copied();
    }
    None
}

/// Check if `id` is a `Mul` node whose first factor is −1.
fn is_neg_one_mul_codegen(arena: &Arena, id: ExprId) -> bool {
    if let ExprNode::Mul(children) = arena.node(id)
        && let Some(&first) = children.first()
        && let ExprNode::Num(nid) = arena.node(first)
    {
        let r = arena.num(*nid);
        return r.is_integer() && r.numer().to_i64() == Some(-1);
    }
    false
}

/// `(a * b / c / d)`; a leading −1 is a sign.  The divisions follow each other
/// as in `compile()`: a product of the denominators may leave the range.
fn emit_quotient(
    arena: &Arena,
    above: &[ExprId],
    below: &[(ExprId, i32)],
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    let is_minus_one = |id: ExprId| {
        arena
            .as_num(id)
            .is_some_and(|r| r.is_integer() && r.numer().to_i64() == Some(-1))
    };
    let (sign, above) = match above {
        [first, rest @ ..] if !rest.is_empty() && is_minus_one(*first) => ("-", rest),
        all => ("", all),
    };
    let mut code = String::new();
    for (i, &factor) in above.iter().enumerate() {
        if i > 0 {
            code.push_str(" * ");
        }
        code.push_str(&expr_to_rust_cse(
            arena,
            factor,
            var_names,
            options,
            cse_constants,
        )?);
    }
    for &(base, n) in below {
        let b = expr_to_rust_cse(arena, base, var_names, options, cse_constants)?;
        let bind = has_duplicating_emission(arena, base, options) || var_names.contains(&"_p2");
        let power = if n == 1 {
            b
        } else {
            emit_powi(&b, i64::from(n), bind, options)?
        };
        code.push_str(" / ");
        code.push_str(&power);
    }
    Ok(if sign.is_empty() {
        format!("({code})")
    } else {
        format!("(-({code}))")
    })
}

/// Emit the non-neg-one part of a `Mul([-1, rest...])` node.
fn emit_mul_without_neg_one(
    arena: &Arena,
    id: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    if let ExprNode::Mul(ref children) = arena.node(id).clone() {
        let (above, below) = quotient(arena, &children[1..]);
        if !above.is_empty() && !below.is_empty() {
            return emit_quotient(arena, &above, &below, var_names, options, cse_constants);
        }
        let rest: Result<Vec<String>, _> = children[1..]
            .iter()
            .map(|&c| expr_to_rust_cse(arena, c, var_names, options, cse_constants))
            .collect();
        let mut rest = rest?;
        if let [only] = rest.as_mut_slice() {
            Ok(std::mem::take(only))
        } else {
            Ok(format!("({})", rest.join(" * ")))
        }
    } else {
        expr_to_rust_cse(arena, id, var_names, options, cse_constants)
    }
}

// Strip one level of outer parentheses when they wrap the entire string.
// ═══════════════════════════════════════════════════════════════════════════
// FMA (fused multiply-add) emission
// ═══════════════════════════════════════════════════════════════════════════

/// Emit an FMA chain for an `Add` node that contains `Mul` children.
///
/// `fma_children` are the `Mul` children eligible for fusion.
/// `non_fma_children` are everything else (negated products, plain terms, etc.).
#[allow(clippy::too_many_arguments)]
fn emit_fma_chain(
    arena: &Arena,
    fma_children: &[ExprId],
    non_fma_children: &[ExprId],
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    // Build the accumulator from non-FMA children (or the first Mul if all are FMA)
    let mut acc = if non_fma_children.is_empty() {
        // Use the first FMA candidate as a plain product (no addend yet)
        expr_to_rust_cse(arena, fma_children[0], var_names, options, cse_constants)?
    } else if non_fma_children.len() == 1 {
        let child = non_fma_children[0];
        // Preserve negation for single non-FMA child
        if let ExprNode::Neg(inner) = *arena.node(child) {
            let code = expr_to_rust_cse(arena, inner, var_names, options, cse_constants)?;
            format!("(-{code})")
        } else if is_neg_one_mul_codegen(arena, child) {
            let code = emit_mul_without_neg_one(arena, child, var_names, options, cse_constants)?;
            format!("(-{code})")
        } else {
            expr_to_rust_cse(arena, child, var_names, options, cse_constants)?
        }
    } else {
        // Build a parenthesized sum of non-FMA children with subtraction detection
        let mut parts = Vec::new();
        for (i, &child) in non_fma_children.iter().enumerate() {
            let (is_neg, code) = if let ExprNode::Neg(inner) = *arena.node(child) {
                (
                    true,
                    expr_to_rust_cse(arena, inner, var_names, options, cse_constants)?,
                )
            } else if is_neg_one_mul_codegen(arena, child) {
                (
                    true,
                    emit_mul_without_neg_one(arena, child, var_names, options, cse_constants)?,
                )
            } else {
                (
                    false,
                    expr_to_rust_cse(arena, child, var_names, options, cse_constants)?,
                )
            };
            if i == 0 {
                if is_neg {
                    parts.push(format!("-{code}"));
                } else {
                    parts.push(code);
                }
            } else if is_neg {
                parts.push(format!(" - {code}"));
            } else {
                parts.push(format!(" + {code}"));
            }
        }
        format!("({})", parts.join(""))
    };

    let start = if non_fma_children.is_empty() { 1 } else { 0 };
    for &mul_child in &fma_children[start..] {
        if let ExprNode::Mul(ref factors) = arena.node(mul_child).clone() {
            let first_code =
                expr_to_rust_cse(arena, factors[0], var_names, options, cse_constants)?;
            let rest_code = if factors.len() == 2 {
                expr_to_rust_cse(arena, factors[1], var_names, options, cse_constants)?
            } else {
                let parts: Result<Vec<String>, _> = factors[1..]
                    .iter()
                    .map(|&f| expr_to_rust_cse(arena, f, var_names, options, cse_constants))
                    .collect();
                format!("({})", parts?.join(" * "))
            };
            acc = emit_fma_call(&first_code, &rest_code, &acc, options);
        }
    }

    Ok(acc)
}

/// Emit a single FMA (fused multiply-add) call: `a * b + c`.
fn emit_fma_call(a: &str, b: &str, c: &str, options: &CodegenOptions) -> String {
    match options.math_backend {
        MathBackend::Std => format!("{}.mul_add({b}, {c})", receiver(a)),
        MathBackend::Libm => {
            let ft = options.precision.type_name();
            format!("libm::fma({a} as f64, {b} as f64, {c} as f64) as {ft}")
        }
        MathBackend::CfgGated => format!("math::fma({a}, {b}, {c})"),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Sin/cos pairing helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Detect sin/cos pairs among CSE bindings that share the same argument.
///
/// Returns `(emit_map, skip_flags)`:
/// - `emit_map`: position in `kept_bindings` → `(sin_cse_idx, cos_cse_idx, arg)`
///   for the first of each pair (where the combined `sin_cos` call should be emitted).
/// - `skip_flags`: `true` at positions that should be skipped (the second of each pair).
#[allow(clippy::type_complexity)]
fn detect_sin_cos_pairs(
    arena: &Arena,
    kept_bindings: &[(usize, ExprId)],
) -> (FxHashMap<usize, (usize, usize, ExprId)>, Vec<bool>) {
    let mut sin_map: FxHashMap<ExprId, (usize, usize)> = FxHashMap::default(); // arg → (cse_idx, pos)
    let mut cos_map: FxHashMap<ExprId, (usize, usize)> = FxHashMap::default();

    for (pos, &(cse_idx, binding_expr)) in kept_bindings.iter().enumerate() {
        match arena.node(binding_expr) {
            ExprNode::Sin(arg) => {
                sin_map.insert(*arg, (cse_idx, pos));
            }
            ExprNode::Cos(arg) => {
                cos_map.insert(*arg, (cse_idx, pos));
            }
            _ => {}
        }
    }

    let mut emit_map: FxHashMap<usize, (usize, usize, ExprId)> = FxHashMap::default();
    let mut skip_flags = vec![false; kept_bindings.len()];

    for (&arg, &(sin_cse_idx, sin_pos)) in &sin_map {
        if let Some(&(cos_cse_idx, cos_pos)) = cos_map.get(&arg) {
            let (first, second) = if sin_pos < cos_pos {
                (sin_pos, cos_pos)
            } else {
                (cos_pos, sin_pos)
            };
            emit_map.insert(first, (sin_cse_idx, cos_cse_idx, arg));
            skip_flags[second] = true;
        }
    }

    (emit_map, skip_flags)
}

/// Emit a sin_cos binding line for the given backend.
fn emit_sin_cos_binding(
    arena: &Arena,
    sin_cse_idx: usize,
    cos_cse_idx: usize,
    arg: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    let arg_code = expr_to_rust_cse(arena, arg, var_names, options, cse_constants)?;
    let call = match options.math_backend {
        MathBackend::Std => format!("{}.sin_cos()", receiver(&arg_code)),
        MathBackend::CfgGated => format!("math::sin_cos({arg_code})"),
        // `detect_sin_cos_pairs` is skipped for Libm (no sincos there); the
        // callers never pair under that backend.
        MathBackend::Libm => {
            return Err(codegen_invariant(
                "sin_cos pairing requested for the Libm backend",
            ));
        }
    };
    let temp = temporaries(var_names);
    Ok(format!(
        "    let ({temp}{sin_cse_idx}, {temp}{cos_cse_idx}) = {call};"
    ))
}

/// `s` starts with a `{ … }` block that does not span all of `s`.
fn starts_with_partial_block(s: &str) -> bool {
    if !s.starts_with('{') {
        return false;
    }
    let mut depth = 0i32;
    for (i, c) in s.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1 != s.len();
                }
            }
            _ => {}
        }
    }
    false
}

fn strip_outer_parens(s: &str) -> &str {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'(') || bytes.last() != Some(&b')') {
        return s;
    }
    let inner = &s[1..s.len() - 1];
    let mut depth: i32 = 0;
    for c in inner.chars() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return s;
                }
            }
            _ => {}
        }
    }
    if depth == 0 { inner } else { s }
}

// ═══════════════════════════════════════════════════════════════════════════
// Backend-aware emission helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Internal-invariant violation in the code generator (see the no-panics
/// policy in CONTRIBUTING.md): names the invariant instead of panicking.
fn codegen_invariant(reason: &str) -> SymplexError {
    SymplexError::computation_failed("codegen", format!("internal invariant violated: {reason}"))
}

/// `code` as the receiver of a method call.
///
/// Rust's method call binds tighter than unary minus, so `-2_f64.powf(x)`
/// is `-(2_f64.powf(x))`; a rendering that starts with `-` (negative
/// literals, `-(a * b)`) must be parenthesised before `.method()` is
/// appended.  Everything else the printer produces is either an atom or
/// already wrapped in `(…)`.
///
/// A cast (`libm::sin(x as f64) as f64`) is wrapped as well: neither a method
/// call nor `<` may follow it.
fn receiver(code: &str) -> String {
    if code.starts_with('-') || ends_with_cast(code) {
        format!("({code})")
    } else {
        code.to_string()
    }
}

/// Is the last thing in `code`, outside of all parentheses, a cast to a float?
fn ends_with_cast(code: &str) -> bool {
    code.ends_with(" as f64") || code.ends_with(" as f32")
}

/// Emit a unary math function call, resolving the argument first.
///
/// When the argument is a compile-time constant (numeric literal, π, or e),
/// the function is evaluated eagerly and the result emitted as a float literal
/// (constant folding).
fn emit_unary(
    arena: &Arena,
    arg: ExprId,
    func: &str,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    // Constant folding: evaluate at codegen time when the argument is known.
    // Float evidence: folds the f64 value the emitted code would compute.
    if let Some(val) = try_const_eval_f64(arena, arg)
        && let Some(result) = eval_unary_f64(func, val)
        && (result.is_finite() || result == 0.0)
    {
        let suffix = options.precision.suffix();
        return Ok(format!("{}{}", format_float(result), suffix));
    }
    let code = expr_to_rust_cse(arena, arg, var_names, options, cse_constants)?;
    emit_unary_call(&code, func, options)
}

/// Emit a unary math function call on an already-resolved code string.
fn emit_unary_call(
    arg_code: &str,
    func: &str,
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    let call = match options.math_backend {
        MathBackend::Std => format!("{}.{func}()", receiver(arg_code)),
        MathBackend::Libm => {
            let libm_fn = libm_function_name(func);
            format!(
                "libm::{libm_fn}({arg_code} as f64) as {}",
                options.precision.type_name()
            )
        }
        MathBackend::CfgGated => format!("math::{func}({arg_code})"),
    };
    Ok(wrap_domain_check(&call, arg_code, func, options))
}

/// Domain precondition for a unary function, as a Rust boolean expression
/// over `v` (already-resolved argument code), plus a human-readable name.
fn domain_condition(func: &str, v: &str, suffix: &str) -> Option<String> {
    Some(match func {
        "ln" => format!("{v} > 0.0{suffix}"),
        "sqrt" => format!("{v} >= 0.0{suffix}"),
        "asin" | "acos" => format!("({v}).abs() <= 1.0{suffix}"),
        "acosh" => format!("{v} >= 1.0{suffix}"),
        "atanh" => format!("({v}).abs() < 1.0{suffix}"),
        "ln_1p" | "log1p" => format!("{v} > -1.0{suffix}"),
        "lambert_w0" => format!("{v} >= -0.36787944117144233{suffix}"),
        "lambert_wm1" => {
            format!("({v} >= -0.36787944117144233{suffix} && {v} < 0.0{suffix})")
        }
        "bessel_y" | "bessel_k" => format!("{v} > 0.0{suffix}"),
        "gamma" | "lgamma" | "loggamma" | "digamma" | "factorial" => {
            let shift = if func == "factorial" { " + 1.0" } else { "" };
            format!("!(({v}{shift}) <= 0.0{suffix} && ({v}{shift}).fract() == 0.0{suffix})")
        }
        _ => return None,
    })
}

/// When `checked_domain` is enabled, wrap `call` in a block that asserts the
/// argument lies in the function's domain (debug builds only).
fn wrap_domain_check(call: &str, arg_code: &str, func: &str, options: &CodegenOptions) -> String {
    if !options.checked_domain {
        return call.to_string();
    }
    let suffix = options.precision.suffix();
    match domain_condition(func, arg_code, suffix) {
        // A checked argument holding checks of its own is bound once:
        // naming it three times grew as 3ⁿ (`ln(ln(ln(…)))`).
        Some(_) if arg_code.contains("debug_assert!") => {
            let cond = domain_condition(func, "__d", suffix).unwrap_or_default();
            let call = call.replacen(arg_code, "__d", 1);
            format!(
                "{{ let __d = {arg_code}; debug_assert!({cond}, \"{func}: argument {{}} outside domain\", __d); {call} }}"
            )
        }
        Some(cond) => format!(
            "{{ debug_assert!({cond}, \"{func}: argument {{}} outside domain\", {arg_code}); {call} }}"
        ),
        None => call.to_string(),
    }
}

/// `u` when `a` is `abs(gamma(u))`: `ln(a)` is then `ln|Γ(u)|`, the
/// overflow-safe `lgamma(u)` of the back ends.
pub(crate) fn abs_gamma_arg(arena: &Arena, a: ExprId) -> Option<ExprId> {
    let ExprNode::Abs(g) = arena.node(a) else {
        return None;
    };
    match arena.node(*g) {
        ExprNode::Gamma(u) => Some(*u),
        _ => None,
    }
}

/// Constant-fold a unary runtime helper when its argument is known.
fn eval_rt_unary(func: &str, v: f64) -> Option<f64> {
    use numeric_rt as rt;
    Some(match func {
        "gamma" => rt::gamma(v),
        "lgamma" => rt::lgamma(v),
        "loggamma" => rt::loggamma(v),
        "digamma" => rt::digamma(v),
        "erf" => rt::erf(v),
        "erfc" => rt::erfc(v),
        "lambert_w0" => rt::lambert_w0(v),
        "lambert_wm1" => rt::lambert_wm1(v),
        "factorial" => rt::factorial(v),
        _ => return None,
    })
}

/// Call a runtime helper: `symplex_rt::NAME([order,] args)` with `f32`
/// casts around the float arguments as needed.
fn rt_call(func: &str, order: Option<i32>, args: &[String], options: &CodegenOptions) -> String {
    let module = rt_embed::MODULE_NAME;
    let mut parts: Vec<String> = Vec::with_capacity(args.len() + 1);
    if let Some(n) = order {
        parts.push(format!("{n}"));
    }
    match options.precision {
        Precision::F64 => {
            parts.extend(args.iter().cloned());
            format!("{module}::{func}({})", parts.join(", "))
        }
        Precision::F32 => {
            parts.extend(args.iter().map(|a| format!("{a} as f64")));
            format!("{module}::{func}({}) as f32", parts.join(", "))
        }
    }
}

/// Emit a unary special function through the shared runtime.
fn emit_rt_unary(
    arena: &Arena,
    arg: ExprId,
    func: &str,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    if let Some(val) = try_const_eval_f64(arena, arg)
        && let Some(result) = eval_rt_unary(func, val)
        && result.is_finite()
    {
        let suffix = options.precision.suffix();
        return Ok(format!("{}{}", format_float(result), suffix));
    }
    let code = expr_to_rust_cse(arena, arg, var_names, options, cse_constants)?;
    let call = rt_call(func, None, std::slice::from_ref(&code), options);
    Ok(wrap_domain_check(&call, &code, func, options))
}

/// Emit a binary special function through the shared runtime.
fn emit_rt_binary(
    arena: &Arena,
    a: ExprId,
    b: ExprId,
    func: &str,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    let ca = expr_to_rust_cse(arena, a, var_names, options, cse_constants)?;
    let cb = expr_to_rust_cse(arena, b, var_names, options, cse_constants)?;
    Ok(rt_call(func, None, &[ca, cb], options))
}

/// The largest order or degree with code: a call takes a step per order,
/// 0.05 s here (`legendre(2000000000, x)` took 11 s a call).
const MAX_ORDER: u32 = 10_000_000;

/// Resolve a compile-time integer order/degree for Bessel functions and
/// orthogonal polynomials.
pub(crate) fn const_order(arena: &Arena, id: ExprId, what: &str) -> Result<i32, SymplexError> {
    let bounded = |n: i32| match n.unsigned_abs() {
        0..=MAX_ORDER => Ok(n),
        _ => Err(SymplexError::unsupported(format!(
            "{what} of order {n}: every call would take a step per order, at most {MAX_ORDER}"
        ))),
    };
    if let Some(r) = arena.as_num(id)
        && r.is_integer()
        && let Some(n) = r.numer().to_i32()
    {
        return bounded(n);
    }
    if let ExprNode::Neg(inner) = arena.node(id)
        && let Some(r) = arena.as_num(*inner)
        && r.is_integer()
        && let Some(n) = r.numer().to_i32()
    {
        return bounded(-n);
    }
    Err(SymplexError::unsupported(format!(
        "{what} requires a constant integer order/degree, got `{}`",
        arena.display(id)
    )))
}

/// The shared-runtime helper of a Lambert W call `lambertw(x[, k])`, which
/// the numeric back ends lower by its branch (the `rt` facet's
/// [`Kernel::Branches`]): `lambert_w0` for the principal branch, `lambert_wm1` for
/// `k = −1`.  Every other branch is complex-valued on the whole real axis
/// and has no `f64` code.
pub(crate) fn lambert_rt_helper(
    arena: &Arena,
    args: &[ExprId],
) -> Result<&'static str, SymplexError> {
    let k = match args {
        [_] => Some(0),
        [_, k] => arena
            .as_num(*k)
            .filter(|q| q.is_integer())
            .and_then(|q| q.trunc().to_i64()),
        _ => None,
    };
    match k {
        Some(0) => Ok("lambert_w0"),
        Some(-1) => Ok("lambert_wm1"),
        _ => Err(SymplexError::unsupported(match args.get(1) {
            Some(&k) => format!(
                "cannot generate real (f64) code for the Lambert W branch k = {}: only W₀ and W₋₁ \
                 are real on part of the real axis",
                arena.display(k)
            ),
            None => format!(
                "cannot generate code for `lambertw` with {} arguments",
                args.len()
            ),
        })),
    }
}

/// The runtime kernel of `f` in the back end `b` (the `rt` facet of the
/// function table, which every numeric back end reads), or the refusal:
/// `what` is the back end's "cannot generate … code for" prefix.
pub(crate) fn rt_kernel(f: Func, b: Backend, what: &str) -> Result<Kernel, SymplexError> {
    let rt = f.spec().rt;
    match rt.kernel {
        Kernel::Unary(_) | Kernel::Binary(_) | Kernel::Ordered(_) | Kernel::Branches(_)
            if rt.on(b) =>
        {
            Ok(rt.kernel)
        }
        _ => Err(SymplexError::unsupported(format!(
            "{what} `{}`{}",
            f.spec().name,
            rt.elsewhere(b)
        ))),
    }
}

/// Emit a call of a function through the shared runtime: the library
/// `Apply` nodes (Bessel functions, orthogonal polynomials, integer
/// sequences, the integrals) and the node-backed functions whose `rt`
/// facet names a helper (`Si`, `Ci`, `Ei`, `li`).
fn emit_rt_func(
    arena: &Arena,
    f: Func,
    args: &[ExprId],
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    let fname = f.spec().name;
    let arity_err = |n: usize| {
        SymplexError::unsupported(format!(
            "cannot generate code for `{fname}` with {} argument(s) (expected {n})",
            args.len()
        ))
    };
    match rt_kernel(
        f,
        Backend::Rust,
        "cannot generate Rust code for the special function",
    )? {
        Kernel::Branches(_) => {
            let helper = lambert_rt_helper(arena, args)?;
            emit_rt_unary(arena, args[0], helper, var_names, options, cse_constants)
        }
        Kernel::Ordered(helper) => {
            let [order, x] = args else {
                return Err(arity_err(2));
            };
            let order = const_order(arena, *order, fname)?;
            let x = expr_to_rust_cse(arena, *x, var_names, options, cse_constants)?;
            let call = rt_call(helper, Some(order), std::slice::from_ref(&x), options);
            Ok(wrap_domain_check(&call, &x, helper, options))
        }
        Kernel::Unary(helper) => {
            let [x] = args else {
                return Err(arity_err(1));
            };
            let x = expr_to_rust_cse(arena, *x, var_names, options, cse_constants)?;
            Ok(rt_call(helper, None, &[x], options))
        }
        Kernel::Binary(helper) => {
            let [a, b] = args else {
                return Err(arity_err(2));
            };
            let a = expr_to_rust_cse(arena, *a, var_names, options, cse_constants)?;
            let b = expr_to_rust_cse(arena, *b, var_names, options, cse_constants)?;
            Ok(rt_call(helper, None, &[a, b], options))
        }
        // `rt_kernel` returns helper kernels only.
        Kernel::Own | Kernel::None => Err(SymplexError::unsupported(format!(
            "cannot generate Rust code for the special function `{fname}`"
        ))),
    }
}

/// Emit a powi call; `bind`: the base code repeats subexpressions itself,
/// so an expansion binds it once (see [`has_duplicating_emission`]).
fn emit_powi(
    base_code: &str,
    exp: i64,
    bind: bool,
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    if bind && (3..=6).contains(&exp) {
        let inner = expand_powi("_p1", exp).unwrap_or_default();
        return Ok(format!("({{ let _p1 = {base_code}; {inner} }})"));
    }
    // Horner-style expansion for small positive exponents (3..=6)
    if let Some(expanded) = expand_powi(base_code, exp) {
        return Ok(expanded);
    }
    Ok(match options.math_backend {
        MathBackend::Std => format!("{}.powi({exp})", receiver(base_code)),
        MathBackend::Libm => {
            let ft = options.precision.type_name();
            format!("libm::pow({base_code} as f64, {exp}_f64) as {ft}")
        }
        MathBackend::CfgGated => format!("math::powi({base_code}, {exp})"),
    })
}

/// Expand `base.powi(n)` for small positive integer exponents (3..=6)
/// into efficient multiplication chains.  Returns `None` for exponents
/// that should keep the generic `powi` call.
fn expand_powi(base: &str, n: i64) -> Option<String> {
    match n {
        3 => Some(format!("({base} * {base} * {base})")),
        4 => Some(format!("{{ let _p2 = {base} * {base}; _p2 * _p2 }}")),
        5 => Some(format!(
            "{{ let _p2 = {base} * {base}; _p2 * _p2 * {base} }}"
        )),
        6 => Some(format!("{{ let _p2 = {base} * {base}; _p2 * _p2 * _p2 }}")),
        _ => None,
    }
}

/// Emit a powf call.
fn emit_powf(
    base_code: &str,
    exp_code: &str,
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    Ok(match options.math_backend {
        MathBackend::Std => format!("{}.powf({exp_code})", receiver(base_code)),
        MathBackend::Libm => {
            let ft = options.precision.type_name();
            format!("libm::pow({base_code} as f64, {exp_code} as f64) as {ft}")
        }
        MathBackend::CfgGated => format!("math::powf({base_code}, {exp_code})"),
    })
}

/// Emit an atan2 call.
fn emit_atan2(
    y_code: &str,
    x_code: &str,
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    Ok(match options.math_backend {
        MathBackend::Std => format!("{}.atan2({x_code})", receiver(y_code)),
        MathBackend::Libm => {
            let ft = options.precision.type_name();
            format!("libm::atan2({y_code} as f64, {x_code} as f64) as {ft}")
        }
        MathBackend::CfgGated => format!("math::atan2({y_code}, {x_code})"),
    })
}

/// Emit a min call.
///
/// NaN propagates, as in `compile()` and the other back ends: `f64::min`
/// and `libm::fmin` return the other operand (IEEE `minNum`), so
/// `min(x, NaN)` was `x` here and NaN in the VM.  Each operand is
/// evaluated once.
fn emit_min(a_code: &str, b_code: &str, options: &CodegenOptions) -> String {
    match options.math_backend {
        MathBackend::Std | MathBackend::Libm => format!(
            "{{ let (m0, m1) = ({a_code}, {b_code}); if m0 <= m1 || m0.is_nan() {{ m0 }} else {{ m1 }} }}"
        ),
        MathBackend::CfgGated => format!("math::min({a_code}, {b_code})"),
    }
}

/// Emit a max call (NaN-propagating, see [`emit_min`]).
fn emit_max(a_code: &str, b_code: &str, options: &CodegenOptions) -> String {
    match options.math_backend {
        MathBackend::Std | MathBackend::Libm => format!(
            "{{ let (m0, m1) = ({a_code}, {b_code}); if m0 >= m1 || m0.is_nan() {{ m0 }} else {{ m1 }} }}"
        ),
        MathBackend::CfgGated => format!("math::max({a_code}, {b_code})"),
    }
}

/// Map our internal function names to libm function names.
fn libm_function_name(func: &str) -> &str {
    match func {
        "ln" => "log",
        "abs" => "fabs",
        "signum" => "copysign", // we handle signum specially below
        _ => func,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Piecewise & boolean codegen
// ═══════════════════════════════════════════════════════════════════════════

/// Generate Rust code for a piecewise expression as a chain of if/else.
fn codegen_piecewise(
    arena: &Arena,
    branches: &[(ExprId, ExprId)],
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    if branches.is_empty() {
        return Ok(options.precision.nan().to_string());
    }

    let mut parts = Vec::new();
    for (i, &(value, cond)) in branches.iter().enumerate() {
        let val_code = expr_to_rust_cse(arena, value, var_names, options, cse_constants)?;
        let cond_code = bool_to_rust(arena, cond, var_names, options, cse_constants)?;
        if i == 0 {
            parts.push(format!("if {cond_code} {{ {val_code} }}"));
        } else {
            parts.push(format!("else if {cond_code} {{ {val_code} }}"));
        }
    }
    parts.push(format!("else {{ {} }}", options.precision.nan()));
    // Parenthesised: an `if` expression at the start of a statement is a
    // statement in Rust, so `if c { a } else { b } + y` did not compile
    // (a `Piecewise` term first in a sum, e.g. `real_root` of a symbol not
    // known to be real).
    Ok(format!("({})", parts.join(" ")))
}

/// Convert a boolean expression node to Rust source code.
fn bool_to_rust(
    arena: &Arena,
    id: ExprId,
    var_names: &[&str],
    options: &CodegenOptions,
    cse_constants: &Temporaries,
) -> Result<String, SymplexError> {
    match arena.node(id).clone() {
        ExprNode::BoolTrue => Ok("true".to_string()),
        ExprNode::BoolFalse => Ok("false".to_string()),
        ExprNode::Gt(a, b) => {
            let la = expr_to_rust_cse(arena, a, var_names, options, cse_constants)?;
            let lb = expr_to_rust_cse(arena, b, var_names, options, cse_constants)?;
            Ok(format!("({la} > {lb})"))
        }
        ExprNode::Ge(a, b) => {
            let la = expr_to_rust_cse(arena, a, var_names, options, cse_constants)?;
            let lb = expr_to_rust_cse(arena, b, var_names, options, cse_constants)?;
            Ok(format!("({la} >= {lb})"))
        }
        ExprNode::Eq_(a, b) => {
            let la = expr_to_rust_cse(arena, a, var_names, options, cse_constants)?;
            let lb = expr_to_rust_cse(arena, b, var_names, options, cse_constants)?;
            Ok(format!("({la} == {lb})"))
        }
        ExprNode::Ne(a, b) => {
            let la = expr_to_rust_cse(arena, a, var_names, options, cse_constants)?;
            let lb = expr_to_rust_cse(arena, b, var_names, options, cse_constants)?;
            Ok(format!("({la} != {lb})"))
        }
        ExprNode::And(ref children) => {
            let parts: Result<Vec<String>, _> = children
                .iter()
                .map(|&c| bool_to_rust(arena, c, var_names, options, cse_constants))
                .collect();
            Ok(format!("({})", parts?.join(" && ")))
        }
        ExprNode::Or(ref children) => {
            let parts: Result<Vec<String>, _> = children
                .iter()
                .map(|&c| bool_to_rust(arena, c, var_names, options, cse_constants))
                .collect();
            Ok(format!("({})", parts?.join(" || ")))
        }
        ExprNode::Not(inner) => {
            let code = bool_to_rust(arena, inner, var_names, options, cse_constants)?;
            Ok(format!("(!{code})"))
        }
        _ => Err(SymplexError::unsupported(format!(
            "cannot generate Rust boolean code for node: {:?}",
            arena.node(id)
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::arena::Arena;

    fn sym(a: &mut Arena, name: &str) -> ExprId {
        a.symbol(name)
    }

    // Helper that uses default options (Std backend, f64)
    fn default_opts() -> CodegenOptions {
        CodegenOptions::default()
    }

    #[test]
    fn codegen_simple_number() {
        let mut a = Arena::new();
        let five = a.int(5);
        let code = expr_to_rust(&a, five, &[], &default_opts()).unwrap();
        assert_eq!(code, "5_f64");
    }

    #[test]
    fn codegen_rational_number() {
        let mut a = Arena::new();
        let half = a.rational(1, 2);
        let code = expr_to_rust(&a, half, &[], &default_opts()).unwrap();
        assert_eq!(code, "0.5_f64");
    }

    #[test]
    fn codegen_variable() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let code = expr_to_rust(&a, x, &["x"], &default_opts()).unwrap();
        assert_eq!(code, "x");
    }

    #[test]
    fn codegen_free_symbol_is_error() {
        let mut a = Arena::new();
        let y = sym(&mut a, "y");
        let result = expr_to_rust(&a, y, &["x"], &default_opts());
        assert!(result.is_err());
    }

    #[test]
    fn codegen_pi_and_e() {
        let a = Arena::new();
        let pi_code = expr_to_rust(&a, a.pi, &[], &default_opts()).unwrap();
        assert_eq!(pi_code, "std::f64::consts::PI");

        let e_code = expr_to_rust(&a, a.e_const, &[], &default_opts()).unwrap();
        assert_eq!(e_code, "std::f64::consts::E");
    }

    #[test]
    fn codegen_sin_cos() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let code = expr_to_rust(&a, sin_x, &["x"], &default_opts()).unwrap();
        assert!(code.contains(".sin()"));

        let cos_x = a.cos(x);
        let code = expr_to_rust(&a, cos_x, &["x"], &default_opts()).unwrap();
        assert!(code.contains(".cos()"));
    }

    #[test]
    fn codegen_pow_integer_uses_powi() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let code = expr_to_rust(&a, x2, &["x"], &default_opts()).unwrap();
        assert!(code.contains("powi(2)"), "expected powi(2), got: {code}");
    }

    #[test]
    fn codegen_pow_half_uses_sqrt() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let half = a.rational(1, 2);
        let sqrt_x = a.pow(x, half);
        let code = expr_to_rust(&a, sqrt_x, &["x"], &default_opts()).unwrap();
        assert!(code.contains(".sqrt()"), "expected sqrt(), got: {code}");
    }

    #[test]
    fn codegen_neg() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let neg_x = a.neg(x);
        let code = expr_to_rust(&a, neg_x, &["x"], &default_opts()).unwrap();
        assert!(code.contains('-'), "expected negation, got: {code}");
    }

    #[test]
    fn codegen_to_rust_fn_produces_valid_fn() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let code = to_rust_fn(&mut a, x2, "square", &["x"]).unwrap();
        assert!(code.contains("pub fn square(x: f64) -> f64 {"));
        assert!(code.contains('}'));
    }

    #[test]
    fn codegen_cse_temp_variable() {
        let mut a = Arena::new();
        let cse_var = sym(&mut a, "__cse_0");
        let code = expr_to_rust(&a, cse_var, &["x"], &default_opts()).unwrap();
        assert_eq!(code, "t0");
    }

    #[test]
    fn codegen_exp_ln() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let exp_x = a.exp(x);
        let code = expr_to_rust(&a, exp_x, &["x"], &default_opts()).unwrap();
        assert!(code.contains(".exp()"));

        let ln_x = a.ln(x);
        let code = expr_to_rust(&a, ln_x, &["x"], &default_opts()).unwrap();
        assert!(code.contains(".ln()"));
    }

    #[test]
    fn codegen_abs_sign() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let abs_x = a.abs(x);
        let code = expr_to_rust(&a, abs_x, &["x"], &default_opts()).unwrap();
        assert!(code.contains(".abs()"));

        let sign_x = a.sign(x);
        let code = expr_to_rust(&a, sign_x, &["x"], &default_opts()).unwrap();
        assert!(
            code.contains("if x > 0.0_f64"),
            "sign(x) should emit inline if-expression, got: {code}"
        );
    }

    #[test]
    fn codegen_hyperbolic_functions() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");

        let sinh_x = a.sinh(x);
        assert!(
            expr_to_rust(&a, sinh_x, &["x"], &default_opts())
                .unwrap()
                .contains(".sinh()")
        );

        let cosh_x = a.cosh(x);
        assert!(
            expr_to_rust(&a, cosh_x, &["x"], &default_opts())
                .unwrap()
                .contains(".cosh()")
        );

        let tanh_x = a.tanh(x);
        assert!(
            expr_to_rust(&a, tanh_x, &["x"], &default_opts())
                .unwrap()
                .contains(".tanh()")
        );
    }

    #[test]
    fn codegen_inverse_trig() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");

        let asin_x = a.asin(x);
        assert!(
            expr_to_rust(&a, asin_x, &["x"], &default_opts())
                .unwrap()
                .contains(".asin()")
        );

        let acos_x = a.acos(x);
        assert!(
            expr_to_rust(&a, acos_x, &["x"], &default_opts())
                .unwrap()
                .contains(".acos()")
        );

        let atan_x = a.atan(x);
        assert!(
            expr_to_rust(&a, atan_x, &["x"], &default_opts())
                .unwrap()
                .contains(".atan()")
        );
    }

    #[test]
    fn codegen_add_mul() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");

        let sum = a.add(&[x, y]);
        let code = expr_to_rust(&a, sum, &["x", "y"], &default_opts()).unwrap();
        assert!(code.contains('+'), "expected +, got: {code}");

        let prod = a.mul(&[x, y]);
        let code = expr_to_rust(&a, prod, &["x", "y"], &default_opts()).unwrap();
        assert!(code.contains('*'), "expected *, got: {code}");
    }

    #[test]
    fn codegen_two_param_fn() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let sum = a.add(&[x, y]);
        let code = to_rust_fn(&mut a, sum, "add_xy", &["x", "y"]).unwrap();
        assert!(code.contains("x: f64, y: f64"));
        assert!(code.contains("pub fn add_xy"));
    }

    #[test]
    fn codegen_imaginary_is_error() {
        let a = Arena::new();
        let result = expr_to_rust(&a, a.i_unit, &[], &default_opts());
        assert!(result.is_err());
    }

    #[test]
    fn codegen_atan2() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let at2 = a.atan2(y, x);
        let code = expr_to_rust(&a, at2, &["x", "y"], &default_opts()).unwrap();
        assert!(code.contains(".atan2("), "expected atan2, got: {code}");
    }

    #[test]
    fn codegen_negative_powi() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let neg_two = a.int(-2);
        let x_neg2 = a.pow(x, neg_two);
        let code = expr_to_rust(&a, x_neg2, &["x"], &default_opts()).unwrap();
        assert!(code.contains("powi(-2)"), "expected powi(-2), got: {code}");
    }

    #[test]
    fn codegen_inverse_hyperbolic() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");

        let asinh_x = a.asinh(x);
        assert!(
            expr_to_rust(&a, asinh_x, &["x"], &default_opts())
                .unwrap()
                .contains(".asinh()")
        );

        let acosh_x = a.acosh(x);
        assert!(
            expr_to_rust(&a, acosh_x, &["x"], &default_opts())
                .unwrap()
                .contains(".acosh()")
        );

        let atanh_x = a.atanh(x);
        assert!(
            expr_to_rust(&a, atanh_x, &["x"], &default_opts())
                .unwrap()
                .contains(".atanh()")
        );
    }

    // ── New tests for CodegenOptions ───────────────────────────────────

    #[test]
    fn codegen_f32_precision() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let opts = CodegenOptions {
            precision: Precision::F32,
            ..Default::default()
        };
        let code = to_rust_fn_with_options(&mut a, x2, "square", &["x"], &opts).unwrap();
        assert!(code.contains("f32"), "expected f32 in output, got:\n{code}");
        assert!(
            code.contains("pub fn square(x: f32) -> f32"),
            "expected f32 signature, got:\n{code}"
        );
    }

    #[test]
    fn codegen_f32_consts() {
        let a = Arena::new();
        let opts = CodegenOptions {
            precision: Precision::F32,
            ..Default::default()
        };
        let pi_code = expr_to_rust(&a, a.pi, &[], &opts).unwrap();
        assert_eq!(pi_code, "std::f32::consts::PI");
    }

    #[test]
    fn codegen_inline_annotation() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let opts = CodegenOptions {
            inline: true,
            ..Default::default()
        };
        let code = to_rust_fn_with_options(&mut a, x, "id", &["x"], &opts).unwrap();
        assert!(
            code.contains("#[inline]"),
            "expected #[inline], got:\n{code}"
        );
    }

    #[test]
    fn codegen_must_use_annotation() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let opts = CodegenOptions {
            must_use: true,
            ..Default::default()
        };
        let code = to_rust_fn_with_options(&mut a, x, "id", &["x"], &opts).unwrap();
        assert!(
            code.contains("#[must_use]"),
            "expected #[must_use], got:\n{code}"
        );
    }

    #[test]
    fn codegen_no_must_use() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let opts = CodegenOptions {
            must_use: false,
            ..Default::default()
        };
        let code = to_rust_fn_with_options(&mut a, x, "id", &["x"], &opts).unwrap();
        assert!(
            !code.contains("#[must_use]"),
            "should not have #[must_use], got:\n{code}"
        );
    }

    #[test]
    fn codegen_libm_backend_sin() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let opts = CodegenOptions {
            math_backend: MathBackend::Libm,
            ..Default::default()
        };
        let code = expr_to_rust(&a, sin_x, &["x"], &opts).unwrap();
        assert!(
            code.contains("libm::sin("),
            "expected libm::sin, got: {code}"
        );
    }

    #[test]
    fn codegen_cfg_gated_backend() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let opts = CodegenOptions {
            math_backend: MathBackend::CfgGated,
            ..Default::default()
        };
        let code = to_rust_fn_with_options(&mut a, sin_x, "f", &["x"], &opts).unwrap();
        assert!(
            code.contains("mod math {"),
            "expected cfg-gated math module, got:\n{code}"
        );
        assert!(
            code.contains("math::sin("),
            "expected math::sin call, got:\n{code}"
        );
    }

    #[test]
    fn codegen_no_cse_option() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let two = a.int(2);
        let sin_sq = a.pow(sin_x, two);
        let expr = a.add(&[sin_sq, sin_x]);
        let opts = CodegenOptions {
            cse: false,
            ..Default::default()
        };
        let code = to_rust_fn_with_options(&mut a, expr, "f", &["x"], &opts).unwrap();
        // With CSE off, there should be no let tN bindings
        assert!(
            !code.contains("let t"),
            "expected no CSE bindings with cse=false, got:\n{code}"
        );
    }

    #[test]
    fn codegen_matrix_fn() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let sin_x = a.sin(x);
        let cos_y = a.cos(y);
        let one = a.int(1);
        let zero = a.int(0);
        let entries = vec![sin_x, cos_y, zero, one];
        let opts = CodegenOptions::default();
        let code = matrix_to_rust_fn(&mut a, &entries, 2, 2, "rot", &["x", "y"], &opts).unwrap();
        assert!(
            code.contains("[f64; 4]"),
            "expected [f64; 4] return type, got:\n{code}"
        );
        assert!(
            code.contains("pub fn rot("),
            "expected function name, got:\n{code}"
        );
    }

    // ── Constant folding tests ─────────────────────────────────────

    #[test]
    fn codegen_constant_folds_cos_zero() {
        let mut a = Arena::new();
        let zero = a.int(0);
        let cos_zero = a.cos(zero);
        let code = expr_to_rust(&a, cos_zero, &[], &default_opts()).unwrap();
        assert!(
            !code.contains(".cos()"),
            "should constant-fold cos(0): {code}"
        );
        // `cos(0)` folds when it is built (since 0.30), so the literal is
        // the integer 1.
        assert!(
            code.contains("1.0") || code.contains("1_f64"),
            "should produce 1: {code}"
        );
    }

    #[test]
    fn codegen_constant_folds_sin_zero() {
        let mut a = Arena::new();
        let zero = a.int(0);
        let sin_zero = a.sin(zero);
        let code = expr_to_rust(&a, sin_zero, &[], &default_opts()).unwrap();
        assert!(
            !code.contains(".sin()"),
            "should constant-fold sin(0): {code}"
        );
        // `sin(0)` folds when it is built (since 0.30), so the literal is
        // the integer 0.
        assert!(
            code.contains("0.0") || code.contains("0_f64"),
            "should produce 0: {code}"
        );
    }

    #[test]
    fn codegen_constant_folds_exp_zero() {
        let mut a = Arena::new();
        let zero = a.int(0);
        let exp_zero = a.exp(zero);
        let code = expr_to_rust(&a, exp_zero, &[], &default_opts()).unwrap();
        assert!(
            !code.contains(".exp()"),
            "should constant-fold exp(0): {code}"
        );
        // `exp(0)` folds when it is built (since 0.30), so the literal is
        // the integer 1.
        assert!(
            code.contains("1.0") || code.contains("1_f64"),
            "should produce 1: {code}"
        );
    }

    #[test]
    fn codegen_constant_folds_sin_pi() {
        let mut a = Arena::new();
        let pi = a.pi;
        let sin_pi = a.sin(pi);
        let code = expr_to_rust(&a, sin_pi, &[], &default_opts()).unwrap();
        // sin(pi) ≈ 0 — should be constant-folded (not a .sin() call)
        assert!(
            !code.contains(".sin()"),
            "should constant-fold sin(pi): {code}"
        );
    }

    #[test]
    fn codegen_no_fold_for_variable() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        let code = expr_to_rust(&a, sin_x, &["x"], &default_opts()).unwrap();
        assert!(
            code.contains(".sin()"),
            "variable arg should NOT be folded: {code}"
        );
    }

    #[test]
    fn codegen_neg_one_mul_emits_negation() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let neg_one = a.int(-1);
        let product = a.mul(&[neg_one, x]);
        let code = expr_to_rust(&a, product, &["x"], &default_opts()).unwrap();
        assert!(
            !code.contains("-1"),
            "should not contain -1 literal: {code}"
        );
        assert!(code.contains("(-x)"), "should emit (-x): {code}");
    }

    /// `f` of symbols in a fresh arena, with a constant integer where the
    /// `rt` kernel needs one (the order of `besselj(2, x)`, the branch of
    /// `lambertw(x, -1)`).
    fn sample_call(f: Func) -> (Arena, ExprId) {
        use crate::base::func::ArgCount;
        let mut a = Arena::new();
        let n = match f.spec().arity {
            ArgCount::Exactly(n) => usize::from(n),
            ArgCount::Between { max, .. } => usize::from(max),
            ArgCount::AtLeast(n) => usize::from(n).max(2),
        };
        let mut args: Vec<ExprId> = ["x", "y", "z", "t"][..n]
            .iter()
            .map(|s| a.symbol(s))
            .collect();
        match f.spec().rt.kernel {
            Kernel::Ordered(_) => args[0] = a.int(2),
            Kernel::Branches(_) => args[1] = a.int(-1),
            _ => {}
        }
        let e = a.func(f, &args).unwrap_or_else(|e| panic!("{f:?}: {e}"));
        (a, e)
    }

    /// The `rt` facet is what the four back ends do: each function compiles
    /// or emits exactly in the back ends its facet claims (and every refusal
    /// is `NotImplemented`).  Up to 0.49 each back end kept its own list
    /// and they drifted: `compile` evaluated erfi, Shi, Chi, the Fresnel
    /// integrals, Si, Ci, Ei and li, which `to_rust_fn` and `to_c_fn`
    /// refused.
    #[test]
    fn the_rt_facet_is_what_every_back_end_does() {
        use crate::output::codegen::codegen_py::{Target, to_expr_code};
        let vars = ["x", "y", "z", "t"];
        let mut wrong = Vec::new();
        for &f in Func::ALL {
            let rt = f.spec().rt;
            let results = [
                (Backend::Vm, {
                    let (mut a, e) = sample_call(f);
                    crate::output::lambdify::compile(&mut a, e, &vars).map(|_| ())
                }),
                (Backend::Rust, {
                    let (mut a, e) = sample_call(f);
                    to_rust_fn(&mut a, e, "f", &vars).map(|_| ())
                }),
                (Backend::C, {
                    let (mut a, e) = sample_call(f);
                    codegen_c::to_c_fn(&mut a, e, "f", &vars).map(|_| ())
                }),
                (Backend::Python, {
                    let (mut a, e) = sample_call(f);
                    to_expr_code(&mut a, e, Target::Python).map(|_| ())
                }),
            ];
            for (b, r) in results {
                match r {
                    Ok(()) if rt.on(b) => {}
                    Err(SymplexError::NotImplemented(_)) if !rt.on(b) => {}
                    other => wrong.push(format!("{f:?} {b:?}: facet {} but {other:?}", rt.on(b))),
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Every runtime helper of a function the `rt` facet claims for Rust is
    /// a public function of the embedded runtime (`numeric_rt`).
    #[test]
    fn every_function_claimed_for_rust_has_its_helper() {
        let helpers = rt_embed::all_helper_fns();
        for &f in Func::ALL {
            let rt = f.spec().rt;
            assert!(
                !matches!(rt.kernel, Kernel::None)
                    || rt.backends == crate::base::func::Backends::NONE,
                "{f:?}: no kernel, yet claimed"
            );
            if !rt.on(Backend::Rust) {
                continue;
            }
            for h in rt.kernel.helpers() {
                assert!(
                    helpers.iter().any(|g| g == h),
                    "{f:?}: no runtime helper `{h}`"
                );
            }
        }
    }

    /// `has_duplicating_emission` counts exactly the node-backed functions
    /// of its 0.49 or-pattern, and every library function, as checked
    /// (W6d: the list became `domain_checked`).
    #[test]
    fn domain_checked_is_the_old_list() {
        use crate::base::func::{Family, Func::*, selected};
        let mut old: std::collections::HashSet<Func> = [
            Ln, Asin, Acos, Acosh, Atanh, Gamma, LogGamma, Digamma, Factorial, LambertW0,
        ]
        .into_iter()
        .collect();
        old.extend(selected(|f| f.family() == Family::Lib));
        assert_eq!(selected(domain_checked), old);
    }
}
