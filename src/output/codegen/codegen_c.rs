//! C99 code generation from symbolic expressions.
//!
//! `to_c_fn_with_options` emits a self-contained C99 translation unit
//! fragment: `#include <math.h>`, any `static inline` helper functions the
//! expression needs (Lambert W, digamma, Bessel functions, orthogonal
//! polynomials, integer sequences, the exponential, logarithmic, sine and
//! cosine integrals, erfi, the Fresnel integrals, …) and the function
//! itself, using `const double tN = …;` temporaries for common
//! subexpressions.  Which functions have a helper is the `rt` facet of the
//! function list (`base/func.rs`), shared with `compile()` and
//! `to_rust_fn()`.
//!
//! Functions available in `<math.h>` are used directly (`sin`, `exp`, `pow`,
//! `tgamma`, `lgamma`, `erf`, `erfc`, `fma`, `expm1`, `log1p`, …).  The
//! helpers mirror the algorithms of the shared Rust runtime (`numeric_rt`)
//! so that `compile()`, `to_rust_fn()` and `to_c_fn()` agree (the ports of
//! `Ei`, `li`, `Si`, `Ci`, `Shi`, `Chi`, `erfi` and the Fresnel integrals
//! statement for statement: bit for bit with the same `<math.h>` and no
//! contraction of `a*b + c` into a fused multiply-add — GCC's default on
//! x86-64; `-ffp-contract=fast` on an FMA target may move the last bits, and a
//! function in which equal products must cancel says so to clang: `UNFUSED`);
//! `min`/`max`
//! are the NaN-propagating `symplex_min`/`symplex_max` (`fmin` returns the
//! other operand of a NaN).  Constants whose formula would not evaluate to
//! their real value are folded to literals and non-real constants refused
//! (`fold_constants_for_emission` in `output/codegen.rs`).
//!
//! The emitter walks the expression with an explicit stack (no recursion).

use super::units::{Borders, Sides};
use super::{
    CodegenOptions, Precision, const_order, lambert_rt_helper, names, rt_kernel, temporaries,
};
use crate::base::arena::Arena;
use crate::base::errors::SymplexError;
use crate::base::func::{Backend, Func, Kernel};
use crate::base::node::{ExprId, ExprNode};
use crate::num::Integer;
use crate::output::cse::{CseMultiResult, cut_deep};
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

/// Generate a C99 function with default options (`double`, CSE on, FMA on).
pub(crate) fn to_c_fn(
    arena: &mut Arena,
    expr: ExprId,
    name: &str,
    args: &[&str],
) -> Result<String, SymplexError> {
    to_c_fn_with_options(arena, expr, name, args, &CodegenOptions::default())
}

/// Generate a C99 function with custom options.
///
/// Honoured options: `precision` (`double`/`float` and the `f`-suffixed
/// `<math.h>` family), `cse`, `inline` (`static inline`), `use_mul_add`
/// (`fma`), `checked_domain` (`assert` preconditions, `#include <assert.h>`),
/// `emit_runtime` (emit the helper definitions; disable when concatenating
/// several functions and emit [`c_runtime_source`] once instead).
pub(crate) fn to_c_fn_with_options(
    arena: &mut Arena,
    expr: ExprId,
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    let borders = Borders::of_options(args, 1, options);
    scalar_to_c_fn(arena, expr, name, args, options, &borders)
}

/// [`to_c_fn_with_options`] with the units of the arguments and the value.
pub(crate) fn scalar_to_c_fn(
    arena: &mut Arena,
    expr: ExprId,
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
    borders: &Borders,
) -> Result<String, SymplexError> {
    names::check_c("to_c_fn", name, args)?;
    let ty = c_type(options.precision);
    let Sides {
        params,
        results: values,
    } = borders.in_c(options)?;
    let folds = super::fold_constants_for_emission(arena, expr, "to_c_fn", options.precision)?;
    let expr = folds.expr;

    let (bindings, final_expr) = if options.cse {
        let r = if options.checked_domain {
            crate::output::cse::cse_unconditional(arena, expr, args)
        } else {
            crate::output::cse::cse_for_args(arena, expr, args)
        };
        (r.bindings, r.expr)
    } else {
        (Vec::new(), expr)
    };
    super::check_body(arena, &bindings, &[final_expr], "to_c_fn")?;
    // (clang takes 256 parentheses in one another.)
    let parts = CseMultiResult {
        bindings,
        exprs: vec![final_expr],
    };
    let cut = cut_deep(arena, parts, args, options.checked_domain);
    let bindings = cut.bindings;
    let final_expr = cut.exprs.first().copied().unwrap_or(expr);
    let (mut body, cse_slots) = c_bindings(arena, &bindings, args, &folds.values, options)?;
    let result = emit_expr(arena, final_expr, args, &cse_slots, &folds.values, options)?;
    body.push(format!("    return {};", strip_outer_parens(&result)));
    names::check_c_calls("to_c_fn", &body, args)?;
    let unit = values.first().map_or("", String::as_str);
    let head = format!("{ty} {name}({}){unit}", c_params(ty, args, &params));
    Ok(c_unit(&head, &body, cse_slots.unfused.get(), options))
}

/// Several formulas in one C function that stores them in its last argument,
/// `double out[n]`, with the units of the arguments and of each value.
pub(crate) fn several_to_c_fn(
    arena: &mut Arena,
    entries: &[ExprId],
    name: &str,
    args: &[&str],
    options: &CodegenOptions,
    borders: &Borders,
) -> Result<String, SymplexError> {
    names::check_c("to_c_fn", name, args)?;
    let ty = c_type(options.precision);
    let Sides {
        params,
        results: values,
    } = borders.in_c(options)?;
    let (entries, constants) = super::fold_each(arena, entries, "to_c_fn", options.precision)?;
    let folds: FxHashMap<ExprId, f64> = constants
        .into_iter()
        .map(|(k, value)| (arena.symbol(&format!("__cse_{k}")), value))
        .collect();
    let (bindings, entries) = if options.cse {
        let r =
            crate::output::cse::cse_multi_for_args(arena, &entries, args, options.checked_domain);
        (r.bindings, r.exprs)
    } else {
        (Vec::new(), entries)
    };
    super::check_body(arena, &bindings, &entries, "to_c_fn")?;
    let parts = CseMultiResult {
        bindings,
        exprs: entries,
    };
    let cut = cut_deep(arena, parts, args, options.checked_domain);
    let (bindings, entries) = (cut.bindings, cut.exprs);
    let (mut body, cse_slots) = c_bindings(arena, &bindings, args, &folds, options)?;
    let mut out = String::from("out");
    while args.contains(&out.as_str()) {
        out.push('_');
    }
    for (i, &entry) in entries.iter().enumerate() {
        let code = emit_expr(arena, entry, args, &cse_slots, &folds, options)?;
        body.push(format!("    {out}[{i}] = {};", strip_outer_parens(&code)));
    }
    names::check_c_calls("to_c_fn", &body, args)?;
    let mut given = c_params(ty, args, &params);
    if args.is_empty() {
        given.clear();
    } else {
        given.push_str(", ");
    }
    let units: Vec<&str> = values
        .iter()
        .map(|unit| unit.trim_start_matches(" /* ").trim_end_matches(" */"))
        .collect();
    let units = if units.iter().all(|unit| unit.is_empty()) {
        String::new()
    } else {
        format!(" /* {} */", units.join(", "))
    };
    let head = format!("void {name}({given}{ty} {out}[{}]{units})", entries.len());
    Ok(c_unit(&head, &body, cse_slots.unfused.get(), options))
}

/// The place of each temporary, and which hold a product.
#[derive(Default)]
struct CTemporaries {
    slots: FxHashMap<ExprId, usize>,
    products: rustc_hash::FxHashSet<ExprId>,
    /// Was a sum written that must not be fused?
    unfused: std::cell::Cell<bool>,
}

/// The lines `const double t0 = …;`, and the place of each temporary.
fn c_bindings(
    arena: &Arena,
    bindings: &[(ExprId, ExprId)],
    args: &[&str],
    folds: &FxHashMap<ExprId, f64>,
    options: &CodegenOptions,
) -> Result<(Vec<String>, CTemporaries), SymplexError> {
    let ty = c_type(options.precision);
    let mut cse_slots = CTemporaries::default();
    for (i, (name_id, value)) in bindings.iter().enumerate() {
        cse_slots.slots.insert(*name_id, i);
        if super::is_rounded_product(arena, *value) {
            cse_slots.products.insert(*name_id);
        }
    }
    let temp = temporaries(args);
    let mut body: Vec<String> = Vec::new();
    for (i, (_, value)) in bindings.iter().enumerate() {
        let code = emit_expr(arena, *value, args, &cse_slots, folds, options)?;
        body.push(format!(
            "    const {ty} {temp}{i} = {};",
            strip_outer_parens(&code)
        ));
    }
    Ok((body, cse_slots))
}

/// `double m /* kg */, double a /* m/s^2 */`
fn c_params(ty: &str, args: &[&str], units: &[String]) -> String {
    if args.is_empty() {
        return "void".to_string();
    }
    let all = args.iter().zip(units);
    all.map(|(arg, unit)| format!("{ty} {arg}{unit}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The first lines of a function with a sum that subtracts one product from
/// another ([`subtracts_products`](super::subtracts_products)).  A C compiler
/// may fuse `a*b - c*d` itself: clang does where the target has the
/// instruction (every 64-bit ARM), unless the function says this; GCC does in
/// its GNU modes, knows no such pragma and warns of it.
const UNFUSED: &str =
    "    /* Equal products must cancel (gcc on a target with fma: -ffp-contract=off). */
#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif
";

/// The function with its includes and the helpers that it uses; `unfused`
/// when its products must not be fused with its sums.
fn c_unit(head: &str, body: &[String], unfused: bool, options: &CodegenOptions) -> String {
    let storage = if options.inline { "static inline " } else { "" };
    let mut out = String::new();
    out.push_str("/* Generated by symplex. */\n#include <math.h>\n");
    if options.checked_domain {
        out.push_str("#include <assert.h>\n");
    }
    let body_text = body.join("\n");
    if options.emit_runtime {
        let used = used_c_helpers(&body_text);
        if !used.is_empty() {
            out.push('\n');
            out.push_str(&helper_source(&used));
        }
    }
    out.push('\n');
    out.push_str(&format!("{storage}{head} {{\n"));
    if unfused {
        out.push_str(UNFUSED);
    }
    out.push_str(&body_text);
    out.push_str("\n}\n");
    out
}

/// The complete helper library (every `static inline` helper), for files
/// that concatenate several generated functions with `emit_runtime = false`.
pub(crate) fn c_runtime_source() -> String {
    let all: BTreeSet<String> = C_HELPERS.iter().map(|h| h.name.to_string()).collect();
    let mut out = String::from("/* symplex C runtime. */\n#include <math.h>\n\n");
    out.push_str(&helper_source(&all));
    out
}

fn c_type(p: Precision) -> &'static str {
    match p {
        Precision::F64 => "double",
        Precision::F32 => "float",
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Iterative expression emitter
// ═══════════════════════════════════════════════════════════════════════════

/// Whether a node is being emitted as a numeric value or a C boolean.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Value,
    /// A `Mul([-1, …])` whose leading `-1` is rendered by the parent sum
    /// (as `a - …`); the product itself is emitted without the sign.
    ValueStripNeg,
    /// `b^n` of a factor `b^(-n)` below the line.
    Below,
    Bool,
}

/// What to do with a node's children once they have been emitted.
enum Plan {
    /// `f(a)` for a `<math.h>` function (with optional domain check).
    Unary(&'static str),
    /// `atan2(y, x)`; `true`: `atan2(y + 0.0, x)`.
    Atan2(bool),
    /// `(-a)`.
    Neg,
    /// Sum with per-child sign; `fma` children occupy two value slots.
    Add {
        signs: Vec<bool>,
        fma: Vec<bool>,
    },
    /// `expm1(inner) ± rest…`.
    ExpM1 {
        signs: Vec<bool>,
    },
    /// Product of `n_num` numerator factors over `n_den` denominator factors.
    Mul {
        n_num: usize,
        n_den: usize,
        neg: bool,
    },
    /// A `Mul` inside an FMA chain: pushes `first` and `rest` separately.
    FmaSplit {
        n_rest: usize,
    },
    PowInt(i64),
    /// `copysign(pow(fabs(b), e), b)`: an odd integer power whose exponent
    /// is not a double (|n| > 2⁵³).
    PowOdd(f64),
    PowF,
    /// `symplex_min`/`symplex_max` fold over `n` children.
    MinMax(&'static str, usize),
    /// Ternary chain over `n` (cond, value) pairs.
    Piecewise(usize),
    /// Relational `(a OP b)`.
    Rel(&'static str),
    /// `(a && b && …)` / `(a || b || …)`.
    AndOr(&'static str, usize),
    Not,
    /// Wrap a boolean child as `((c) ? 1.0 : 0.0)`.
    BoolToNum,
    /// Wrap a numeric child as `(v != 0.0)`.
    NumToBool,
    /// `symplex_NAME(a)`, `symplex_NAME(a, b)`, `symplex_NAME(order, a)`.
    RtUnary(&'static str),
    RtBinary(&'static str),
    RtOrdered(&'static str, i32),
}

struct Frame {
    id: ExprId,
    kind: Kind,
    plan: Option<Plan>,
}

struct CEmitter<'a> {
    arena: &'a Arena,
    args: &'a [&'a str],
    cse_slots: &'a CTemporaries,
    /// Folded constants: symbol → value.
    folds: &'a FxHashMap<ExprId, f64>,
    options: &'a CodegenOptions,
    suffix: &'static str,
    work: Vec<Frame>,
    values: Vec<String>,
}

fn emit_expr(
    arena: &Arena,
    root: ExprId,
    args: &[&str],
    cse_slots: &CTemporaries,
    folds: &FxHashMap<ExprId, f64>,
    options: &CodegenOptions,
) -> Result<String, SymplexError> {
    let mut em = CEmitter {
        arena,
        args,
        cse_slots,
        folds,
        options,
        suffix: match options.precision {
            Precision::F64 => "",
            Precision::F32 => "f",
        },
        work: Vec::new(),
        values: Vec::new(),
    };
    em.work.push(Frame {
        id: root,
        kind: Kind::Value,
        plan: None,
    });
    while let Some(frame) = em.work.pop() {
        match frame.plan {
            None => em.visit(frame.id, frame.kind)?,
            Some(plan) => em.combine(plan)?,
        }
    }
    em.values.pop().ok_or_else(|| {
        SymplexError::computation_failed("to_c_fn", "internal error: empty value stack")
    })
}

impl<'a> CEmitter<'a> {
    fn lit(&self, v: f64) -> String {
        format_c_float(v, self.suffix)
    }

    /// `<math.h>` function name for the configured precision.
    fn mf(&self, name: &str) -> String {
        format!("{name}{}", self.suffix)
    }

    fn pop_n(&mut self, n: usize) -> Vec<String> {
        let at = self.values.len().saturating_sub(n);
        self.values.split_off(at)
    }

    /// Schedule: after all `children` are emitted (left to right), run `plan`.
    fn schedule(&mut self, id: ExprId, plan: Plan, children: &[(ExprId, Kind)]) {
        self.work.push(Frame {
            id,
            kind: Kind::Value,
            plan: Some(plan),
        });
        for &(c, k) in children.iter().rev() {
            self.work.push(Frame {
                id: c,
                kind: k,
                plan: None,
            });
        }
    }

    fn unsupported(&self, what: &str) -> SymplexError {
        SymplexError::unsupported(format!("cannot generate C code for `{what}`"))
    }

    fn visit(&mut self, id: ExprId, kind: Kind) -> Result<(), SymplexError> {
        let arena = self.arena;
        let node = arena.node(id).clone();
        let is_bool_node = matches!(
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
        if kind == Kind::Bool && !is_bool_node {
            self.schedule(id, Plan::NumToBool, &[(id, Kind::Value)]);
            return Ok(());
        }
        if kind != Kind::Bool && is_bool_node {
            self.schedule(id, Plan::BoolToNum, &[(id, Kind::Bool)]);
            return Ok(());
        }
        let v = Kind::Value;
        if kind == Kind::Below
            && let (_, below) = super::quotient(arena, &[id])
            && let [(base, n)] = below[..]
        {
            self.schedule(id, Plan::PowInt(i64::from(n)), &[(base, v)]);
            return Ok(());
        }
        match node {
            ExprNode::Num(nid) => {
                // Correctly rounded (`n / d` was ∞/∞ = NaN for parts past
                // the range, and rounded twice past 2⁵³).
                let s = self.lit(super::rational_to_f64(arena.num(nid)));
                self.values.push(s);
            }
            ExprNode::Symbol(sid) => {
                if let Some(&slot) = self.cse_slots.slots.get(&id) {
                    self.values
                        .push(format!("{}{slot}", temporaries(self.args)));
                } else if let Some(&value) = self.folds.get(&id) {
                    let s = self.lit(value);
                    self.values.push(s);
                } else {
                    let name = arena.symbol_name(sid);
                    if self.args.contains(&name) {
                        self.values.push(name.to_string());
                    } else {
                        return Err(SymplexError::free_symbol(name.to_string()));
                    }
                }
            }
            ExprNode::Pi => {
                let s = self.lit(std::f64::consts::PI);
                self.values.push(s);
            }
            ExprNode::E => {
                let s = self.lit(std::f64::consts::E);
                self.values.push(s);
            }
            ExprNode::EulerGamma => {
                let s = self.lit(crate::output::codegen::numeric_rt::EULER_GAMMA_F64);
                self.values.push(s);
            }
            ExprNode::Catalan => {
                let s = self.lit(crate::output::codegen::numeric_rt::CATALAN_F64);
                self.values.push(s);
            }
            ExprNode::GoldenRatio => {
                let s = self.lit(crate::output::codegen::numeric_rt::GOLDEN_RATIO_F64);
                self.values.push(s);
            }
            ExprNode::PhysicalConstant(_, value_id) => self.work.push(Frame {
                id: value_id,
                kind: v,
                plan: None,
            }),
            ExprNode::Infinity => self.values.push("INFINITY".to_string()),
            ExprNode::NegInfinity => self.values.push("(-INFINITY)".to_string()),
            ExprNode::NaN | ExprNode::ComplexInfinity => self.values.push("NAN".to_string()),
            ExprNode::ImaginaryUnit => return Err(self.unsupported("ImaginaryUnit")),
            // Every value is real (NaN standing for one that is not): `re` is
            // the value, `im` is 0 — as in `compile()` (`real_root` of a
            // symbol not known to be real is a `Piecewise` on `im(x) = 0`).
            ExprNode::Re(x) => self.work.push(Frame {
                id: x,
                kind: v,
                plan: None,
            }),
            ExprNode::Im(x) => self.schedule(id, Plan::RtUnary("im"), &[(x, v)]),
            // Through the `rt` facet: the C port of the runtime helper, or
            // the refusal (the other complex-analysis nodes have no meaning
            // in a real-valued backend).
            ExprNode::Conjugate(_)
            | ExprNode::Arg(_)
            | ExprNode::Si(_)
            | ExprNode::Ci(_)
            | ExprNode::Ei(_)
            | ExprNode::Li(_)
            | ExprNode::Zeta(_)
            | ExprNode::Polygamma(_, _)
            | ExprNode::KroneckerDelta(_, _) => match arena.node(id).func(arena) {
                Some((f, args)) => self.visit_rt(id, f, &args)?,
                None => return Err(self.unsupported(&arena.display(id).to_string())),
            },

            ExprNode::Add(children) => {
                if children.is_empty() {
                    let s = self.lit(0.0);
                    self.values.push(s);
                    return Ok(());
                }
                // exp(x) - 1 → expm1(x)
                let exp_idx = children
                    .iter()
                    .position(|&c| matches!(arena.node(c), ExprNode::Exp(_)));
                let neg_one_idx = children.iter().position(|&c| is_const(arena, c, -1.0));
                if let (Some(ei), Some(ni)) = (exp_idx, neg_one_idx)
                    && ei != ni
                    && let ExprNode::Exp(inner) = arena.node(children[ei]).clone()
                {
                    let mut kids = vec![(inner, v)];
                    let mut signs = Vec::new();
                    for (i, &c) in children.iter().enumerate() {
                        if i != ei && i != ni {
                            let (neg, child) = split_sign(arena, c);
                            signs.push(neg);
                            kids.push(child);
                        }
                    }
                    self.schedule(id, Plan::ExpM1 { signs }, &kids);
                    return Ok(());
                }
                let mut kids: Vec<(ExprId, Kind)> = Vec::new();
                let mut signs = Vec::new();
                let mut fma = Vec::new();
                let is_product = |x| self.cse_slots.products.contains(&x);
                let unfused = super::subtracts_products(arena, &children, &is_product);
                if unfused {
                    self.cse_slots.unfused.set(true);
                }
                let fuse = self.options.use_mul_add && !unfused;
                for &c in children.iter() {
                    let (neg, child) = split_sign(arena, c);
                    let is_fma = fuse
                        && !neg
                        && matches!(arena.node(c), ExprNode::Mul(f) if f.len() >= 2)
                        && !is_neg_one_mul(arena, c)
                        && !super::is_quotient(arena, c);
                    signs.push(neg);
                    fma.push(is_fma);
                    kids.push(child);
                }
                // FMA only pays off when there is something to accumulate onto.
                let any_fma = fma.iter().filter(|&&b| b).count() >= 1 && children.len() >= 2;
                if !any_fma {
                    fma.iter_mut().for_each(|b| *b = false);
                }
                self.work.push(Frame {
                    id,
                    kind: v,
                    plan: Some(Plan::Add {
                        signs,
                        fma: fma.clone(),
                    }),
                });
                for (i, &(c, k)) in kids.iter().enumerate().rev() {
                    if fma[i] {
                        let n_rest = arena.node(c).children().len() - 1;
                        // Push the Mul node's factors directly: first, then the rest.
                        let factors: Vec<ExprId> = arena.node(c).children().to_vec();
                        self.work.push(Frame {
                            id: c,
                            kind: v,
                            plan: Some(Plan::FmaSplit { n_rest }),
                        });
                        for &f in factors.iter().rev() {
                            self.work.push(Frame {
                                id: f,
                                kind: v,
                                plan: None,
                            });
                        }
                    } else {
                        self.work.push(Frame {
                            id: c,
                            kind: k,
                            plan: None,
                        });
                    }
                }
            }
            ExprNode::Mul(children) => {
                if children.is_empty() {
                    let s = self.lit(1.0);
                    self.values.push(s);
                    return Ok(());
                }
                let mut num: Vec<(ExprId, Kind)> = Vec::new();
                let mut den: Vec<(ExprId, Kind)> = Vec::new();
                let mut neg = false;
                for (i, &c) in children.iter().enumerate() {
                    if i == 0 && is_const(arena, c, -1.0) && children.len() > 1 {
                        neg = kind != Kind::ValueStripNeg;
                        continue;
                    }
                    if !super::quotient(arena, &[c]).1.is_empty() {
                        den.push((c, Kind::Below));
                        continue;
                    }
                    num.push((c, v));
                }
                let mut kids = num.clone();
                kids.extend(den.iter().copied());
                self.schedule(
                    id,
                    Plan::Mul {
                        n_num: num.len(),
                        n_den: den.len(),
                        neg,
                    },
                    &kids,
                );
            }
            ExprNode::Pow(base, exp) => {
                if let Some(r) = arena.as_num(exp) {
                    if let Some(e) = super::odd_integer_beyond_f64(r) {
                        // The exponent rounds to an even double: keep the
                        // sign of the odd power.
                        self.schedule(id, Plan::PowOdd(e), &[(base, v)]);
                        return Ok(());
                    }
                    if r.is_integer()
                        && let Some(n) = r.numer().to_i64()
                    {
                        self.schedule(id, Plan::PowInt(n), &[(base, v)]);
                        return Ok(());
                    }
                    let one = Integer::from(1);
                    let two = Integer::from(2);
                    if *r.numer() == one && *r.denom() == two {
                        self.schedule(id, Plan::Unary("sqrt"), &[(base, v)]);
                        return Ok(());
                    }
                    // The principal cube root: NaN for a negative base, as
                    // `compile()` (C's `cbrt` is the real root).
                    if *r.numer() == one && *r.denom() == 3 {
                        self.schedule(id, Plan::RtUnary("cbrt"), &[(base, v)]);
                        return Ok(());
                    }
                }
                // Any other exponent is `pow`, NaN for a negative base and a
                // non-integer exponent: the principal power is not real.
                // (Before 0.30 an odd denominator was the real root,
                // `copysign(pow(fabs(b), e), b)`; that is `real_root`.)
                self.schedule(id, Plan::PowF, &[(base, v), (exp, v)]);
            }
            ExprNode::Neg(x) => self.schedule(id, Plan::Neg, &[(x, v)]),
            ExprNode::Floor(x) => self.schedule(id, Plan::Unary("floor"), &[(x, v)]),
            ExprNode::Ceiling(x) => self.schedule(id, Plan::Unary("ceil"), &[(x, v)]),
            ExprNode::Sin(x) => self.schedule(id, Plan::Unary("sin"), &[(x, v)]),
            ExprNode::Cos(x) => self.schedule(id, Plan::Unary("cos"), &[(x, v)]),
            ExprNode::Tan(x) => self.schedule(id, Plan::Unary("tan"), &[(x, v)]),
            ExprNode::Exp(x) => self.schedule(id, Plan::Unary("exp"), &[(x, v)]),
            ExprNode::Ln(x) => {
                if let ExprNode::Add(ch) = arena.node(x)
                    && ch.len() == 2
                {
                    if is_const(arena, ch[0], 1.0) {
                        self.schedule(id, Plan::Unary("log1p"), &[(ch[1], v)]);
                        return Ok(());
                    }
                    if is_const(arena, ch[1], 1.0) {
                        self.schedule(id, Plan::Unary("log1p"), &[(ch[0], v)]);
                        return Ok(());
                    }
                }
                // ln|Γ(u)| is `lgamma(u)`, which does not overflow.
                if let Some(u) = super::abs_gamma_arg(arena, x) {
                    self.schedule(id, Plan::Unary("lgamma"), &[(u, v)]);
                    return Ok(());
                }
                self.schedule(id, Plan::Unary("log"), &[(x, v)]);
            }
            ExprNode::Abs(x) => self.schedule(id, Plan::Unary("fabs"), &[(x, v)]),
            ExprNode::Asin(x) => self.schedule(id, Plan::Unary("asin"), &[(x, v)]),
            ExprNode::Acos(x) => self.schedule(id, Plan::Unary("acos"), &[(x, v)]),
            ExprNode::Atan(x) => self.schedule(id, Plan::Unary("atan"), &[(x, v)]),
            ExprNode::Atan2(y, x) => {
                let plan = Plan::Atan2(super::may_be_negative_zero(arena, y));
                self.schedule(id, plan, &[(y, v), (x, v)]);
            }
            ExprNode::Sinh(x) => self.schedule(id, Plan::Unary("sinh"), &[(x, v)]),
            ExprNode::Cosh(x) => self.schedule(id, Plan::Unary("cosh"), &[(x, v)]),
            ExprNode::Tanh(x) => self.schedule(id, Plan::Unary("tanh"), &[(x, v)]),
            ExprNode::Asinh(x) => self.schedule(id, Plan::Unary("asinh"), &[(x, v)]),
            ExprNode::Acosh(x) => self.schedule(id, Plan::Unary("acosh"), &[(x, v)]),
            ExprNode::Atanh(x) => self.schedule(id, Plan::Unary("atanh"), &[(x, v)]),
            ExprNode::Sign(x) => self.schedule(id, Plan::RtUnary("sign"), &[(x, v)]),
            ExprNode::Heaviside(x) => self.schedule(id, Plan::RtUnary("heaviside"), &[(x, v)]),
            // 0 off the origin, NaN at it (and for NaN), as in `compile()`;
            // the `δ` of a constant is 0 (`fold_constants_for_emission`
            // refuses `δ(0)`).
            ExprNode::DiracDelta(x) if super::delta_of_constant(arena, x) => {
                let s = self.lit(0.0);
                self.values.push(s);
            }
            ExprNode::DiracDelta(x) => {
                self.schedule(id, Plan::RtUnary("dirac_delta"), &[(x, v)]);
            }
            ExprNode::Min(ch) => {
                if ch.is_empty() {
                    self.values.push("INFINITY".to_string());
                    return Ok(());
                }
                let kids: Vec<(ExprId, Kind)> = ch.iter().map(|&c| (c, v)).collect();
                self.schedule(id, Plan::MinMax("min", kids.len()), &kids);
            }
            ExprNode::Max(ch) => {
                if ch.is_empty() {
                    self.values.push("(-INFINITY)".to_string());
                    return Ok(());
                }
                let kids: Vec<(ExprId, Kind)> = ch.iter().map(|&c| (c, v)).collect();
                self.schedule(id, Plan::MinMax("max", kids.len()), &kids);
            }
            ExprNode::Gamma(x) => self.schedule(id, Plan::Unary("tgamma"), &[(x, v)]),
            // SymPy's `loggamma`: NaN for a negative non-integer argument
            // (C's `lgamma` is `ln|Γ|` there).
            ExprNode::LogGamma(x) => self.schedule(id, Plan::RtUnary("loggamma"), &[(x, v)]),
            ExprNode::Erf(x) => self.schedule(id, Plan::Unary("erf"), &[(x, v)]),
            ExprNode::Erfc(x) => self.schedule(id, Plan::Unary("erfc"), &[(x, v)]),
            ExprNode::Digamma(x) => self.schedule(id, Plan::RtUnary("digamma"), &[(x, v)]),
            ExprNode::LambertW(x) => self.schedule(id, Plan::RtUnary("lambert_w0"), &[(x, v)]),
            ExprNode::Factorial(x) => self.schedule(id, Plan::RtUnary("factorial"), &[(x, v)]),
            ExprNode::Beta(a, b) => self.schedule(id, Plan::RtBinary("beta"), &[(a, v), (b, v)]),
            ExprNode::Binomial(n, k) => {
                self.schedule(id, Plan::RtBinary("binomial"), &[(n, v), (k, v)])
            }
            ExprNode::Piecewise(branches) => {
                if branches.is_empty() {
                    self.values.push("NAN".to_string());
                    return Ok(());
                }
                let mut kids = Vec::with_capacity(branches.len() * 2);
                for &(val, cond) in branches.iter() {
                    kids.push((cond, Kind::Bool));
                    kids.push((val, v));
                }
                self.schedule(id, Plan::Piecewise(branches.len()), &kids);
            }
            ExprNode::BoolTrue => self.values.push("1".to_string()),
            ExprNode::BoolFalse => self.values.push("0".to_string()),
            ExprNode::Gt(a, b) => self.schedule(id, Plan::Rel(">"), &[(a, v), (b, v)]),
            ExprNode::Ge(a, b) => self.schedule(id, Plan::Rel(">="), &[(a, v), (b, v)]),
            ExprNode::Eq_(a, b) => self.schedule(id, Plan::Rel("=="), &[(a, v), (b, v)]),
            ExprNode::Ne(a, b) => self.schedule(id, Plan::Rel("!="), &[(a, v), (b, v)]),
            ExprNode::And(ch) => {
                if ch.is_empty() {
                    self.values.push("1".to_string());
                    return Ok(());
                }
                let kids: Vec<(ExprId, Kind)> = ch.iter().map(|&c| (c, Kind::Bool)).collect();
                self.schedule(id, Plan::AndOr("&&", kids.len()), &kids);
            }
            ExprNode::Or(ch) => {
                if ch.is_empty() {
                    self.values.push("0".to_string());
                    return Ok(());
                }
                let kids: Vec<(ExprId, Kind)> = ch.iter().map(|&c| (c, Kind::Bool)).collect();
                self.schedule(id, Plan::AndOr("||", kids.len()), &kids);
            }
            ExprNode::Not(x) => self.schedule(id, Plan::Not, &[(x, Kind::Bool)]),
            ExprNode::Lib(f, apply_args) => self.visit_rt(id, Func::from(f), &apply_args)?,
            ExprNode::Internal(f, apply_args) => self.visit_rt(id, Func::from(f), &apply_args)?,
            ExprNode::Apply(sid, _) => {
                return Err(SymplexError::unsupported(format!(
                    "cannot generate C code for user-defined Apply node `{}`",
                    arena.symbol_name(sid)
                )));
            }
            ExprNode::Derivative(_, _) => return Err(self.unsupported("Derivative")),
            ExprNode::Integral(_, _) => return Err(self.unsupported("Integral")),
            ExprNode::DefiniteIntegral(_, _, _, _) => {
                return Err(self.unsupported("DefiniteIntegral"));
            }
            ExprNode::Sum(_, _, _, _) => return Err(self.unsupported("Sum")),
            ExprNode::Product_(_, _, _, _) => return Err(self.unsupported("Product")),
            ExprNode::Limit(_, _, _) => return Err(self.unsupported("Limit")),
            ExprNode::Series(_, _, _, _) => return Err(self.unsupported("Series")),
            ExprNode::LaplaceTransform(_, _, _) => {
                return Err(self.unsupported("LaplaceTransform"));
            }
            ExprNode::InverseLaplaceTransform(_, _, _) => {
                return Err(self.unsupported("InverseLaplaceTransform"));
            }
            ExprNode::Residue(_, _, _) => return Err(self.unsupported("Residue")),
            ExprNode::RootOf(_, _, _) => return Err(self.unsupported("RootOf")),
            ExprNode::RootSum(_, _, _) => return Err(self.unsupported("RootSum")),
            ExprNode::DSolve(_, _, _) => return Err(self.unsupported("DSolve")),
            ExprNode::ConditionSet(_, _) => return Err(self.unsupported("ConditionSet")),
            ExprNode::Subs(_, _, _) => return Err(self.unsupported("Subs")),
            ExprNode::EmptySet
            | ExprNode::UniversalSet
            | ExprNode::Interval(_, _, _)
            | ExprNode::FiniteSet(_)
            | ExprNode::SetUnion(_)
            | ExprNode::SetIntersection(_)
            | ExprNode::SetComplement(_, _)
            | ExprNode::ImageSet(_, _) => return Err(self.unsupported("set expression")),
        }
        Ok(())
    }

    /// Functions through the C helper library, which ports the shared Rust
    /// runtime helper for helper (the `rt` facet, see [`rt_kernel`]): the
    /// library functions and the node-backed functions the facet names a
    /// helper for.
    fn visit_rt(&mut self, id: ExprId, f: Func, args: &[ExprId]) -> Result<(), SymplexError> {
        let fname = f.spec().name;
        let v = Kind::Value;
        let arity_err = |n: usize| {
            SymplexError::unsupported(format!(
                "cannot generate C code for `{fname}` with {} argument(s) (expected {n})",
                args.len()
            ))
        };
        match rt_kernel(f, Backend::C, "cannot generate C code for")? {
            Kernel::Branches(_) => {
                let helper = lambert_rt_helper(self.arena, args)?;
                self.schedule(id, Plan::RtUnary(helper), &[(args[0], v)]);
            }
            Kernel::Ordered(helper) => {
                let [order, x] = args else {
                    return Err(arity_err(2));
                };
                let order = const_order(self.arena, *order, fname)?;
                self.schedule(id, Plan::RtOrdered(helper, order), &[(*x, v)]);
            }
            Kernel::Unary(helper) => {
                let [x] = args else {
                    return Err(arity_err(1));
                };
                self.schedule(id, Plan::RtUnary(helper), &[(*x, v)]);
            }
            Kernel::Binary(helper) => {
                let [a, b] = args else {
                    return Err(arity_err(2));
                };
                self.schedule(id, Plan::RtBinary(helper), &[(*a, v), (*b, v)]);
            }
            // `rt_kernel` returns helper kernels only.
            Kernel::Own | Kernel::None => return Err(self.unsupported(fname)),
        }
        Ok(())
    }

    /// Domain precondition (C boolean expression) for a `<math.h>` function.
    fn domain_condition(&self, func: &str, a: &str) -> Option<String> {
        let z = self.lit(0.0);
        let one = self.lit(1.0);
        Some(match func {
            "log" => format!("{a} > {z}"),
            "sqrt" => format!("{a} >= {z}"),
            "asin" | "acos" => format!("{}({a}) <= {one}", self.mf("fabs")),
            "acosh" => format!("{a} >= {one}"),
            "atanh" => format!("{}({a}) < {one}", self.mf("fabs")),
            "log1p" => format!("{a} > -{one}"),
            "tgamma" | "lgamma" => format!("!({a} <= {z} && {}({a}) == {a})", self.mf("floor")),
            _ => return None,
        })
    }

    fn with_domain_check(&self, call: String, func: &str, a: &str) -> String {
        if !self.options.checked_domain {
            return call;
        }
        match self.domain_condition(func, a) {
            Some(cond) => format!("(assert({cond}), {call})"),
            None => call,
        }
    }

    /// `symplex_NAME(args)` with float casts for `float` precision.
    fn rt_call(&self, helper: &str, order: Option<i32>, args: &[String]) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(n) = order {
            parts.push(format!("{n}"));
        }
        match self.options.precision {
            Precision::F64 => {
                parts.extend(args.iter().cloned());
                format!("symplex_{helper}({})", parts.join(", "))
            }
            Precision::F32 => {
                parts.extend(args.iter().map(|a| format!("(double){a}")));
                format!("(float)symplex_{helper}({})", parts.join(", "))
            }
        }
    }

    fn combine(&mut self, plan: Plan) -> Result<(), SymplexError> {
        let out = match plan {
            Plan::Unary(f) => {
                let a = self.pop_n(1).remove(0);
                let call = format!("{}({a})", self.mf(f));
                self.with_domain_check(call, f, &a)
            }
            Plan::Atan2(add_zero) => {
                let yx = self.pop_n(2);
                let zero = if add_zero {
                    format!(" + {}", self.lit(0.0))
                } else {
                    String::new()
                };
                format!("{}({}{zero}, {})", self.mf("atan2"), yx[0], yx[1])
            }
            Plan::Neg => {
                let a = self.pop_n(1).remove(0);
                format!("(-{a})")
            }
            Plan::Add { signs, fma } => {
                let slots: usize = fma.iter().map(|&b| if b { 2 } else { 1 }).sum();
                let vals = self.pop_n(slots);
                let mut parts: Vec<String> = Vec::new(); // (sign-prefixed terms)
                let mut fma_terms: Vec<(String, String)> = Vec::new();
                let mut vi = 0;
                for (i, &neg) in signs.iter().enumerate() {
                    if fma[i] {
                        fma_terms.push((vals[vi].clone(), vals[vi + 1].clone()));
                        vi += 2;
                    } else {
                        parts.push(if neg {
                            format!("-{}", vals[vi])
                        } else {
                            vals[vi].clone()
                        });
                        vi += 1;
                    }
                }
                let mut acc = if parts.is_empty() {
                    // All terms are products: start from the first product.
                    let (a, b) = fma_terms.remove(0);
                    format!("({a} * {b})")
                } else if parts.len() == 1 {
                    parts.remove(0)
                } else {
                    join_terms(&parts)
                };
                for (a, b) in fma_terms {
                    acc = format!("{}({a}, {b}, {acc})", self.mf("fma"));
                }
                acc
            }
            Plan::ExpM1 { signs } => {
                let vals = self.pop_n(signs.len() + 1);
                let mut parts = vec![format!("{}({})", self.mf("expm1"), vals[0])];
                for (i, &neg) in signs.iter().enumerate() {
                    parts.push(if neg {
                        format!("-{}", vals[i + 1])
                    } else {
                        vals[i + 1].clone()
                    });
                }
                if parts.len() == 1 {
                    parts.remove(0)
                } else {
                    join_terms(&parts)
                }
            }
            Plan::Mul { n_num, n_den, neg } => {
                let vals = self.pop_n(n_num + n_den);
                let num = if n_num == 0 {
                    self.lit(1.0)
                } else if n_num == 1 {
                    vals[0].clone()
                } else {
                    format!("({})", vals[..n_num].join(" * "))
                };
                // One division after the other, as `compile()`: a product of the
                // denominators may leave the range.
                let body = if n_den == 0 {
                    num
                } else {
                    format!("({num} / {})", vals[n_num..].join(" / "))
                };
                if neg { format!("(-{body})") } else { body }
            }
            Plan::FmaSplit { n_rest } => {
                let vals = self.pop_n(n_rest + 1);
                let first = vals[0].clone();
                let rest = if n_rest == 1 {
                    vals[1].clone()
                } else {
                    format!("({})", vals[1..].join(" * "))
                };
                self.values.push(first);
                rest
            }
            Plan::PowInt(n) => {
                let b = self.pop_n(1).remove(0);
                let simple = is_simple_operand(&b);
                match n {
                    0 => self.lit(1.0),
                    1 => b,
                    -1 => format!("({} / {b})", self.lit(1.0)),
                    2..=4 if simple => {
                        let reps: Vec<&str> = (0..n).map(|_| b.as_str()).collect();
                        format!("({})", reps.join(" * "))
                    }
                    -4..=-2 if simple => {
                        let reps: Vec<&str> = (n..0).map(|_| b.as_str()).collect();
                        format!("({} / ({}))", self.lit(1.0), reps.join(" * "))
                    }
                    _ => format!("{}({b}, {})", self.mf("pow"), self.lit(n as f64)),
                }
            }

            Plan::PowOdd(e) => {
                // |b|^e with the sign of b (the operand is named twice; a
                // nested huge odd power is the only way to repeat it).
                let b = self.pop_n(1).remove(0);
                let e = self.lit(e);
                format!(
                    "{}({}({}({b}), {e}), {b})",
                    self.mf("copysign"),
                    self.mf("pow"),
                    self.mf("fabs")
                )
            }
            Plan::PowF => {
                let be = self.pop_n(2);
                format!("{}({}, {})", self.mf("pow"), be[0], be[1])
            }
            // `symplex_min`/`symplex_max` propagate NaN like `compile()`
            // (`fmin`/`fmax` return the other operand).
            Plan::MinMax(f, n) => {
                let vals = self.pop_n(n);
                let mut acc = vals[0].clone();
                for v in &vals[1..] {
                    acc = self.rt_call(f, None, &[acc, v.clone()]);
                }
                acc
            }
            Plan::Piecewise(n) => {
                let vals = self.pop_n(2 * n);
                let mut acc = "NAN".to_string();
                for i in (0..n).rev() {
                    acc = format!("({} ? {} : {acc})", vals[2 * i], vals[2 * i + 1]);
                }
                acc
            }
            Plan::Rel(op) => {
                let ab = self.pop_n(2);
                format!("({} {op} {})", ab[0], ab[1])
            }
            Plan::AndOr(op, n) => {
                let vals = self.pop_n(n);
                format!("({})", vals.join(&format!(" {op} ")))
            }
            Plan::Not => {
                let a = self.pop_n(1).remove(0);
                format!("(!{a})")
            }
            Plan::BoolToNum => {
                let c = self.pop_n(1).remove(0);
                format!("({c} ? {} : {})", self.lit(1.0), self.lit(0.0))
            }
            Plan::NumToBool => {
                let a = self.pop_n(1).remove(0);
                format!("({a} != {})", self.lit(0.0))
            }
            Plan::RtUnary(h) => {
                let a = self.pop_n(1).remove(0);
                let call = self.rt_call(h, None, std::slice::from_ref(&a));
                if self.options.checked_domain && h == "lambert_w0" {
                    format!("(assert({a} >= -0.36787944117144233), {call})")
                } else if self.options.checked_domain && h == "lambert_wm1" {
                    format!("(assert({a} >= -0.36787944117144233 && {a} < 0.0), {call})")
                } else {
                    call
                }
            }
            Plan::RtBinary(h) => {
                let ab = self.pop_n(2);
                self.rt_call(h, None, &ab)
            }
            Plan::RtOrdered(h, n) => {
                let a = self.pop_n(1).remove(0);
                let call = self.rt_call(h, Some(n), std::slice::from_ref(&a));
                if self.options.checked_domain && (h == "bessel_y" || h == "bessel_k") {
                    format!("(assert({a} > {}), {call})", self.lit(0.0))
                } else {
                    call
                }
            }
        };
        self.values.push(out);
        Ok(())
    }
}

/// Join sign-prefixed terms into `(a - b + c)`.
fn join_terms(parts: &[String]) -> String {
    let mut s = String::from("(");
    for (i, p) in parts.iter().enumerate() {
        if i == 0 {
            s.push_str(p);
        } else if let Some(rest) = p.strip_prefix('-') {
            s.push_str(" - ");
            s.push_str(rest);
        } else {
            s.push_str(" + ");
            s.push_str(p);
        }
    }
    s.push(')');
    s
}

/// For an `Add` child, detect a leading negation and return the operand to
/// emit: `Neg(inner)` → `inner`, `Mul([-1, …])` → the product without its sign.
fn split_sign(arena: &Arena, c: ExprId) -> (bool, (ExprId, Kind)) {
    if let ExprNode::Neg(inner) = arena.node(c) {
        return (true, (*inner, Kind::Value));
    }
    if is_neg_one_mul(arena, c) {
        return (true, (c, Kind::ValueStripNeg));
    }
    (false, (c, Kind::Value))
}

fn is_neg_one_mul(arena: &Arena, id: ExprId) -> bool {
    if let ExprNode::Mul(children) = arena.node(id)
        && let Some(&first) = children.first()
    {
        return children.len() > 1 && is_const(arena, first, -1.0);
    }
    false
}

/// `id` is exactly the integer `value` (±1): a rational that only rounds
/// to it (`−1 − 10⁻²⁰`) is not, or `exp(x) − 1 − 10⁻²⁰` would become
/// `expm1(x)` and `x^(−1 − 10⁻²⁰)` the real `1/x` of a negative `x`.
fn is_const(arena: &Arena, id: ExprId, value: f64) -> bool {
    if let Some(r) = arena.as_num(id) {
        return r.is_integer() && r.numer().to_f64() == (value);
    }
    if value < 0.0
        && let ExprNode::Neg(inner) = arena.node(id)
    {
        return is_const(arena, *inner, -value);
    }
    false
}

/// True for identifiers and numeric literals (safe to repeat textually).
fn is_simple_operand(code: &str) -> bool {
    !code.is_empty()
        && code
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '.' || c == '-' || c == '+')
        && !code.contains('(')
}

/// Format a float as a C literal: always contains `.` or `e`; `f` suffix for `float`.
fn format_c_float(v: f64, suffix: &str) -> String {
    if v.is_nan() {
        return "NAN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 {
            "INFINITY".to_string()
        } else {
            "(-INFINITY)".to_string()
        };
    }
    let mut s = format!("{v:?}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    if v < 0.0 {
        format!("({s}{suffix})")
    } else {
        format!("{s}{suffix}")
    }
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
            // `const double t0 = assert(x > 0.0), log(x);` declares `log`.
            ',' if depth == 0 => return s,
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
// C helper library
// ═══════════════════════════════════════════════════════════════════════════

struct CHelper {
    name: &'static str,
    deps: &'static [&'static str],
    src: &'static str,
}

/// Collect `symplex_NAME(` references in emitted code.
fn used_c_helpers(code: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = code;
    while let Some(pos) = rest.find("symplex_") {
        let after = &rest[pos + "symplex_".len()..];
        let ident: String = after
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if !ident.is_empty() && after[ident.len()..].starts_with('(') {
            out.insert(ident);
        }
        rest = after;
    }
    out
}

/// Emit helper definitions for `names` plus transitive dependencies, in the
/// canonical (dependency-respecting) order of [`C_HELPERS`].
fn helper_source(names: &BTreeSet<String>) -> String {
    let mut needed: BTreeSet<&str> = BTreeSet::new();
    let mut stack: Vec<&str> = names.iter().map(String::as_str).collect();
    while let Some(n) = stack.pop() {
        if let Some(h) = C_HELPERS.iter().find(|h| h.name == n)
            && needed.insert(h.name)
        {
            stack.extend(h.deps.iter().copied());
        }
    }
    let mut out = String::new();
    for h in C_HELPERS {
        if needed.contains(h.name) {
            out.push_str(h.src.trim_matches('\n'));
            out.push_str("\n\n");
        }
    }
    out
}

const C_HELPERS: &[CHelper] = &[
    CHelper {
        name: "util",
        deps: &[],
        src: r#"
static inline int symplex_is_int(double x) { return isfinite(x) && x == floor(x); }
static inline int symplex_is_even(double n) { double h = n * 0.5; return h == floor(h); }
static inline double symplex_sin_pi(double x) {
    double n = floor(x + 0.5); double r = x - n; double s = sin(3.141592653589793 * r);
    return symplex_is_even(n) ? s : -s;
}
static inline double symplex_cos_pi(double x) {
    double n = floor(x + 0.5); double r = x - n; double c = cos(3.141592653589793 * r);
    return symplex_is_even(n) ? c : -c;
}
static inline double symplex_gamma_sign(double x) { return (x > 0.0 || symplex_is_even(floor(x))) ? 1.0 : -1.0; }
static inline int symplex_is_gamma_pole(double x) { return x <= 0.0 && symplex_is_int(x); }
/* (a + b) - s exactly (TwoSum), and psi(x) as far as a correction of one rounding needs it. */
static inline double symplex_sum_error(double a, double b, double s) { double bb = s - a; return (a - (s - bb)) + (b - bb); }
static inline double symplex_psi_about(double x) { return log(x) - 0.5 / x; }
/* Gamma(x + 1) at the exact sum. */
static inline double symplex_gamma_above(double x) {
    double s = x + 1.0, v = tgamma(s);
    return (s > 1.0 && s < 171.7 && isfinite(v)) ? v * (1.0 + symplex_sum_error(x, 1.0, s) * symplex_psi_about(s)) : v;
}
"#,
    },
    CHelper {
        name: "sign",
        deps: &[],
        src: r#"
static inline double symplex_sign(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : (x == 0.0 ? 0.0 : x)); }
"#,
    },
    CHelper {
        name: "min",
        deps: &[],
        src: r#"
static inline double symplex_min(double a, double b) { return (a <= b || isnan(a)) ? a : b; }
"#,
    },
    CHelper {
        name: "max",
        deps: &[],
        src: r#"
static inline double symplex_max(double a, double b) { return (a >= b || isnan(a)) ? a : b; }
"#,
    },
    CHelper {
        name: "heaviside",
        deps: &[],
        src: r#"
static inline double symplex_heaviside(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? 0.0 : (x == 0.0 ? 0.5 : x)); }
"#,
    },
    CHelper {
        name: "dirac_delta",
        deps: &[],
        src: r#"
/* DiracDelta pointwise: 0 off the origin, no value (NaN) at it and for NaN. */
static inline double symplex_dirac_delta(double x) { return fabs(x) > 0.0 ? 0.0 : NAN; }
"#,
    },
    CHelper {
        name: "factorial",
        deps: &["util"],
        src: r#"
static inline double symplex_factorial(double x) {
    double acc = 1.0;
    if (!(x >= 0.0 && x <= 170.0 && x == floor(x))) return symplex_gamma_above(x);
    for (double k = 2.0; k <= x; k += 1.0) acc *= k;
    return acc;
}
"#,
    },
    CHelper {
        name: "im",
        deps: &[],
        src: r#"
/* The imaginary part of a real value: 0 (NaN for NaN). */
static inline double symplex_im(double x) { return isnan(x) ? NAN : 0.0; }
"#,
    },
    CHelper {
        name: "cbrt",
        deps: &[],
        src: r#"
/* The principal cube root x^(1/3): not real (NaN) for x < 0, where C's cbrt is the real root. */
static inline double symplex_cbrt(double x) { return x < 0.0 ? NAN : cbrt(x); }
"#,
    },
    CHelper {
        name: "loggamma",
        deps: &["util"],
        src: r#"
/* SymPy's loggamma on the real line: lgamma for x > 0, +inf at the poles, NaN for other x < 0
   (the value ln|Gamma(x)| - i*pi*ceil(-x) is not real). */
static inline double symplex_loggamma(double x) { return (x > 0.0 || symplex_is_gamma_pole(x)) ? lgamma(x) : NAN; }
"#,
    },
    CHelper {
        name: "digamma",
        deps: &["util"],
        src: r#"
/* Digamma: reflection for x < 0, recurrence to x >= 10, asymptotic series through x^-14. */
static inline double symplex_digamma(double x) {
    if (isnan(x) || x == -INFINITY) return NAN;
    if (x == INFINITY) return INFINITY;
    if (symplex_is_gamma_pole(x)) return NAN;
    double result = 0.0;
    if (x < 0.0) { result -= 3.141592653589793 * symplex_cos_pi(x) / symplex_sin_pi(x); x = 1.0 - x; }
    while (x < 10.0) { result -= 1.0 / x; x += 1.0; }
    double inv = 1.0 / x, inv2 = inv * inv;
    double series = inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 * (1.0/252.0 - inv2 * (1.0/240.0
        - inv2 * (1.0/132.0 - inv2 * (691.0/32760.0 - inv2 * (1.0/12.0)))))));
    return result + log(x) - 0.5 * inv - series;
}
"#,
    },
    CHelper {
        name: "lambert_w0",
        deps: &[],
        src: r#"
/* Principal branch of the Lambert W function (branch-point series + Halley). */
static inline double symplex_lambert_w0(double x) {
    const double neg_inv_e = -0.36787944117144233;
    if (isnan(x) || x < neg_inv_e) return NAN;
    if (x == INFINITY) return INFINITY;
    if (x == 0.0) return x;
    if (x == neg_inv_e) return -1.0;
    double w;
    if (x < -0.25) {
        double p = sqrt(2.0 * (2.718281828459045 * x + 1.0));
        w = -1.0 + p * (1.0 - p * (1.0/3.0 - p * (11.0/72.0 - p * (43.0/540.0 - p * (769.0/17280.0
            - p * (221.0/8505.0 - p * (680863.0/43545600.0 - p * (1963.0/204120.0))))))));
        if (p < 0.02) return w;
    } else if (x < 2.718281828459045) {
        w = log(1.0 + x);
    } else {
        double l1 = log(x), l2 = log(l1);
        w = l1 - l2 + l2 / l1;
    }
    for (int iter = 0; iter < 40; iter++) {
        double ew = exp(w), f = w * ew - x, wp1 = w + 1.0;
        double denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        double dw = f / denom;
        w -= dw;
        if (fabs(dw) <= 2.0 * 2.220446049250313e-16 * (fabs(w) + 1e-300)) break;
    }
    return w;
}
"#,
    },
    CHelper {
        name: "lambert_wm1",
        deps: &[],
        src: r#"
/* Lower real branch W_{-1} of the Lambert W function, -1/e <= x < 0, mirroring
   numeric_rt::lambert_wm1 (branch-point series / ln(-x) asymptotics + Halley). */
static inline double symplex_lambert_wm1(double x) {
    const double neg_inv_e = -0.36787944117144233;
    if (isnan(x) || x < neg_inv_e || x > 0.0) return NAN;
    if (x == 0.0) return -INFINITY;
    if (x == neg_inv_e) return -1.0;
    double w;
    if (x < -0.25) {
        double p = -sqrt(2.0 * (2.718281828459045 * x + 1.0));
        w = -1.0 + p * (1.0 - p * (1.0/3.0 - p * (11.0/72.0 - p * (43.0/540.0 - p * (769.0/17280.0
            - p * (221.0/8505.0 - p * (680863.0/43545600.0 - p * (1963.0/204120.0))))))));
        if (p > -0.02) return w;
    } else {
        double l1 = log(-x), l2 = log(-l1);
        w = l1 - l2 + l2 / l1;
    }
    for (int iter = 0; iter < 40; iter++) {
        double ew = exp(w), f = w * ew - x, wp1 = w + 1.0;
        double denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        double dw = f / denom;
        w -= dw;
        if (fabs(dw) <= 2.0 * 2.220446049250313e-16 * fabs(w)) break;
    }
    return w;
}
"#,
    },
    CHelper {
        name: "erfinv_core",
        deps: &[],
        src: r#"
/* Inverse error functions, mirroring numeric_rt::{erfinv, erfcinv}:
   an 8-term Maclaurin start polished by Halley on erf(z) - x for |x| <= 1/2,
   Winitzki's approximation refined by Halley on erfc(z) - y in the tail, and
   Newton on ln erfc(z) through the scaled erfcx for y < 1.5e-8. */
static inline double symplex_erfcx_large(double x) {
    static const double p[6] = { 3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1,
        1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2 };
    static const double q[5] = { 2.56852019228982242e00, 1.87295284992346725e00, 5.27905102951428412e-1,
        6.05183413124413191e-2, 2.33520497626869185e-3 };
    double ysq = 1.0 / (x * x);
    double xnum = p[5] * ysq, xden = ysq;
    for (int i = 0; i < 4; i++) { xnum = (xnum + p[i]) * ysq; xden = (xden + q[i]) * ysq; }
    double result = ysq * (xnum + p[4]) / (xden + q[4]);
    return (0.56418958354775628695 - result) / x;
}
static inline double symplex_erfinv_central(double x) {
    static const double c[8] = { 1.0, 0.33333333333333333333, 0.23333333333333333333, 0.20158730158730158730,
        0.19263668430335097002, 0.19532547699214365881, 0.20593586454697565891, 0.22320975741875211778 };
    const double half_sqrt_pi = 0.88622692545275801365;
    double w = half_sqrt_pi * x, w2 = w * w;
    double p = c[7];
    for (int i = 6; i >= 0; i--) p = c[i] + p * w2;
    double z = w * p;
    for (int iter = 0; iter < 8; iter++) {
        double f = erf(z) - x;
        double d = f * half_sqrt_pi * exp(z * z);
        double dz = d / (1.0 + z * d);
        z -= dz;
        if (fabs(dz) <= 2.0 * 2.220446049250313e-16 * fabs(z)) break;
    }
    return z;
}
static inline double symplex_erfcinv_tail(double y) {
    const double half_sqrt_pi = 0.88622692545275801365;
    double l = log(y) + log(2.0 - y);
    double t = 2.0 / (3.141592653589793 * 0.147) + 0.5 * l;
    double z = sqrt(sqrt(t * t - l / 0.147) - t);
    if (y > 1.5e-8) {
        for (int iter = 0; iter < 12; iter++) {
            double f = erfc(z) - y;
            double d = -f * half_sqrt_pi * exp(z * z);
            double dz = d / (1.0 + z * d);
            z -= dz;
            if (fabs(dz) <= 2.0 * 2.220446049250313e-16 * fabs(z)) break;
        }
    } else {
        double ln_y = log(y);
        for (int iter = 0; iter < 12; iter++) {
            double ex = symplex_erfcx_large(z);
            double g = log(ex) - z * z - ln_y;
            double dz = -g * ex * half_sqrt_pi;
            z -= dz;
            if (fabs(dz) <= 4.0 * 2.220446049250313e-16 * fabs(z)) break;
        }
    }
    return z;
}
"#,
    },
    CHelper {
        name: "erfinv",
        deps: &["erfinv_core"],
        src: r#"
/* Inverse error function: erf(erfinv(x)) = x for -1 < x < 1; +-1 -> +-inf, |x| > 1 -> NaN. */
static inline double symplex_erfinv(double x) {
    if (isnan(x) || x < -1.0 || x > 1.0) return NAN;
    if (x == 1.0) return INFINITY;
    if (x == -1.0) return -INFINITY;
    double a = fabs(x);
    if (a <= 0.5) return symplex_erfinv_central(x);
    double z = symplex_erfcinv_tail(1.0 - a);
    return x < 0.0 ? -z : z;
}
"#,
    },
    CHelper {
        name: "erfcinv",
        deps: &["erfinv_core"],
        src: r#"
/* Inverse complementary error function: erfc(erfcinv(y)) = y for 0 < y < 2; 0 -> inf, 2 -> -inf. */
static inline double symplex_erfcinv(double y) {
    if (isnan(y) || y < 0.0 || y > 2.0) return NAN;
    if (y == 0.0) return INFINITY;
    if (y == 2.0) return -INFINITY;
    if (y > 1.5) return -symplex_erfcinv_tail(2.0 - y);
    if (y >= 0.5) return symplex_erfinv_central(1.0 - y);
    return symplex_erfcinv_tail(y);
}
"#,
    },
    CHelper {
        name: "stirling_corr",
        deps: &[],
        src: r#"
/* ln Gamma(x) - [(x - 1/2) ln x - x + ln sqrt(2 pi)] through x^-9 (x >= 20). */
static inline double symplex_stirling_corr(double x) {
    double inv = 1.0 / x, inv2 = inv * inv;
    return inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 * (1.0 / 1680.0 - inv2 * (1.0 / 1188.0)))));
}
"#,
    },
    CHelper {
        name: "rising_factorial",
        deps: &["util", "stirling_corr"],
        src: r#"
static inline double symplex_rising_factorial(double x, double n) {
    if (isnan(x) || isnan(n)) return NAN;
    if (symplex_is_int(n) && fabs(n) <= 1000.0) {
        double acc = 1.0;
        if (n >= 0.0) {
            if (symplex_is_int(x) && x <= 0.0 && x + n - 1.0 >= 0.0) return 0.0;
            for (double i = 0.0; i < n; i += 1.0) acc *= x + i;
            return acc;
        }
        for (double i = 1.0; i <= -n; i += 1.0) acc *= x - i;
        return 1.0 / acc;
    }
    double top = x + n;
    if (symplex_is_gamma_pole(x)) return (symplex_is_int(n) && symplex_is_gamma_pole(top)) ? NAN : 0.0;
    if (symplex_is_gamma_pole(top)) return NAN;
    if (x >= 20.0 && top >= 20.0 && top < 170.0 && x < 170.0)
        return tgamma(top) / tgamma(x) * (1.0 + symplex_sum_error(x, n, top) * symplex_psi_about(top));
    if (x >= 20.0 && top >= 20.0 && isfinite(top))
        return exp((x - 0.5) * log1p(n / x) + n * log(top) - n + symplex_stirling_corr(top) - symplex_stirling_corr(x));
    if (fabs(x) < 170.0 && fabs(top) < 170.0) {
        double gt = tgamma(top), gx = tgamma(x);
        if (isfinite(gt) && isfinite(gx) && gx != 0.0) return gt / gx;
    }
    return symplex_gamma_sign(top) * symplex_gamma_sign(x) * exp(lgamma(top) - lgamma(x));
}
"#,
    },
    CHelper {
        name: "beta",
        deps: &["util", "stirling_corr"],
        src: r#"
/* B(a, b) for a <= b, b >= 20, a + b >= 20, a > -20: Stirling's series for
   ln G(b) - ln G(a + b) without the cancellation of the ln G difference. */
static inline double symplex_beta_stirling(double a, double b) {
    double s = a + b;
    double tail = -(b - 0.5) * log1p(a / b) + symplex_stirling_corr(b) - symplex_stirling_corr(s);
    if (a < 20.0) return tgamma(a) * exp(tail + a) * pow(s, -a);
    return exp(-a * log1p(b / a) - 0.5 * log(a) + tail + 0.9189385332046727 + symplex_stirling_corr(a));
}
/* Beta function B(a,b) = G(a)G(b)/G(a+b). */
static inline double symplex_beta(double a, double b) {
    if (isnan(a) || isnan(b)) return NAN;
    double s = a + b;
    if (symplex_is_gamma_pole(a) || symplex_is_gamma_pole(b)) return NAN;
    if (symplex_is_gamma_pole(s)) return 0.0;
    double lo = a <= b ? a : b, hi = a <= b ? b : a;
    if (hi >= 20.0 && s >= 20.0 && lo > -20.0 && (lo < 20.0 || s >= 170.0)) return symplex_beta_stirling(lo, hi);
    if (a > 0.0 && b > 0.0 && s < 171.0) {
        double both = tgamma(a) * tgamma(b);
        double v = isfinite(both) ? both / tgamma(s) : tgamma(hi) / tgamma(s) * tgamma(lo);
        return v * (1.0 - symplex_sum_error(a, b, s) * symplex_psi_about(s));
    }
    if (fabs(a) < 170.0 && fabs(b) < 170.0 && fabs(s) < 170.0) {
        double v = tgamma(a) * tgamma(b) / tgamma(s);
        if (fabs(v) >= 2.2250738585072014e-308 && isfinite(v)) return v;
    }
    double sign = symplex_gamma_sign(a) * symplex_gamma_sign(b) * symplex_gamma_sign(s);
    return sign * exp(lgamma(a) + lgamma(b) - lgamma(s));
}
"#,
    },
    CHelper {
        name: "binomial",
        deps: &["util", "beta", "rising_factorial"],
        src: r#"
/* Generalised binomial coefficient. */
static inline double symplex_binomial(double n, double k) {
    if (isnan(n) || isnan(k)) return NAN;
    double c = n - k + 1.0, sin_c = symplex_sin_pi(c);
    if (symplex_is_int(k)) {
        /* sin(pi c) = +-sin(pi n): n - k has lost the last digits of a small n. */
        sin_c = symplex_is_even(k) ? -symplex_sin_pi(n) : symplex_sin_pi(n);
        if (k < 0.0) return 0.0;
        double kk = k;
        if (symplex_is_int(n) && n >= 0.0) { if (k > n) return 0.0; if (n - k < k) kk = n - k; }
        if (kk <= 2000.0) {
            double acc = 1.0;
            for (double i = 1.0; i <= kk; i += 1.0) acc = acc * (n - (kk - i)) / i;
            return acc;
        }
    }
    double sign = 1.0;
    if (symplex_is_int(k) && n < 0.0) {
        /* C(n, k) = (-1)^k C(k - n - 1, k): every Gamma argument positive below. */
        sign = symplex_is_even(k) ? 1.0 : -1.0;
        c = -n;
        n = k - n - 1.0;
    }
    double a = n + 1.0, b = k + 1.0;
    if (symplex_is_gamma_pole(b) || (!symplex_is_int(k) && symplex_is_gamma_pole(c))) return symplex_is_gamma_pole(a) ? NAN : 0.0;
    if (symplex_is_gamma_pole(a)) return NAN;
    if (a > 0.0 && b > 0.0 && c > 0.0 && a < 20.0) return sign * tgamma(a) / (tgamma(b) * tgamma(c));
    if (a > 0.0 && a < 171.0 && b >= 20.0 && c < 0.0)
        return sign * tgamma(a) * (sin_c / 3.141592653589793) * symplex_rising_factorial(b, -a);
    double lo = b <= c ? b : c, hi = b <= c ? c : b;
    if (hi >= 20.0 && b + c >= 20.0 && lo > -20.0) {
        double bb = symplex_beta(b, c);
        if (fabs(bb) >= 2.2250738585072014e-308 && isfinite(bb)) return sign / (a * bb);
    }
    if (a > 0.0 && b > 0.0 && c > 0.0 && a < 171.0) return sign * tgamma(a) / (tgamma(b) * tgamma(c));
    sign *= symplex_gamma_sign(a) * symplex_gamma_sign(b) * symplex_gamma_sign(c);
    return sign * exp(lgamma(a) - lgamma(b) - lgamma(c));
}
"#,
    },
    CHelper {
        name: "bessel_core",
        deps: &[],
        src: r#"
/* Power series for J_n(x), n >= 0, x >= 0 (monotone terms for x <= 2 sqrt(n+1)). */
static inline double symplex_bessel_j_series(int n, double x) {
    double half = 0.5 * x, term = 1.0;
    for (int i = 1; i <= n; i++) term *= half / (double)i;
    if (term == 0.0) return 0.0;
    double h2 = half * half, sum = term;
    for (double k = 1.0; k < 500.0; k += 1.0) {
        term *= -h2 / (k * ((double)n + k));
        sum += term;
        if (fabs(term) <= 2.220446049250313e-16 * fabs(sum)) break;
    }
    return sum;
}
/* Miller's backward recurrence: J_n plus Y_0, Y_1 via Neumann series. */
static inline void symplex_bessel_miller(int n, double x, double *jn_out, double *y0_out, double *y1_out) {
    int nmax = ((double)n > x) ? n : (int)x;
    int m = nmax + 20 + (int)sqrt(40.0 * (double)nmax);
    if (m % 2 == 1) m += 1;
    double two_over_x = 2.0 / x, bjp = 0.0, bj = 1.0, sum = 2.0;
    double mk = (double)(m / 2);
    double s0 = ((m / 2) % 2 == 0) ? 1.0 / mk : -1.0 / mk, s1 = 0.0, last_odd = 0.0;
    double jn = (n == m) ? 1.0 : 0.0, j0 = 0.0, j1 = 0.0;
    for (int j = m; j >= 1; j--) {
        double bjm = ((double)j * two_over_x) * bj - bjp;
        bjp = bj; bj = bjm;
        if (fabs(bj) > 1e250) {
            const double sc = 1e-250;
            bj *= sc; bjp *= sc; sum *= sc; s0 *= sc; s1 *= sc; last_odd *= sc; jn *= sc; j0 *= sc; j1 *= sc;
        }
        int order = j - 1;
        if (order == n) jn = bj;
        if (order % 2 == 0) {
            if (order == 0) { sum += bj; j0 = bj; }
            else {
                sum += 2.0 * bj;
                double k = (double)(order / 2);
                if ((order / 2) % 2 == 0) s0 += bj / k; else s0 -= bj / k;
            }
        } else {
            int kk = (order + 1) / 2; double k = (double)kk;
            if (kk % 2 == 0) s1 += (bj - last_odd) / k; else s1 -= (bj - last_odd) / k;
            last_odd = bj;
            if (order == 1) j1 = bj;
        }
    }
    double inv = 1.0 / sum;
    jn *= inv; j0 *= inv; j1 *= inv; s0 *= inv; s1 *= inv;
    double lg = log(0.5 * x) + 0.5772156649015329, two_over_pi = 2.0 / 3.141592653589793;
    *jn_out = jn;
    *y0_out = two_over_pi * (lg * j0 - 2.0 * s0);
    *y1_out = two_over_pi * (lg * j1 - j0 / x + s1);
}
/* Hankel asymptotic expansion for x >= 25; returns 0 when it does not converge. */
static inline int symplex_bessel_hankel(int n, double x, double *j_out, double *y_out) {
    double mu = 4.0 * (double)n * (double)n, p = 1.0, q = 0.0, term = 1.0, prev = INFINITY;
    int converged = 0;
    for (int k = 1; k < 80; k++) {
        double kf = (double)k;
        term *= (mu - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (kf * 8.0 * x);
        if (fabs(term) >= prev) break;
        prev = fabs(term);
        if (k % 2 == 1) { if ((k / 2) % 2 == 0) q += term; else q -= term; }
        else { if ((k / 2) % 2 == 0) p += term; else p -= term; }
        if (prev < 1e-17) { converged = 1; break; }
    }
    if (!converged && prev > 1e-15) return 0;
    /* cos, sin of chi = x - (2n+1)pi/4 from cos x, sin x (exactly reduced)
       and cos, sin of (2n+1)pi/4 = +-sqrt(1/2); rounding chi costs ulp(x). */
    int m = ((n % 4) + 4) % 4;
    double cphi = (m == 0 || m == 3) ? 1.0 : -1.0, sphi = (m <= 1) ? 1.0 : -1.0;
    double cx = cos(x), sx = sin(x);
    double c = 0.7071067811865476 * (cx * cphi + sx * sphi);
    double s = 0.7071067811865476 * (sx * cphi - cx * sphi);
    double pref = sqrt(2.0 / (3.141592653589793 * x));
    *j_out = pref * (p * c - q * s);
    *y_out = pref * (p * s + q * c);
    return 1;
}
/* Power series for Y_0, Y_1 with 0 < x <= 2. */
static inline void symplex_bessel_y01_series(double x, double *y0_out, double *y1_out) {
    double half = 0.5 * x, h2 = half * half, lg = log(half);
    double j0 = symplex_bessel_j_series(0, x), j1 = symplex_bessel_j_series(1, x);
    double term = 1.0, hk = 0.0, s0 = 0.0, term1 = 1.0, s1 = 0.0;
    const double eg = 0.5772156649015329, eps = 2.220446049250313e-16;
    for (double k = 0.0; k < 200.0;) {
        double hk1 = hk + 1.0 / (k + 1.0);
        double t1 = term1 * (hk + hk1 - 2.0 * eg);
        s1 += t1;
        double kn = k + 1.0;
        term *= h2 / (kn * kn);
        hk = hk1;
        double t0 = term * hk;
        s0 += t0;
        term1 *= -h2 / (kn * (kn + 1.0));
        if (fabs(t0) <= eps * fabs(s0) && fabs(term1) <= eps * fabs(s1)) break;
        term = -term;
        k = kn;
    }
    double two_over_pi = 2.0 / 3.141592653589793;
    *y0_out = two_over_pi * ((lg + eg) * j0 + s0);
    *y1_out = -two_over_pi / x + two_over_pi * lg * j1 - half * s1 / 3.141592653589793;
}
"#,
    },
    CHelper {
        name: "bessel_j",
        deps: &["bessel_core"],
        src: r#"
/* Bessel function of the first kind, integer order. */
static inline double symplex_bessel_j(int n, double x) {
    if (isnan(x)) return NAN;
    double sign = 1.0;
    if (n < 0) { if (n % 2 != 0) sign = -sign; n = -n; }
    double ax = x;
    if (x < 0.0) { if (n % 2 != 0) sign = -sign; ax = -x; }
    if (ax == 0.0) return n == 0 ? 1.0 : 0.0;
    if (isinf(ax)) return 0.0;
    double v, y;
    if (ax <= 2.0 * sqrt((double)n + 1.0)) v = symplex_bessel_j_series(n, ax);
    else if (ax < 25.0) { double y0, y1; symplex_bessel_miller(n, ax, &v, &y0, &y1); }
    else if (!symplex_bessel_hankel(n, ax, &v, &y)) { double y0, y1; symplex_bessel_miller(n, ax, &v, &y0, &y1); }
    return sign * v;
}
"#,
    },
    CHelper {
        name: "bessel_y",
        deps: &["bessel_core"],
        src: r#"
/* Bessel function of the second kind, integer order, x > 0. */
static inline double symplex_bessel_y(int n, double x) {
    if (isnan(x) || x < 0.0) return NAN;
    if (x == 0.0) return -INFINITY;
    if (isinf(x)) return 0.0;
    double sign = 1.0;
    if (n < 0) { if (n % 2 != 0) sign = -sign; n = -n; }
    if (x < 2.2250738585072014e-308) return -sign * (n == 0 ? 0.11593151565841245 - log(x) : (n == 1 ? 1.0 / x : INFINITY)) * (2.0 / 3.141592653589793);
    double y0, y1, jd;
    if (x <= 2.0) symplex_bessel_y01_series(x, &y0, &y1);
    else if (x < 25.0) symplex_bessel_miller(0, x, &jd, &y0, &y1);
    else {
        double ja, jb;
        if (!symplex_bessel_hankel(0, x, &ja, &y0) || !symplex_bessel_hankel(1, x, &jb, &y1))
            symplex_bessel_miller(0, x, &jd, &y0, &y1);
    }
    if (n == 0) return sign * y0;
    double ym = y0, y = y1;
    for (int k = 1; k < n && !isinf(y); k++) { double yp = (2.0 * (double)k / x) * y - ym; ym = y; y = yp; }
    return sign * y;
}
"#,
    },
    CHelper {
        name: "bessel_i",
        deps: &[],
        src: r#"
/* Modified Bessel function of the first kind, integer order. */
static inline double symplex_bessel_i(int n, double x) {
    if (isnan(x)) return NAN;
    if (n < 0) n = -n;
    double sign = 1.0, ax = x;
    if (x < 0.0) { if (n % 2 != 0) sign = -1.0; ax = -x; }
    if (ax == 0.0) return n == 0 ? 1.0 : 0.0;
    if (isinf(ax)) return sign * INFINITY;
    if (ax > 30.0) {
        double mu = 4.0 * (double)n * (double)n, sum = 1.0, term = 1.0, prev = INFINITY;
        int ok = 0;
        for (int k = 1; k < 80; k++) {
            double kf = (double)k;
            term *= -(mu - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (kf * 8.0 * ax);
            if (fabs(term) >= prev) break;
            prev = fabs(term);
            sum += term;
            if (prev < 1e-17 * fabs(sum)) { ok = 1; break; }
        }
        if (ok) {
            double h = exp(0.5 * ax);
            return sign * h * (h / sqrt(2.0 * 3.141592653589793 * ax)) * sum;
        }
    }
    double half = 0.5 * ax, term = 1.0;
    for (int i = 1; i <= n; i++) term *= half / (double)i;
    if (term == 0.0) return 0.0;
    double h2 = half * half, sum = term;
    for (double k = 1.0; k < 2000.0; k += 1.0) {
        term *= h2 / (k * ((double)n + k));
        sum += term;
        if (term <= 2.220446049250313e-16 * sum) break;
    }
    return sign * sum;
}
"#,
    },
    CHelper {
        name: "bessel_k",
        deps: &[],
        src: r#"
static inline double symplex_bessel_k_trapezoid(double nf, double x, double h) {
    double r = nf / x, t_peak = log(r + sqrt(r * r + 1.0));
    double sum = 0.5 * exp(-x);
    for (int j = 1; j < 100000; j++) {
        double t = h * (double)j;
        double ch = 0.5 * (exp(t) + exp(-t));
        double a = -x * ch;
        double f = 0.5 * (exp(a + nf * t) + exp(a - nf * t));
        sum += f;
        if (t > t_peak + 1.0 && f <= 1e-17 * sum) break;
    }
    return h * sum;
}
/* K_0 and K_1 for 0 < x <= 1 from their power series (DLMF 10.31.2, 10.31.1). */
static inline void symplex_bessel_k01_series(double x, double *k0, double *k1) {
    double half = 0.5 * x, q = half * half, l = log(half) + 0.5772156649015329;
    double t0 = 1.0, t1 = 1.0, h = 0.0, i0 = 1.0, s0 = 0.0, c1 = 1.0, s1 = 1.0;
    for (double k = 1.0; k < 60.0; k += 1.0) {
        t0 *= q / (k * k);
        t1 *= q / (k * (k + 1.0));
        h += 1.0 / k;
        i0 += t0;
        s0 += h * t0;
        c1 += t1;
        s1 += (2.0 * h + 1.0 / (k + 1.0)) * t1;
        if (t0 <= 1e-17 * i0 && t1 <= 1e-17 * c1) break;
    }
    *k0 = s0 - l * i0;
    *k1 = 1.0 / x + half * (l * c1 - 0.5 * s1);
}
/* Modified Bessel function of the second kind, integer order, x > 0. */
static inline double symplex_bessel_k(int n, double x) {
    if (isnan(x) || x < 0.0) return NAN;
    if (x == 0.0) return INFINITY;
    if (isinf(x)) return 0.0;
    if (n < 0) n = -n;
    double nf = (double)n;
    if (x < 2.2250738585072014e-308) return n == 0 ? 0.11593151565841245 - log(x) : (n == 1 ? 1.0 / x : INFINITY);
    if (x <= 1.0) {
        double km, k;
        symplex_bessel_k01_series(x, &km, &k);
        if (n == 0) return km;
        for (int j = 1; j < n; j++) { double kp = km + (2.0 * (double)j / x) * k; km = k; k = kp; }
        return k;
    }
    if (x >= 20.0) {
        double mu = 4.0 * nf * nf, sum = 1.0, term = 1.0, prev = INFINITY;
        int ok = 0;
        for (int k = 1; k < 80; k++) {
            double kf = (double)k;
            term *= (mu - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (kf * 8.0 * x);
            if (fabs(term) >= prev) break;
            prev = fabs(term);
            sum += term;
            if (prev < 1e-17 * fabs(sum)) { ok = 1; break; }
        }
        if (ok) return sqrt(3.141592653589793 / (2.0 * x)) * exp(-x) * sum;
    }
    double scale = sqrt(x * x + nf * nf);
    double h = 3.141592653589793 * 3.141592653589793 / (scale + 45.0);
    double prev = symplex_bessel_k_trapezoid(nf, x, h);
    for (int refinements = 0; refinements < 8; refinements++) {
        h *= 0.5;
        double cur = symplex_bessel_k_trapezoid(nf, x, h);
        if (fabs(cur - prev) <= 4.0 * 2.220446049250313e-16 * fabs(cur)) return cur;
        prev = cur;
    }
    return prev;
}
"#,
    },
    CHelper {
        name: "poly",
        deps: &[],
        src: r#"
/* p * 2^(512 shifts), and the sign that `steps` more factors x give: no recurrence subtracts infinities. */
static inline double symplex_poly_unscaled(double p, int shifts) {
    while (shifts-- > 0 && isfinite(p)) p *= 1.3407807929942597e154;
    return p;
}
static inline double symplex_poly_sign(int steps, double x) { return (x < 0.0 && steps % 2 != 0) ? -1.0 : 1.0; }
"#,
    },
    CHelper {
        name: "legendre_p",
        deps: &["poly"],
        src: r#"
static inline double symplex_legendre_p(int n, double x) {
    if (n < 0) n = -n - 1;
    if (n == 0) return 1.0;
    double pm = 1.0, p = x;
    int shifts = 0;
    for (int k = 1; k < n; k++) { double kf = (double)k; double pn = ((2.0 * kf + 1.0) * x * p - kf * pm) / (kf + 1.0); pm = p; p = pn;
        if (fabs(p) > 1.3407807929942597e154) {
            if (isinf(p)) return p * symplex_poly_sign(n - k - 1, x);
            p *= 7.458340731200207e-155; pm *= 7.458340731200207e-155; shifts++;
        }
    }
    return symplex_poly_unscaled(p, shifts);
}
"#,
    },
    CHelper {
        name: "chebyshev_t",
        deps: &["poly"],
        src: r#"
static inline double symplex_chebyshev_t(int n, double x) {
    if (n < 0) n = -n;
    if (n == 0) return 1.0;
    double tm = 1.0, t = x;
    int shifts = 0;
    for (int k = 1; k < n; k++) { double tn = 2.0 * x * t - tm; tm = t; t = tn;
        if (fabs(t) > 1.3407807929942597e154) {
            if (isinf(t)) return t * symplex_poly_sign(n - k - 1, x);
            t *= 7.458340731200207e-155; tm *= 7.458340731200207e-155; shifts++;
        }
    }
    return symplex_poly_unscaled(t, shifts);
}
"#,
    },
    CHelper {
        name: "chebyshev_u",
        deps: &["poly"],
        src: r#"
static inline double symplex_chebyshev_u(int n, double x) {
    if (n == -1) return 0.0;
    double sign = 1.0;
    if (n < 0) { n = -n - 2; sign = -1.0; }
    if (n == 0) return sign;
    double um = 1.0, u = 2.0 * x;
    int shifts = 0;
    for (int k = 1; k < n; k++) { double un = 2.0 * x * u - um; um = u; u = un;
        if (fabs(u) > 1.3407807929942597e154) {
            if (isinf(u)) return sign * u * symplex_poly_sign(n - k - 1, x);
            u *= 7.458340731200207e-155; um *= 7.458340731200207e-155; shifts++;
        }
    }
    return sign * symplex_poly_unscaled(u, shifts);
}
"#,
    },
    CHelper {
        name: "hermite_h",
        deps: &["poly"],
        src: r#"
static inline double symplex_hermite_h(int n, double x) {
    if (n < 0) return NAN;
    if (n == 0) return 1.0;
    double hm = 1.0, h = 2.0 * x;
    int shifts = 0;
    for (int k = 1; k < n; k++) { double hn = 2.0 * x * h - 2.0 * (double)k * hm; hm = h; h = hn;
        if (fabs(h) > 1.3407807929942597e154) {
            if (isinf(h)) return h * symplex_poly_sign(n - k - 1, x);
            h *= 7.458340731200207e-155; hm *= 7.458340731200207e-155; shifts++;
        }
    }
    return symplex_poly_unscaled(h, shifts);
}
"#,
    },
    CHelper {
        name: "laguerre_l",
        deps: &["poly"],
        src: r#"
static inline double symplex_laguerre_l(int n, double x) {
    if (n < 0) return NAN;
    if (n == 0) return 1.0;
    double lm = 1.0, l = 1.0 - x;
    int shifts = 0;
    for (int k = 1; k < n; k++) { double kf = (double)k; double ln = ((2.0 * kf + 1.0 - x) * l - kf * lm) / (kf + 1.0); lm = l; l = ln;
        if (fabs(l) > 1.3407807929942597e154) {
            if (isinf(l)) return l * symplex_poly_sign(n - k - 1, -x);
            l *= 7.458340731200207e-155; lm *= 7.458340731200207e-155; shifts++;
        }
    }
    return symplex_poly_unscaled(l, shifts);
}
"#,
    },
    CHelper {
        name: "fib_pair",
        deps: &[],
        src: r#"
/* (F_m, F_{m+1}) by fast doubling in double precision (exact for m <= 78). */
static inline void symplex_fib_pair(unsigned long m, double *f, double *f1) {
    double a = 0.0, b = 1.0;
    for (int bit = 31; bit >= 0; bit--) {
        double d = a * (2.0 * b - a), e = a * a + b * b;
        a = d; b = e;
        if ((m >> bit) & 1UL) { double t = a + b; a = b; b = t; }
    }
    *f = a; *f1 = b;
}
"#,
    },
    CHelper {
        name: "fib_real",
        deps: &["util"],
        src: r#"
/* phi^x = exp(x ln phi), the product x ln phi in two parts (Dekker's product, ln phi in two doubles). */
static inline double symplex_phi_pow(double x) {
    double hi = 0.48121182505960347, lo = -2.3257817013462736e-17;
    double p = x * hi;
    if (fabs(p) > 800.0) return exp(p);
    double c = 134217729.0 * x;
    double xh = c - (c - x);
    double xl = x - xh;
    double ch = 134217729.0 * hi;
    double hh = ch - (ch - hi);
    double hl = hi - hh;
    double e = ((xh * hh - p) + xh * hl + xl * hh) + xl * hl;
    double t = e + x * lo;
    double v = exp(p);
    if (v == INFINITY) return v;
    return v + v * t;
}
/* cos(pi x) with relative accuracy next to its zeros: +-sin(pi g) at distance g from a half-integer. */
static inline double symplex_fib_cos_pi(double x) {
    double n = floor(x + 0.5); double r = x - n; double g = 0.5 - fabs(r);
    double c = sin(3.141592653589793 * g);
    return symplex_is_even(n) ? c : -c;
}
/* F(x) = (phi^x - cos(pi x) phi^-x)/sqrt(5), L(x) = phi^x + cos(pi x) phi^-x for a finite non-integer x.
   phi^-x is formed as a square and F takes 1/sqrt(5) into the powers: no intermediate leaves the range
   before the value does. */
static inline double symplex_fib_real(double x, int lucas) {
    if (!lucas && fabs(x) < 1.0) {
        double t = x * 0.48121182505960347;
        double t2 = t * t;
        double term = t, sinh_t = t;
        for (double k = 1.0; k < 8.0; k += 1.0) { term = term * t2 / ((2.0 * k) * (2.0 * k + 1.0)); sinh_t += term; }
        double s = symplex_sin_pi(0.5 * x);
        return (2.0 * sinh_t + 2.0 * s * s * symplex_phi_pow(-x)) / 2.23606797749979;
    }
    int half_integer = symplex_is_int(2.0 * x);
    if (lucas) {
        double h = symplex_phi_pow(-0.5 * x);
        double tail = half_integer ? 0.0 : symplex_fib_cos_pi(x) * h * h;
        return symplex_phi_pow(x) + tail;
    }
    double k = 1.1708203932499368;
    double h = symplex_phi_pow(-0.5 * x - 1.0);
    double tail = half_integer ? 0.0 : symplex_fib_cos_pi(x) * k * h * h;
    return symplex_phi_pow(x - 2.0) * k - tail;
}
"#,
    },
    CHelper {
        name: "fibonacci",
        deps: &["fib_pair", "fib_real", "util"],
        src: r#"
static inline double symplex_fibonacci(double n) {
    if (n == INFINITY) return INFINITY;
    if (!isfinite(n)) return NAN;
    if (!symplex_is_int(n)) return symplex_fib_real(n, 0);
    double m = fabs(n);
    if (m > 2000.0) return (n < 0.0 && symplex_is_even(m)) ? -INFINITY : INFINITY;
    double f, f1; symplex_fib_pair((unsigned long)m, &f, &f1);
    return (n < 0.0 && symplex_is_even(m)) ? -f : f;
}
"#,
    },
    CHelper {
        name: "lucas",
        deps: &["fib_pair", "fib_real", "util"],
        src: r#"
static inline double symplex_lucas(double n) {
    if (n == INFINITY) return INFINITY;
    if (!isfinite(n)) return NAN;
    if (!symplex_is_int(n)) return symplex_fib_real(n, 1);
    double m = fabs(n);
    if (m > 2000.0) return (n < 0.0 && !symplex_is_even(m)) ? -INFINITY : INFINITY;
    double f, f1; symplex_fib_pair((unsigned long)m, &f, &f1);
    double v = (f1 == INFINITY) ? f1 : (2.0 * f1 == INFINITY) ? f1 + (f1 - f) : 2.0 * f1 - f;
    return (n < 0.0 && !symplex_is_even(m)) ? -v : v;
}
"#,
    },
    CHelper {
        name: "harmonic",
        deps: &["digamma", "util"],
        src: r#"
/* H(x) for |x| <= 1/2: x/(1 + x) + sum_k (-1)^(k+1) (zeta(k+1) - 1) x^k (psi(1 + x) + gamma cancels there). */
static inline double symplex_harmonic_small(double x) {
    static const double zm1[32] = {
        0.6449340668482264, 0.2020569031595943, 0.08232323371113819, 0.03692775514336993,
        0.01734306198444914, 0.008349277381922827, 0.00407735619794434, 0.0020083928260822143,
        0.0009945751278180853, 0.0004941886041194645, 0.0002460865533080483, 0.00012271334757848915,
        6.124813505870483e-05, 3.058823630702049e-05, 1.528225940865187e-05, 7.637197637899763e-06,
        3.81729326499984e-06, 1.908212716553939e-06, 9.539620338727962e-07, 4.769329867878064e-07,
        2.38450502727733e-07, 1.1921992596531106e-07, 5.960818905125948e-08, 2.980350351465228e-08,
        1.4901554828365043e-08, 7.45071178983543e-09, 3.725334024788457e-09, 1.862659723513049e-09,
        9.313274324196682e-10, 4.656629065033784e-10, 2.3283118336765053e-10, 1.164155017270052e-10};
    double acc = 0.0;
    for (int k = 31; k >= 0; k--) acc = zm1[k] - x * acc;
    return x / (1.0 + x) + x * acc;
}
static inline double symplex_harmonic(double n) {
    if (isnan(n)) return NAN;
    if (n == INFINITY) return INFINITY;
    if (symplex_is_int(n)) {
        if (n < 0.0) return NAN;
        if (n <= 100.0) { double sum = 0.0; for (double k = n; k >= 1.0; k -= 1.0) sum += 1.0 / k; return sum; }
    }
    if (fabs(n) <= 0.5) return symplex_harmonic_small(n);
    return symplex_digamma(n + 1.0) + 0.5772156649015329;
}
"#,
    },
    CHelper {
        name: "factorial2",
        deps: &["util"],
        src: r#"
static inline double symplex_factorial2(double n) {
    if (isnan(n)) return NAN;
    if (n == INFINITY) return n;
    if (!symplex_is_int(n)) {
        double e = (symplex_cos_pi(n) - 1.0) / 4.0;
        return pow(2.0, n / 2.0) * pow(3.141592653589793 / 2.0, e) * symplex_gamma_above(n / 2.0);
    }
    if (n > 300.0) return INFINITY;
    if (n >= -1.0) { double acc = 1.0; for (double k = n; k > 1.0; k -= 2.0) acc *= k; return acc; }
    if (symplex_is_even(n)) return NAN;
    if (n < -400.0) return 0.0;
    double acc = 1.0;
    for (double k = n + 2.0; k <= -1.0; k += 2.0) acc *= k;
    return 1.0 / acc;
}
"#,
    },
    CHelper {
        name: "falling_factorial",
        deps: &["rising_factorial", "stirling_corr"],
        src: r#"
static inline double symplex_falling_factorial(double x, double n) {
    if (isnan(x) || isnan(n)) return NAN;
    if (!symplex_is_int(n) && symplex_is_gamma_pole(x + 1.0)) return NAN;
    if (symplex_is_int(n)) {
        if (symplex_is_int(x) && x >= 0.0 && n > x) return 0.0;
        if (fabs(n) <= 1000.0) {
            double acc = 1.0, i = 0.0;
            if (n >= 0.0) { for (; i < n; i += 1.0) acc *= x - i; return acc; }
            while (i < -n) { i += 1.0; acc *= x + i; }
            return 1.0 / acc;
        }
    }
    double u = x + 1.0;
    double v = u - n;
    if (u >= 20.0 && v >= 20.0 && u < 170.0 && v < 170.0) {
        double up = symplex_sum_error(x, 1.0, u), down = up + symplex_sum_error(u, -n, v);
        return tgamma(u) / tgamma(v) * (1.0 + up * symplex_psi_about(u) - down * symplex_psi_about(v));
    }
    if (!(symplex_is_int(n) && fabs(n) <= 1000.0) && u >= 20.0 && u - n >= 20.0 && isfinite(u))
        return exp(n * log(u) - (u - n - 0.5) * log1p(-n / u) - n + symplex_stirling_corr(u) - symplex_stirling_corr(u - n));
    if (symplex_is_int(n) && n > x) return symplex_is_even(n) ? symplex_rising_factorial(-x, n) : -symplex_rising_factorial(-x, n);
    return symplex_rising_factorial(x - n + 1.0, n);
}
"#,
    },
    // The exponential, logarithmic, sine and cosine integrals, erfi and the
    // Fresnel integrals: the `numeric_rt` sections `expint_core` … `fresnel`
    // statement for statement (same operations in the same order, so the
    // results are the VM's bit for bit when the C compiler does not contract
    // `a*b + c` into a fused multiply-add).  Formulas: DLMF 6.2, 6.5, 6.6,
    // 6.9, 6.12, 7.2, 7.5, 7.6, 7.12, 8.9.2 (see `numeric_rt`).
    CHelper {
        name: "expint_core",
        deps: &["util"],
        src: r#"
/* Ei(x) = gamma + ln|x| + sum x^k/(k k!) (DLMF 6.6.1). */
static inline double symplex_ei_series(double x) {
    double t = 1.0, s = 0.0, k = 1.0;
    while (k < 400.0) {
        t *= x / k;
        double term = t / k;
        s += term;
        if (fabs(term) <= 1e-17 * fabs(s)) break;
        k += 1.0;
    }
    return 0.5772156649015329 + log(fabs(x)) + s;
}
/* e^t E1(t), t >= 1: even contraction of DLMF 6.9.1, evaluated backwards. */
static inline double symplex_e1_scaled_cf(double t) {
    double k = floor(12.0 + 95.0 / t), v = 0.0;
    while (k >= 1.0) {
        v = -(k * k) / (t + 2.0 * k + 1.0 + v);
        k -= 1.0;
    }
    return 1.0 / (t + 1.0 + v);
}
/* x e^-x Ei(x), x >= 45: asymptotic series DLMF 6.12.2. */
static inline double symplex_ei_asym_scaled(double x) {
    double t = 1.0, s = 1.0, k = 1.0;
    while (k < 200.0) {
        double next = t * k / x;
        if (next > t) break;
        t = next;
        s += t;
        if (t <= 1e-17 * s) break;
        k += 1.0;
    }
    return s;
}
/* e^x s/x without overflowing in e^x first. */
static inline double symplex_exp_times_over(double x, double s) {
    if (x > 700.0) { double h = exp(0.5 * x); return h * (h * (s / x)); }
    return exp(x) * (s / x);
}
/* F(x0 + h) for F(x0) = 0, F'(t) = N(t)/t (Taylor series about the zero). */
static inline double symplex_zero_taylor(double h, double x0, double n0, double n1, double sigma) {
    double a = 0.0, sum = 0.0, hp = h, inv_fact = 1.0, sk = 1.0, k = 0.0;
    while (k < 80.0) {
        int even = symplex_is_even(k);
        double d = (even ? n0 : n1) * sk * inv_fact;
        a = (d - a) / x0;
        double term = a * hp / (k + 1.0);
        sum += term;
        if (k >= 2.0 && fabs(term) <= 1e-17 * fabs(sum)) break;
        if (!even) sk *= sigma;
        k += 1.0;
        inv_fact /= k;
        hp *= h;
    }
    return sum;
}
/* Ei(x0 + h) near the zero x0 = 0.37250741078136663... of Ei. */
static inline double symplex_ei_near_zero(double h) {
    return symplex_zero_taylor(h, 0.3725074107813666, 1.451369234883381, 1.451369234883381, 1.0);
}
"#,
    },
    CHelper {
        name: "exp_integral_ei",
        deps: &["expint_core"],
        src: r#"
static inline double symplex_exp_integral_ei(double x) {
    if (isnan(x)) return NAN;
    if (x == 0.0) return -INFINITY;
    if (x == INFINITY) return INFINITY;
    double h = (x - 0.3725074107813666) - 1.3140183414386028e-17;
    if (fabs(h) <= 0.1) return symplex_ei_near_zero(h);
    if (x < -1.0) return -exp(x) * symplex_e1_scaled_cf(-x);
    if (x < 45.0) return symplex_ei_series(x);
    return symplex_exp_times_over(x, symplex_ei_asym_scaled(x));
}
"#,
    },
    CHelper {
        name: "log_integral",
        deps: &["expint_core"],
        src: r#"
/* li(x) = Ei(ln x) (DLMF 6.2.8), scaled as x (e^-L Ei(L)) for |L| >= 1. */
static inline double symplex_log_integral(double x) {
    if (isnan(x) || x < 0.0) return NAN;
    if (x == 0.0) return 0.0;
    if (x == 1.0) return -INFINITY;
    if (x == INFINITY) return INFINITY;
    double r = ((x - 1.451369234883381) + 4.82713642696033e-17) / 1.451369234883381;
    if (fabs(r) <= 0.1) return symplex_ei_near_zero(log1p(r));
    double l = log(x);
    if (fabs(l) < 1.0) return symplex_ei_series(l);
    if (l < 0.0) return -x * symplex_e1_scaled_cf(-l);
    if (l < 45.0) return x * (exp(-l) * symplex_ei_series(l));
    return x * (symplex_ei_asym_scaled(l) / l);
}
"#,
    },
    CHelper {
        name: "sinh_integral",
        deps: &["expint_core"],
        src: r#"
/* Shi(x) (DLMF 6.2.15): series (DLMF 6.6.5 at ix), (Ei + E1)/2 beyond 45. */
static inline double symplex_sinh_integral(double x) {
    if (isnan(x)) return NAN;
    double s = fabs(x), v;
    if (s == INFINITY) {
        v = INFINITY;
    } else if (s <= 45.0) {
        double t = s, sum = s, n = 1.0;
        while (n < 100.0) {
            t = t * s * s / ((2.0 * n) * (2.0 * n + 1.0));
            double term = t / (2.0 * n + 1.0);
            sum += term;
            if (term <= 1e-17 * sum) break;
            n += 1.0;
        }
        v = sum;
    } else {
        v = symplex_exp_times_over(s, 0.5 * symplex_ei_asym_scaled(s));
    }
    return x < 0.0 ? -v : v;
}
"#,
    },
    CHelper {
        name: "cosh_integral",
        deps: &["expint_core"],
        src: r#"
/* Chi(x) (DLMF 6.2.16), NaN for x < 0 (not real there). */
static inline double symplex_cosh_integral(double x) {
    if (isnan(x) || x < 0.0) return NAN;
    if (x == 0.0) return -INFINITY;
    if (x == INFINITY) return INFINITY;
    double h = (x - 0.5238225713898644) + 2.6671382575502846e-17;
    if (fabs(h) <= 0.15)
        return symplex_zero_taylor(h, 0.5238225713898644, 1.1403609569334683, 0.5481086681473077, 1.0);
    if (x > 45.0) return symplex_exp_times_over(x, 0.5 * symplex_ei_asym_scaled(x));
    double t = 1.0, sum = 0.0, n = 1.0;
    while (n < 100.0) {
        t = t * x * x / ((2.0 * n - 1.0) * (2.0 * n));
        double term = t / (2.0 * n);
        sum += term;
        if (term <= 1e-17 * sum) break;
        n += 1.0;
    }
    return 0.5772156649015329 + log(x) + sum;
}
"#,
    },
    CHelper {
        name: "gamma_cf_imag",
        deps: &[],
        src: r#"
/* K(a, -iw) = e^z z^-a Gamma(a, z) at z = -iw (DLMF 8.9.2, even contraction, backwards). */
static inline void symplex_gamma_cf_imag(double a, double w, double *re, double *im) {
    double k = floor(16.0 + 170.0 / w), vr = 0.0, vi = 0.0;
    while (k >= 1.0) {
        double dr = 2.0 * k + 1.0 - a + vr;
        double di = vi - w;
        double c = -k * (k - a) / (dr * dr + di * di);
        vr = c * dr;
        vi = -c * di;
        k -= 1.0;
    }
    double dr = 1.0 - a + vr, di = vi - w, m = dr * dr + di * di;
    *re = dr / m;
    *im = -di / m;
}
"#,
    },
    CHelper {
        name: "sici_fg",
        deps: &["gamma_cf_imag"],
        src: r#"
/* The auxiliary f, g of Si and Ci, x > 2 (DLMF 6.5.7, 6.12.3-4). */
static inline void symplex_sici_fg(double x, double *f, double *g) {
    if (x < 64.0) {
        double re, im;
        symplex_gamma_cf_imag(0.0, x, &re, &im);
        *f = im;
        *g = re;
        return;
    }
    double y = 1.0 / (x * x), tf = 1.0, tg = 1.0, sf = 1.0, sg = 1.0, m = 1.0;
    while (m < 40.0) {
        tf *= -(2.0 * m - 1.0) * (2.0 * m) * y;
        tg *= -(2.0 * m) * (2.0 * m + 1.0) * y;
        sf += tf;
        sg += tg;
        if (fabs(tg) <= 1e-17) break;
        m += 1.0;
    }
    *f = sf / x;
    *g = sg * y;
}
"#,
    },
    CHelper {
        name: "sin_integral",
        deps: &["sici_fg"],
        src: r#"
/* Si(x) (DLMF 6.2.9): series (DLMF 6.6.5) to 2, pi/2 - f cos x - g sin x beyond. */
static inline double symplex_sin_integral(double x) {
    if (isnan(x)) return NAN;
    double s = fabs(x), v;
    if (s <= 2.0) {
        double t = s, sum = s, n = 1.0;
        while (n < 30.0) {
            t = -t * s * s / ((2.0 * n) * (2.0 * n + 1.0));
            double term = t / (2.0 * n + 1.0);
            sum += term;
            if (fabs(term) <= 1e-17 * fabs(sum)) break;
            n += 1.0;
        }
        v = sum;
    } else if (s == INFINITY) {
        v = 0.5 * 3.141592653589793;
    } else {
        double f, g;
        symplex_sici_fg(s, &f, &g);
        v = 0.5 * 3.141592653589793 - (f * cos(s) + g * sin(s));
    }
    return x < 0.0 ? -v : v;
}
"#,
    },
    CHelper {
        name: "cos_integral",
        deps: &["expint_core", "sici_fg"],
        src: r#"
/* Ci(x) (DLMF 6.2.11), NaN for x < 0 (not real there). */
static inline double symplex_cos_integral(double x) {
    if (isnan(x) || x < 0.0) return NAN;
    if (x == 0.0) return -INFINITY;
    if (x == INFINITY) return 0.0;
    double h = (x - 0.6165054856207163) + 4.209920321433186e-17;
    if (fabs(h) <= 0.15)
        return symplex_zero_taylor(h, 0.6165054856207163, 0.8159039188668792, -0.5781875086662364, -1.0);
    if (x <= 2.0) {
        double t = 1.0, sum = 0.0, n = 1.0;
        while (n < 30.0) {
            t = -t * x * x / ((2.0 * n - 1.0) * (2.0 * n));
            double term = t / (2.0 * n);
            sum += term;
            if (fabs(term) <= 1e-17 * fabs(sum)) break;
            n += 1.0;
        }
        return 0.5772156649015329 + log(x) + sum;
    }
    double f, g;
    symplex_sici_fg(x, &f, &g);
    return f * sin(x) - g * cos(x);
}
"#,
    },
    CHelper {
        name: "erfi",
        deps: &[],
        src: r#"
/* erfi(x) = -i erf(ix): series (DLMF 7.6.1) to 6.5, asymptotic (DLMF 7.12.1) with an exact e^(x^2). */
static inline double symplex_erfi(double x) {
    if (isnan(x)) return NAN;
    double s = fabs(x), v;
    if (s <= 6.5) {
        double t = s, sum = s, n = 1.0;
        while (n < 200.0) {
            t = t * s * s / n;
            double term = t / (2.0 * n + 1.0);
            sum += term;
            if (term <= 1e-17 * sum) break;
            n += 1.0;
        }
        v = 1.1283791670955126 * sum;
    } else if (s >= 27.0) {
        v = INFINITY;
    } else {
        double y = 1.0 / (s * s), t = 1.0, sum = 1.0, m = 1.0;
        while (m < 100.0) {
            double next = t * (m - 0.5) * y;
            if (next > t) break;
            t = next;
            sum += t;
            if (t <= 1e-17 * sum) break;
            m += 1.0;
        }
        double a = sum * (0.5 * 1.1283791670955126) / s;
        double r = floor(16.0 * s) / 16.0, rr = r * r;
        double e2 = exp((s - r) * (s + r));
        v = rr > 700.0 ? exp(rr - 64.0) * (e2 * a) * exp(64.0) : exp(rr) * (e2 * a);
    }
    return x < 0.0 ? -v : v;
}
"#,
    },
    CHelper {
        name: "fresnel_core",
        deps: &["util", "gamma_cf_imag"],
        src: r#"
/* sin, cos of pi x^2/2 with x^2/2 reduced mod 2 exactly (Dekker's product). */
static inline void symplex_sincos_half_pi_sq(double x, double *sn, double *cs) {
    double p = x * x;
    double c = 134217729.0 * x;
    double xh = c - (c - x);
    double xl = x - xh;
    double e = ((xh * xh - p) + 2.0 * xh * xl) + xl * xl;
    double hi = 0.5 * p;
    double n = floor(hi + 0.5);
    double r = (hi - n) + 0.5 * e;
    double s = sin(3.141592653589793 * r);
    double co = cos(3.141592653589793 * r);
    if (symplex_is_even(n)) { *sn = s; *cs = co; } else { *sn = -s; *cs = -co; }
}
/* The auxiliary f, g of the Fresnel integrals, x > 1.25 (DLMF 7.5.10, 7.11.2, 8.9.2, 7.12.2-3). */
static inline void symplex_fresnel_fg(double x, double *f, double *g) {
    double w = 0.5 * 3.141592653589793 * x * x;
    if (w < 64.0) {
        double re, im;
        symplex_gamma_cf_imag(0.5, w, &re, &im);
        double h = 0.5 * x;
        *f = h * im;
        *g = h * re;
        return;
    }
    double u = 1.0, sf = 1.0, sg = 0.0, k = 1.0;
    while (k < 200.0) {
        u *= (k - 0.5) / w;
        double sign = symplex_is_even(floor(0.5 * k)) ? 1.0 : -1.0;
        if (symplex_is_even(k)) sf += sign * u; else sg += sign * u;
        if (u <= 1e-17) break;
        k += 1.0;
    }
    double c = 1.0 / (3.141592653589793 * x);
    *f = c * sf;
    *g = c * sg;
}
"#,
    },
    CHelper {
        name: "fresnel_s",
        deps: &["fresnel_core"],
        src: r#"
/* Fresnel S(x) (DLMF 7.2.8): series (DLMF 7.6.6) to 1.25, 1/2 - f cos - g sin beyond. */
static inline double symplex_fresnel_s(double x) {
    if (isnan(x)) return NAN;
    double s = fabs(x), v;
    if (s <= 1.25) {
        double q = 0.5 * 3.141592653589793 * s * s;
        double t = s * q, sum = t / 3.0, n = 1.0;
        while (n < 40.0) {
            t = -t * q * q / ((2.0 * n) * (2.0 * n + 1.0));
            double term = t / (4.0 * n + 3.0);
            sum += term;
            if (fabs(term) <= 1e-17 * fabs(sum)) break;
            n += 1.0;
        }
        v = sum;
    } else if (s > 1e17) {
        v = 0.5;
    } else {
        double f, g, sn, cs;
        symplex_fresnel_fg(s, &f, &g);
        symplex_sincos_half_pi_sq(s, &sn, &cs);
        v = 0.5 - (f * cs + g * sn);
    }
    return x < 0.0 ? -v : v;
}
"#,
    },
    CHelper {
        name: "fresnel_c",
        deps: &["fresnel_core"],
        src: r#"
/* Fresnel C(x) (DLMF 7.2.7): series (DLMF 7.6.4) to 1.25, 1/2 + f sin - g cos beyond. */
static inline double symplex_fresnel_c(double x) {
    if (isnan(x)) return NAN;
    double s = fabs(x), v;
    if (s <= 1.25) {
        double q = 0.5 * 3.141592653589793 * s * s;
        double t = s, sum = s, n = 1.0;
        while (n < 40.0) {
            t = -t * q * q / ((2.0 * n - 1.0) * (2.0 * n));
            double term = t / (4.0 * n + 1.0);
            sum += term;
            if (fabs(term) <= 1e-17 * fabs(sum)) break;
            n += 1.0;
        }
        v = sum;
    } else if (s > 1e17) {
        v = 0.5;
    } else {
        double f, g, sn, cs;
        symplex_fresnel_fg(s, &f, &g);
        symplex_sincos_half_pi_sq(s, &sn, &cs);
        v = 0.5 + (f * sn - g * cs);
    }
    return x < 0.0 ? -v : v;
}
"#,
    },
    CHelper {
        name: "elliptic_ke",
        deps: &[],
        src: r#"
/* K(m) by the AGM (DLMF 19.8.5) and E(m) by the AGM sum (DLMF 19.8.6) for mc >= 1/10,
   by the series about m = 1 (DLMF 19.12.2) below; 0 <= m < 1, mc = 1 - m. */
static void symplex_elliptic_ke(double m, double mc, int want_e, double *k_out, double *e_out) {
    double a = 1.0, g = sqrt(mc), p = 0.5, sum = 0.5 * m;
    int n = 0;
    while (n < 64 && a - g > 2.2e-16 * a) {
        double c = 0.5 * (a - g);
        double a1 = 0.5 * (a + g);
        g = sqrt(a * g);
        a = a1;
        p *= 2.0;
        sum += p * c * c;
        n += 1;
    }
    double k = 1.5707963267948966 / a;
    *k_out = k;
    *e_out = 0.0;
    if (!want_e) return;
    if (mc >= 0.1) {
        *e_out = k * (1.0 - sum);
        return;
    }
    double l = -0.5 * log(mc), d = 2.0 * 0.6931471805599453, t = 1.0, q = mc, s = 0.0, j = 0.0;
    while (j < 80.0) {
        double term = t * q * (l + d - 1.0 / ((2.0 * j + 1.0) * (2.0 * j + 2.0)));
        s += term;
        if (term <= 1e-18) break;
        j += 1.0;
        t = t * (j - 0.5) * (j + 0.5) / ((j + 1.0) * j);
        d -= 2.0 / ((2.0 * j - 1.0) * (2.0 * j));
        q *= mc;
    }
    *e_out = 1.0 + 0.5 * s;
}
"#,
    },
    CHelper {
        name: "elliptic_k",
        deps: &["elliptic_ke"],
        src: r#"
/* K(m), parameter m: +inf at 1, NaN beyond but 0 at +inf; m < 0 by K(m) = K(-m/(1-m))/sqrt(1-m) (DLMF 19.7.5). */
static inline double symplex_elliptic_k(double m) {
    double k, e;
    if (m == INFINITY) return 0.0;
    if (isnan(m) || m > 1.0) return NAN;
    if (m == 1.0) return INFINITY;
    if (m == -INFINITY) return 0.0;
    if (m < 0.0) {
        double w = 1.0 - m;
        symplex_elliptic_ke(-m / w, 1.0 / w, 0, &k, &e);
        return k / sqrt(w);
    }
    symplex_elliptic_ke(m, 1.0 - m, 0, &k, &e);
    return k;
}
"#,
    },
    CHelper {
        name: "elliptic_e",
        deps: &["elliptic_ke"],
        src: r#"
/* E(m), parameter m: 1 at 1, NaN beyond; m < 0 by E(m) = sqrt(1-m) E(-m/(1-m)) (DLMF 19.7.5). */
static inline double symplex_elliptic_e(double m) {
    double k, e;
    if (isnan(m) || m > 1.0) return NAN;
    if (m == 1.0) return 1.0;
    if (m == -INFINITY) return INFINITY;
    if (m < 0.0) {
        double w = 1.0 - m;
        symplex_elliptic_ke(-m / w, 1.0 / w, 1, &k, &e);
        return sqrt(w) * e;
    }
    symplex_elliptic_ke(m, 1.0 - m, 1, &k, &e);
    return e;
}
"#,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::libfn::LibFn;

    fn gen_c(arena: &mut Arena, e: ExprId, args: &[&str]) -> String {
        to_c_fn(arena, e, "f", args).unwrap()
    }

    #[test]
    fn basic_arithmetic_and_cse() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let s = a.sin(x);
        let two = a.int(2);
        let s2 = a.pow(s, two);
        let e = a.add(&[s2, s]);
        let code = gen_c(&mut a, e, &["x"]);
        assert!(code.contains("#include <math.h>"));
        assert!(code.contains("double f(double x) {"), "{code}");
        assert!(code.contains("const double t0 = sin(x);"), "{code}");
        assert!(code.contains("return"), "{code}");
        assert!(
            code.contains("t0 * t0"),
            "small integer powers are multiplied out:\n{code}"
        );
    }

    #[test]
    fn division_and_powers() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let y = a.symbol("y");
        let m1 = a.int(-1);
        let inv_y = a.pow(y, m1);
        let e = a.mul(&[x, inv_y]);
        let code = gen_c(&mut a, e, &["x", "y"]);
        assert!(code.contains("return x / y;"), "{code}");
        let seven = a.int(7);
        let x7 = a.pow(x, seven);
        let code = gen_c(&mut a, x7, &["x"]);
        assert!(code.contains("pow(x, 7.0)"), "{code}");
        let half = a.rational(1, 2);
        let sq = a.pow(x, half);
        let code = gen_c(&mut a, sq, &["x"]);
        assert!(code.contains("sqrt(x)"), "{code}");
        // 0.30: an odd denominator is the principal power, NaN for x < 0
        // (`pow` of a negative base and a non-integer exponent), as
        // `compile()`: it was the real root, `copysign(pow(fabs(x), 0.6), x)`
        // and `pow(fabs(x), 0.4)`, where `evalf` is not real.
        let two_fifths = a.rational(2, 5);
        let r = a.pow(x, two_fifths);
        let code = gen_c(&mut a, r, &["x"]);
        assert!(!code.contains("fabs"), "{code}");
        assert!(code.contains("pow(x, "), "{code}");
        let three_fifths = a.rational(3, 5);
        let r = a.pow(x, three_fifths);
        let code = gen_c(&mut a, r, &["x"]);
        assert!(!code.contains("copysign"), "{code}");
        assert!(code.contains("pow(x, "), "{code}");
        let third = a.rational(1, 3);
        let r = a.pow(x, third);
        let code = gen_c(&mut a, r, &["x"]);
        assert!(code.contains("symplex_cbrt(x)"), "{code}");
        assert!(code.contains("x < 0.0 ? NAN : cbrt(x)"), "{code}");
    }

    #[test]
    fn fma_and_options() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let y = a.symbol("y");
        let xy = a.mul(&[x, y]);
        let s = a.sin(x);
        let e = a.add(&[xy, s]);
        let code = gen_c(&mut a, e, &["x", "y"]);
        assert!(code.contains("fma(x, y, sin(x))"), "{code}");
        let opts = CodegenOptions {
            use_mul_add: false,
            precision: Precision::F32,
            inline: true,
            checked_domain: true,
            ..Default::default()
        };
        let ln = a.ln(x);
        let e2 = a.add(&[xy, ln]);
        let code = to_c_fn_with_options(&mut a, e2, "g", &["x", "y"], &opts).unwrap();
        assert!(
            code.contains("static inline float g(float x, float y) {"),
            "{code}"
        );
        assert!(!code.contains("fma"), "{code}");
        assert!(code.contains("#include <assert.h>"));
        assert!(code.contains("(assert(x > 0.0f), logf(x))"), "{code}");
    }

    #[test]
    fn special_functions_and_helpers() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let g = a.gamma(x);
        let code = gen_c(&mut a, g, &["x"]);
        assert!(code.contains("tgamma(x)"), "{code}");
        assert!(
            !code.contains("static inline"),
            "no helpers needed for tgamma:\n{code}"
        );
        let w = a.lambertw(x);
        let code = gen_c(&mut a, w, &["x"]);
        assert!(
            code.contains("static inline double symplex_lambert_w0(double x)"),
            "{code}"
        );
        assert!(code.contains("return symplex_lambert_w0(x);"), "{code}");
        let two = a.int(2);
        let k = a.besselk(two, x);
        let code = gen_c(&mut a, k, &["x"]);
        assert!(code.contains("symplex_bessel_k(2, x)"), "{code}");
        assert!(code.contains("symplex_bessel_k_trapezoid"), "{code}");
        assert!(
            !code.contains("symplex_bessel_miller"),
            "K does not need J core:\n{code}"
        );
        let h = a.harmonic(x);
        let code = gen_c(&mut a, h, &["x"]);
        // harmonic → digamma → util (transitive), emitted in canonical order
        let i_util = code.find("symplex_is_int(double").unwrap();
        let i_dig = code.find("symplex_digamma(double").unwrap();
        let i_harm = code.find("symplex_harmonic(double").unwrap();
        assert!(i_util < i_dig && i_dig < i_harm, "{code}");
    }

    #[test]
    fn piecewise_and_bools() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let zero = a.int(0);
        let gt = a.gt(x, zero);
        let neg = a.neg(x);
        let t = a.bool_true();
        let pw = a.piecewise(&[(x, gt), (neg, t)]);
        let code = gen_c(&mut a, pw, &["x"]);
        assert!(
            code.contains("return (x > 0.0) ? x : (1 ? (-x) : NAN);"),
            "{code}"
        );
        let code = gen_c(&mut a, gt, &["x"]);
        assert!(code.contains("return (x > 0.0) ? 1.0 : 0.0;"), "{code}");
    }

    #[test]
    fn errors() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let y = a.symbol("y");
        let e = a.add(&[x, y]);
        assert!(matches!(
            to_c_fn(&mut a, e, "f", &["x"]),
            Err(SymplexError::FreeSymbol { .. })
        ));
        let i = a.i_unit;
        assert!(matches!(
            to_c_fn(&mut a, i, "f", &[]),
            Err(SymplexError::NotImplemented(_))
        ));
        let n = a.symbol("n");
        let j = a.besselj(n, x);
        assert!(matches!(
            to_c_fn(&mut a, j, "f", &["x", "n"]),
            Err(SymplexError::NotImplemented(_))
        ));
    }

    #[test]
    fn full_runtime_is_well_formed() {
        let rt = c_runtime_source();
        for h in C_HELPERS {
            assert!(rt.contains(h.src.trim_matches('\n')), "{}", h.name);
        }
        assert_eq!(rt.matches('{').count(), rt.matches('}').count());
        assert_eq!(rt.matches('(').count(), rt.matches(')').count());
    }

    /// Every runtime helper of a function the `rt` facet claims for C has a
    /// C port (and every dependency it declares exists, defined before it).
    #[test]
    fn every_function_claimed_for_c_has_its_helper() {
        for (i, h) in C_HELPERS.iter().enumerate() {
            for d in h.deps {
                let at = C_HELPERS.iter().position(|o| o.name == *d);
                assert!(
                    at.is_some_and(|j| j < i),
                    "{}: dependency {d} missing or later",
                    h.name
                );
            }
        }
        let names: BTreeSet<&str> = C_HELPERS.iter().map(|h| h.name).collect();
        for &f in Func::ALL {
            let rt = f.spec().rt;
            if !rt.on(Backend::C) {
                continue;
            }
            for helper in rt.kernel.helpers() {
                assert!(names.contains(helper), "{f:?}: no C helper `{helper}`");
            }
        }
    }

    #[test]
    fn erfinv_and_erfcinv_lower_to_helpers() {
        let mut a = Arena::new();
        let x = a.symbol("x");
        let e = a.lib_apply(LibFn::ErfInv, &[x]);
        let code = gen_c(&mut a, e, &["x"]);
        assert!(code.contains("return symplex_erfinv(x);"), "{code}");
        assert!(code.contains("symplex_erfinv_central(double x)"), "{code}");
        let e = a.lib_apply(LibFn::ErfcInv, &[x]);
        let code = gen_c(&mut a, e, &["x"]);
        assert!(code.contains("return symplex_erfcinv(x);"), "{code}");
    }
}
