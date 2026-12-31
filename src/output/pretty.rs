//! 2D Unicode pretty printer for symbolic expressions.
//!
//! Renders expressions as multi-line text art with proper baseline alignment,
//! stacked fractions, superscripts, and height-matched parentheses.
//!
//! # Architecture
//!
//! The printer has two layers:
//!
//! 1. **[`MathBox`]** — a rectangular 2D text box with a baseline row.
//!    Composition operations (`hcat`, `frac`, `superscript`, `parens`)
//!    produce new boxes from existing ones, preserving baseline metadata
//!    through every transformation.
//!
//! 2. **[`pretty_print`]** — walks `ExprNode` variants bottom-up and
//!    builds `MathBox` compositions.
//!
//! # Dual-mode rendering
//!
//! The printer supports both Unicode and ASCII modes. Unicode mode uses
//! box-drawing characters for fraction bars, bracket pieces for tall
//! parentheses, and the middle-dot for multiplication. ASCII mode uses
//! `-`, `(`, `|`, `)`, and `*` respectively.
//!
//! # Design decisions (from expert typography consultation)
//!
//! - Fraction bar = baseline (equivalent to TeX's math axis for monospace)
//! - Superscripts placed ABOVE the entire base box, not aligned with numerator
//! - Graduated fraction bar weights: heavy `━` → normal `─` → dashed `╌`
//! - No combining overline for sqrt — uses flat `sqrt(...)` notation
//! - Width-scoped fraction bars span only their own content
//! - Nesting depth > 2 falls back to slashed fractions `a/b`

use crate::base::arena::Arena;
use crate::base::func::{Func, Pretty, func_nodes};
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::num::{Integer, Rational};

// ═══════════════════════════════════════════════════════════════════════════
// Render mode
// ═══════════════════════════════════════════════════════════════════════════

/// Controls whether Unicode or ASCII characters are used for rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum RenderMode {
    /// Use Unicode box-drawing, bracket pieces, middle-dot, etc.
    #[default]
    Unicode,
    /// Use only ASCII: `-`, `(`, `|`, `)`, `*`, `^`.
    Ascii,
}

// ═══════════════════════════════════════════════════════════════════════════
// MathBox — the core 2D layout type
// ═══════════════════════════════════════════════════════════════════════════

/// A rectangular 2D text box with a baseline for alignment.
///
/// The `baseline` row is the "math axis" — the row that aligns with
/// surrounding operators and text when boxes are composed horizontally.
/// For fractions, this is the fraction bar row. For plain text, it's
/// row 0.
#[derive(Clone, Debug)]
pub(crate) struct MathBox {
    /// Lines of equal width (padded with spaces).
    lines: Vec<String>,
    /// The row index of the alignment line (0-based).
    baseline: usize,
    /// Nesting depth for fraction bar style selection.
    nesting_depth: u8,
}

impl MathBox {
    // ── Constructors ───────────────────────────────────────────────

    /// Create a single-line box from a string.
    pub fn text(s: &str) -> Self {
        MathBox {
            lines: vec![s.to_string()],
            baseline: 0,
            nesting_depth: 0,
        }
    }

    /// Create an empty box (zero width, zero height).
    pub fn empty() -> Self {
        MathBox {
            lines: vec![String::new()],
            baseline: 0,
            nesting_depth: 0,
        }
    }

    // ── Queries ────────────────────────────────────────────────────

    /// Width in characters.
    pub fn width(&self) -> usize {
        self.lines.first().map_or(0, |l| l.chars().count())
    }

    /// Height in rows.
    pub fn height(&self) -> usize {
        self.lines.len()
    }

    /// Rows above the baseline (ascent).
    pub fn ascent(&self) -> usize {
        self.baseline
    }

    /// Rows below the baseline (descent), not counting the baseline row.
    pub fn descent(&self) -> usize {
        if self.height() == 0 {
            0
        } else {
            self.height() - self.baseline - 1
        }
    }

    // ── Rendering ──────────────────────────────────────────────────

    /// Join lines with newline to produce the final string.
    pub fn render(&self) -> String {
        self.lines.join("\n")
    }

    // ── Composition operations ─────────────────────────────────────

    /// Horizontal concatenation: place boxes side-by-side, aligned on baselines.
    ///
    /// Shorter boxes are padded with blank rows above and below as needed
    /// so that all baselines line up on the same row.
    pub fn hcat(boxes: &[MathBox]) -> MathBox {
        if boxes.is_empty() {
            return MathBox::empty();
        }
        if boxes.len() == 1 {
            return boxes[0].clone();
        }

        // The combined baseline is the maximum ascent across all boxes.
        let new_baseline = boxes.iter().map(|b| b.ascent()).max().unwrap_or(0);
        // Total height = max ascent + max descent + 1 (for the baseline row).
        let max_descent = boxes.iter().map(|b| b.descent()).max().unwrap_or(0);
        let new_height = new_baseline + max_descent + 1;
        // Max nesting depth.
        let new_depth = boxes.iter().map(|b| b.nesting_depth).max().unwrap_or(0);

        // Pad each box to new_height, aligning on baselines.
        let padded: Vec<Vec<String>> = boxes
            .iter()
            .map(|b| {
                let w = b.width();
                let blank = " ".repeat(w);
                let pad_above = new_baseline - b.ascent();
                let pad_below = new_height - pad_above - b.height();
                let mut rows = Vec::with_capacity(new_height);
                for _ in 0..pad_above {
                    rows.push(blank.clone());
                }
                for line in &b.lines {
                    rows.push(line.clone());
                }
                for _ in 0..pad_below {
                    rows.push(blank.clone());
                }
                rows
            })
            .collect();

        // Zip rows across all padded boxes.
        let lines: Vec<String> = (0..new_height)
            .map(|row| {
                padded
                    .iter()
                    .map(|p| p[row].as_str())
                    .collect::<Vec<_>>()
                    .join("")
            })
            .collect();

        MathBox {
            lines,
            baseline: new_baseline,
            nesting_depth: new_depth,
        }
    }

    /// Stacked fraction: numerator over denominator with a horizontal bar.
    ///
    /// The bar character is selected based on `nesting_depth`:
    /// - 0: heavy `━` (U+2501) / `=` in ASCII
    /// - 1: normal `─` (U+2500) / `-` in ASCII
    /// - 2+: dashed `╌` (U+254C) / `-` in ASCII
    pub fn frac(numer: MathBox, denom: MathBox, nesting_depth: u8, mode: RenderMode) -> MathBox {
        let content_width = numer.width().max(denom.width());
        // Bar extends 1 char padding on each side.
        let bar_width = content_width + 2;

        let bar_char = match mode {
            RenderMode::Unicode => match nesting_depth {
                0 => '━',
                1 => '─',
                _ => '╌',
            },
            RenderMode::Ascii => '-',
        };
        let bar: String = std::iter::repeat_n(bar_char, bar_width).collect();

        // Center numerator and denominator within bar_width.
        let numer_centered = center_box(&numer, bar_width);
        let denom_centered = center_box(&denom, bar_width);

        let mut lines = Vec::new();
        for l in &numer_centered.lines {
            lines.push(l.clone());
        }
        lines.push(bar);
        for l in &denom_centered.lines {
            lines.push(l.clone());
        }

        let baseline = numer_centered.height(); // The bar row.

        MathBox {
            lines,
            baseline,
            nesting_depth: nesting_depth + 1,
        }
    }

    /// Superscript: place `exp` above-right of `base`.
    ///
    /// The exponent sits above the top row of the base, shifted right by
    /// the base's width. The resulting baseline is the base's baseline,
    /// shifted down by the exponent's height.
    pub fn superscript(base: MathBox, exp: MathBox) -> MathBox {
        let exp_w = exp.width();
        let base_w = base.width();
        let total_w = base_w + exp_w;
        let total_h = exp.height() + base.height();

        let mut lines = Vec::with_capacity(total_h);

        // Exponent rows: padded on the left with base_w spaces.
        let left_pad: String = " ".repeat(base_w);
        for l in &exp.lines {
            let mut row = left_pad.clone();
            row.push_str(l);
            // Pad right to total_w.
            while row.chars().count() < total_w {
                row.push(' ');
            }
            lines.push(row);
        }

        // Base rows: padded on the right with exp_w spaces.
        for l in &base.lines {
            let mut row = l.clone();
            let right_pad: String = " ".repeat(exp_w);
            row.push_str(&right_pad);
            while row.chars().count() < total_w {
                row.push(' ');
            }
            lines.push(row);
        }

        // Baseline is the base's baseline, offset by the exponent height.
        let baseline = exp.height() + base.baseline;

        MathBox {
            lines,
            baseline,
            nesting_depth: base.nesting_depth.max(exp.nesting_depth),
        }
    }

    /// Wrap in height-matched parentheses.
    pub fn parens(inner: MathBox, mode: RenderMode) -> MathBox {
        let h = inner.height();
        if h <= 1 {
            // Single-line: use plain parens.
            let s = format!("({})", inner.lines.first().map_or("", |l| l.as_str()));
            return MathBox {
                lines: vec![s],
                baseline: inner.baseline,
                nesting_depth: inner.nesting_depth,
            };
        }

        let (top_l, mid_l, bot_l, top_r, mid_r, bot_r) = match mode {
            RenderMode::Unicode => ('⎛', '⎜', '⎝', '⎞', '⎟', '⎠'),
            RenderMode::Ascii => ('/', '|', '\\', '\\', '|', '/'),
        };

        let mut lines = Vec::with_capacity(h);
        for (i, line) in inner.lines.iter().enumerate().take(h) {
            let lc = if i == 0 {
                top_l
            } else if i == h - 1 {
                bot_l
            } else {
                mid_l
            };
            let rc = if i == 0 {
                top_r
            } else if i == h - 1 {
                bot_r
            } else {
                mid_r
            };
            lines.push(format!("{}{}{}", lc, line, rc));
        }

        MathBox {
            lines,
            baseline: inner.baseline,
            nesting_depth: inner.nesting_depth,
        }
    }

    /// Absolute value bars: `|...|` with height-matched bars.
    pub fn abs_bars(inner: MathBox, mode: RenderMode) -> MathBox {
        let bar = match mode {
            RenderMode::Unicode => '│',
            RenderMode::Ascii => '|',
        };
        let lines: Vec<String> = inner
            .lines
            .iter()
            .map(|l| format!("{}{}{}", bar, l, bar))
            .collect();

        MathBox {
            lines,
            baseline: inner.baseline,
            nesting_depth: inner.nesting_depth,
        }
    }
}

/// Center a box horizontally within a given width, padding with spaces.
fn center_box(b: &MathBox, target_width: usize) -> MathBox {
    let w = b.width();
    if w >= target_width {
        return b.clone();
    }
    let left_pad = (target_width - w) / 2;
    let right_pad = target_width - w - left_pad;
    let left: String = " ".repeat(left_pad);
    let right: String = " ".repeat(right_pad);
    let lines: Vec<String> = b
        .lines
        .iter()
        .map(|l| format!("{}{}{}", left, l, right))
        .collect();
    MathBox {
        lines,
        baseline: b.baseline,
        nesting_depth: b.nesting_depth,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Pretty printer — ExprNode → MathBox
// ═══════════════════════════════════════════════════════════════════════════

/// Render an expression as a 2D `MathBox`; one beyond
/// [`MAX_PRINTED_NODES`](super::common::MAX_PRINTED_NODES) as a line that
/// says so.
pub(crate) fn pretty_print(arena: &Arena, id: ExprId, mode: RenderMode) -> MathBox {
    if let Some(size) = super::common::beyond_print(arena, &[id]) {
        let note = super::common::oversize_note(arena, id, size);
        return MathBox::text(&format!("<{note}>"));
    }
    if deeper_than(arena, id, MAX_LAYOUT_DEPTH) {
        return MathBox::text(&format!("{}", DisplayExpr(arena, id)));
    }
    pretty_node(arena, id, mode, 0)
}

/// A formula with more levels is written on one line: a layout in two
/// dimensions of so many levels is no help to a reader, and
/// [`pretty_node`] calls itself once per level (up to 0.65 a formula of
/// 10,000 levels overflowed the stack).
const MAX_LAYOUT_DEPTH: u32 = 200;

/// Does the tree of `id` have more than `limit` levels?
fn deeper_than(arena: &Arena, id: ExprId, limit: u32) -> bool {
    let mut levels: rustc_hash::FxHashMap<ExprId, u32> = rustc_hash::FxHashMap::default();
    for node in crate::base::walk::post_order_ids(arena, id) {
        let mut level = 0;
        arena.node(node).for_each_child(|c| {
            level = level.max(levels.get(&c).copied().unwrap_or(0));
        });
        if level >= limit {
            return true;
        }
        levels.insert(node, level + 1);
    }
    false
}

/// Recursive renderer, at most [`MAX_LAYOUT_DEPTH`] levels deep.
///
/// `depth` is the fraction nesting depth for bar-weight selection.
fn pretty_node(arena: &Arena, id: ExprId, mode: RenderMode, depth: u8) -> MathBox {
    let node = arena.node(id).clone();
    let infinity = if mode == RenderMode::Unicode {
        "∞"
    } else {
        "oo"
    };
    match node {
        // ── Atoms ──────────────────────────────────────────────────
        ExprNode::Num(nid) => pretty_num(arena, nid, mode, depth),
        ExprNode::Symbol(sid) => MathBox::text(&super::parse::symbol_text(arena, sid)),
        ExprNode::Pi => MathBox::text(if mode == RenderMode::Unicode {
            "π"
        } else {
            "pi"
        }),
        ExprNode::E => MathBox::text("e"),
        ExprNode::ImaginaryUnit => MathBox::text("i"),
        ExprNode::EulerGamma => MathBox::text(if mode == RenderMode::Unicode {
            "γ"
        } else {
            "EulerGamma"
        }),
        ExprNode::Catalan => MathBox::text(if mode == RenderMode::Unicode {
            "G"
        } else {
            "Catalan"
        }),
        ExprNode::GoldenRatio => MathBox::text(if mode == RenderMode::Unicode {
            "φ"
        } else {
            "GoldenRatio"
        }),
        ExprNode::Infinity => MathBox::text(infinity),
        ExprNode::NegInfinity => MathBox::text(&format!("-{infinity}")),
        ExprNode::ComplexInfinity => MathBox::text("zoo"),
        ExprNode::NaN => MathBox::text("NaN"),
        ExprNode::BoolTrue => MathBox::text("True"),
        ExprNode::BoolFalse => MathBox::text("False"),

        // ── Add ────────────────────────────────────────────────────
        ExprNode::Add(ref children) => pretty_add(arena, children, mode, depth),

        // ── Mul ────────────────────────────────────────────────────
        ExprNode::Mul(ref children) => pretty_mul(arena, children, mode, depth),

        // ── Neg ────────────────────────────────────────────────────
        ExprNode::Neg(inner) => {
            let inner_box = pretty_node(arena, inner, mode, depth);
            let minus = MathBox::text("-");
            let needs_parens = matches!(arena.node(inner), ExprNode::Add(_));
            if needs_parens {
                MathBox::hcat(&[minus, MathBox::parens(inner_box, mode)])
            } else {
                MathBox::hcat(&[minus, inner_box])
            }
        }

        // ── Pow ────────────────────────────────────────────────────
        ExprNode::Pow(base, exp) => pretty_pow(arena, base, exp, mode, depth),

        // ── Functions of the `funcs!` table: the `pretty` facet ────
        func_nodes!() => pretty_function(arena, id, &node, mode, depth),

        // ── Fallback: use flat Display formatting ──────────────────
        _ => {
            let s = format!("{}", DisplayExpr(arena, id));
            MathBox::text(&s)
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Number rendering
// ═══════════════════════════════════════════════════════════════════════════

fn pretty_num(
    arena: &Arena,
    nid: crate::base::node::NumId,
    mode: RenderMode,
    depth: u8,
) -> MathBox {
    let r = arena.num(nid);
    if r.is_integer() {
        MathBox::text(&r.numer().to_string())
    } else if depth < 3 {
        // Render as stacked fraction.
        let numer_box = MathBox::text(&r.numer().to_string());
        let denom_box = MathBox::text(&r.denom().to_string());
        MathBox::frac(numer_box, denom_box, depth, mode)
    } else {
        // Deep nesting: use slashed fraction.
        MathBox::text(&format!("{}/{}", r.numer(), r.denom()))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Add rendering
// ═══════════════════════════════════════════════════════════════════════════

fn pretty_add(arena: &Arena, children: &[ExprId], mode: RenderMode, depth: u8) -> MathBox {
    if children.is_empty() {
        return MathBox::text("0");
    }

    let mut parts: Vec<MathBox> = Vec::new();

    for (i, &child) in children.iter().enumerate() {
        if i > 0 {
            // Check if this term is negative.
            if let ExprNode::Neg(inner) = arena.node(child).clone() {
                parts.push(MathBox::text(" - "));
                let inner_box = pretty_node(arena, inner, mode, depth);
                parts.push(if matches!(arena.node(inner), ExprNode::Add(_)) {
                    MathBox::parens(inner_box, mode)
                } else {
                    inner_box
                });
                continue;
            }
            if is_neg_coeff(arena, child) {
                parts.push(MathBox::text(" - "));
                let pos_box = pretty_negated_mul(arena, child, mode, depth);
                parts.push(pos_box);
                continue;
            }
            if let ExprNode::Num(nid) = arena.node(child) {
                let r = arena.num(*nid);
                if r.is_negative() {
                    parts.push(MathBox::text(" - "));
                    parts.push(pretty_ratio(&-r, mode, depth));
                    continue;
                }
            }
            if matches!(arena.node(child), ExprNode::NegInfinity) {
                parts.push(MathBox::text(if mode == RenderMode::Unicode {
                    " - ∞"
                } else {
                    " - oo"
                }));
                continue;
            }
            parts.push(MathBox::text(" + "));
        }

        let child_box = pretty_node(arena, child, mode, depth);
        parts.push(child_box);
    }

    MathBox::hcat(&parts)
}

/// Check if a Mul node has a negative leading coefficient.
fn is_neg_coeff(arena: &Arena, id: ExprId) -> bool {
    if let ExprNode::Mul(ref children) = arena.node(id).clone()
        && let Some(&first) = children.first()
        && let ExprNode::Num(nid) = arena.node(first)
    {
        return arena.num(*nid).is_negative();
    }
    false
}

/// Render a Mul node with its leading negative coefficient negated.
fn pretty_negated_mul(arena: &Arena, id: ExprId, mode: RenderMode, depth: u8) -> MathBox {
    if let ExprNode::Mul(ref children) = arena.node(id).clone()
        && children.len() >= 2
        && let ExprNode::Num(nid) = arena.node(children[0])
    {
        let r = arena.num(*nid);
        let pos = -r;
        let mut parts: Vec<MathBox> = Vec::new();
        if !pos.is_one() {
            parts.push(pretty_ratio(&pos, mode, depth));
            parts.push(mul_dot(mode));
        }
        for (i, &factor) in children.iter().enumerate().skip(1) {
            if i > 1 {
                parts.push(mul_dot(mode));
            }
            // Up to 0.65 `x - y*(z + 1)` was written `x - y·z + 1`.
            let factor_box = pretty_node(arena, factor, mode, depth);
            parts.push(if matches!(arena.node(factor), ExprNode::Add(_)) {
                MathBox::parens(factor_box, mode)
            } else {
                factor_box
            });
        }
        return MathBox::hcat(&parts);
    }
    // Fallback.
    pretty_node(arena, id, mode, depth)
}

fn pretty_ratio(r: &Q, mode: RenderMode, depth: u8) -> MathBox {
    if r.is_integer() {
        MathBox::text(&r.numer().to_string())
    } else if depth < 3 {
        let n = MathBox::text(&r.numer().to_string());
        let d = MathBox::text(&r.denom().to_string());
        MathBox::frac(n, d, depth, mode)
    } else {
        MathBox::text(&format!("{}/{}", r.numer(), r.denom()))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Mul rendering
// ═══════════════════════════════════════════════════════════════════════════

fn pretty_mul(arena: &Arena, children: &[ExprId], mode: RenderMode, depth: u8) -> MathBox {
    if children.is_empty() {
        return MathBox::text("1");
    }

    // Separate numerator and denominator factors.
    let mut numer_factors: Vec<ExprId> = Vec::new();
    let mut denom_factors: Vec<ExprId> = Vec::new();

    for &child in children {
        if let ExprNode::Pow(base, exp) = arena.node(child).clone()
            && let Some(r) = arena.as_num(exp)
            && r.is_negative()
        {
            // This is base^(-|exp|) → goes in denominator as base^|exp|.
            let pos_exp_r = -r;
            if pos_exp_r.is_one() {
                denom_factors.push(base);
            } else {
                // We can't easily reconstruct base^pos_exp here without arena,
                // so just track the original and handle in rendering.
                denom_factors.push(child);
            }
            continue;
        }
        numer_factors.push(child);
    }

    // If there are denominator factors, render as a fraction.
    if !denom_factors.is_empty() {
        let numer_box = if numer_factors.is_empty() {
            MathBox::text("1")
        } else {
            render_product(arena, &numer_factors, mode, depth)
        };
        let denom_box = render_denom_product(arena, &denom_factors, mode, depth);
        return MathBox::frac(numer_box, denom_box, depth, mode);
    }

    // No denominator — pure product.
    render_product(arena, &numer_factors, mode, depth)
}

/// Render a product of factors with multiplication dots.
fn render_product(arena: &Arena, factors: &[ExprId], mode: RenderMode, depth: u8) -> MathBox {
    if factors.is_empty() {
        return MathBox::text("1");
    }

    let mut parts: Vec<MathBox> = Vec::new();
    let mut skip_dot_before_next = false;

    for (i, &factor) in factors.iter().enumerate() {
        // Leading numeric coefficient: don't put dot between number and symbol.
        if i == 0
            && let ExprNode::Num(nid) = arena.node(factor)
        {
            let r = arena.num(*nid);
            if r.is_one() && factors.len() > 1 {
                // Skip coefficient of 1.
                continue;
            }
            if (*r == -1) && factors.len() > 1 {
                // Coefficient of -1: just show minus.
                parts.push(MathBox::text("-"));
                skip_dot_before_next = true;
                continue;
            }
            parts.push(pretty_ratio(r, mode, depth));
            skip_dot_before_next = false;
            continue;
        }

        if i > 0 && !skip_dot_before_next {
            parts.push(mul_dot(mode));
        }
        skip_dot_before_next = false;

        let factor_box = pretty_node(arena, factor, mode, depth);
        let needs_parens = matches!(arena.node(factor), ExprNode::Add(_));
        if needs_parens {
            parts.push(MathBox::parens(factor_box, mode));
        } else {
            parts.push(factor_box);
        }
    }

    MathBox::hcat(&parts)
}

/// Render denominator factors (strip negative exponents).
fn render_denom_product(arena: &Arena, factors: &[ExprId], mode: RenderMode, depth: u8) -> MathBox {
    if factors.len() == 1 {
        return denom_factor_box(arena, factors[0], false, mode, depth);
    }

    // Multiple denominator factors: render as product.
    let mut parts: Vec<MathBox> = Vec::new();
    for (i, &factor) in factors.iter().enumerate() {
        if i > 0 {
            parts.push(mul_dot(mode));
        }
        parts.push(denom_factor_box(arena, factor, true, mode, depth));
    }
    MathBox::hcat(&parts)
}

/// One factor `base^(-e)` of a denominator, shown with the positive
/// exponent: `base` for `e = 1`, `√(base)` for `e = 1/2`, `base^e`
/// otherwise.  In a product (`in_product`) a sum or negation is
/// parenthesised.  Before 0.25 a denominator of several factors printed
/// the negative exponent itself (`x⁻²·y` for `x²·y`).
fn denom_factor_box(
    arena: &Arena,
    factor: ExprId,
    in_product: bool,
    mode: RenderMode,
    depth: u8,
) -> MathBox {
    let (base, pos) = match arena.node(factor).clone() {
        ExprNode::Pow(base, exp) if arena.as_num(exp).is_some_and(Rational::is_negative) => (
            base,
            -arena.as_num(exp).cloned().unwrap_or_else(Rational::one),
        ),
        // `pretty_mul` hands over the bare base of a `base^(-1)`.
        _ => (factor, Rational::one()),
    };
    if pos == Rational::from_parts(Integer::from(1), Integer::from(2)) {
        return sqrt_box(arena, base, mode, depth);
    }
    let base_box = pretty_node(arena, base, mode, depth);
    let compound = base_needs_parens(arena, base);
    if pos.is_one() {
        return if in_product && compound {
            MathBox::parens(base_box, mode)
        } else {
            base_box
        };
    }
    let base_box = if compound {
        MathBox::parens(base_box, mode)
    } else {
        base_box
    };
    let exp_box = pretty_ratio(&pos, mode, depth.saturating_add(1));
    MathBox::superscript(base_box, exp_box)
}

/// `√(base)` (`sqrt(base)` in ASCII mode).
fn sqrt_box(arena: &Arena, base: ExprId, mode: RenderMode, depth: u8) -> MathBox {
    let inner_box = pretty_node(arena, base, mode, depth);
    let sqrt_sym = if mode == RenderMode::Unicode {
        "√"
    } else {
        "sqrt"
    };
    MathBox::hcat(&[
        MathBox::text(sqrt_sym),
        MathBox::text("("),
        inner_box,
        MathBox::text(")"),
    ])
}

fn mul_dot(mode: RenderMode) -> MathBox {
    match mode {
        RenderMode::Unicode => MathBox::text("·"),
        RenderMode::Ascii => MathBox::text("*"),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Pow rendering
// ═══════════════════════════════════════════════════════════════════════════

/// Does the base of a power need parentheses?  Negative numbers and fractions
/// do: up to 0.65 `(-1)^n` was written as `-1` with the exponent `n`.
fn base_needs_parens(arena: &Arena, base: ExprId) -> bool {
    match arena.node(base) {
        ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Pow(_, _) | ExprNode::Neg(_) => true,
        ExprNode::NegInfinity => true,
        _ => arena
            .as_num(base)
            .is_some_and(|r| r.is_negative() || !r.is_integer()),
    }
}

fn pretty_pow(arena: &Arena, base: ExprId, exp: ExprId, mode: RenderMode, depth: u8) -> MathBox {
    // Special case: exp = 1/2 → sqrt
    if let Some(r) = arena.as_num(exp) {
        if *r == Rational::from_parts(Integer::from(1), Integer::from(2)) {
            return sqrt_box(arena, base, mode, depth);
        }
        // exp = -1/2 → 1/sqrt
        if *r == Rational::from_parts(Integer::from(-1), Integer::from(2)) {
            let numer = MathBox::text("1");
            return MathBox::frac(numer, sqrt_box(arena, base, mode, depth), depth, mode);
        }
        // exp = -1 → handled by Mul as denominator
        if *r == -1 {
            let base_box = pretty_node(arena, base, mode, depth);
            let numer = MathBox::text("1");
            return MathBox::frac(numer, base_box, depth, mode);
        }
    }

    let base_box = pretty_node(arena, base, mode, depth);
    let exp_box = pretty_node(arena, exp, mode, depth.saturating_add(1));

    // If exponent is a single-line small integer, try Unicode superscript.
    if mode == RenderMode::Unicode
        && exp_box.height() == 1
        && let Some(r) = arena.as_num(exp)
        && r.is_integer()
    {
        let n = r.numer();
        // Only use Unicode superscripts for small non-negative integers
        // (avoid the EAW Ambiguous chars ¹²³⁴ for now — use 2D layout).
        if let Some(sup) = to_unicode_superscript_safe(n) {
            let needs_parens = base_needs_parens(arena, base);
            let base_box = if needs_parens {
                MathBox::parens(base_box, mode)
            } else {
                base_box
            };
            return MathBox::hcat(&[base_box, MathBox::text(&sup)]);
        }
    }

    // General case: 2D superscript layout.
    let base_box = if base_needs_parens(arena, base) {
        MathBox::parens(base_box, mode)
    } else {
        base_box
    };

    MathBox::superscript(base_box, exp_box)
}

/// Convert a Integer to Unicode superscript string, but ONLY use the
/// EAW Neutral codepoints (⁰, ⁵, ⁶, ⁷, ⁸, ⁹). For digits 1-4
/// (which are EAW Ambiguous and break in CJK terminals), return None
/// to force the 2D superscript layout.
fn to_unicode_superscript_safe(n: &Integer) -> Option<String> {
    let s = n.to_string();
    let mut result = String::new();

    for ch in s.chars() {
        match ch {
            '-' => result.push('⁻'),
            '0' => result.push('⁰'),
            // '1' => '¹'  — EAW Ambiguous, skip
            // '2' => '²'  — EAW Ambiguous, skip
            // '3' => '³'  — EAW Ambiguous, skip
            // '4' => '⁴'  — EAW Ambiguous, skip
            '5' => result.push('⁵'),
            '6' => result.push('⁶'),
            '7' => result.push('⁷'),
            '8' => result.push('⁸'),
            '9' => result.push('⁹'),
            _ => return None, // Contains 1-4 or non-digit — use 2D layout
        }
    }

    Some(result)
}

// ═══════════════════════════════════════════════════════════════════════════
// Function rendering
// ═══════════════════════════════════════════════════════════════════════════

/// A function of the `funcs!` table (a node matched by `func_nodes!()`),
/// laid out as its `pretty` facet says; the heads come from the table.  Up
/// to 0.59 each function with a layout had an arm that repeated its name,
/// and every other function fell to the wildcard arm.
fn pretty_function(
    arena: &Arena,
    id: ExprId,
    node: &ExprNode,
    mode: RenderMode,
    depth: u8,
) -> MathBox {
    let flat = || MathBox::text(&format!("{}", DisplayExpr(arena, id)));
    // `func_nodes!()` is exactly the nodes that have a head.
    let Some(f) = node.func_head() else {
        return flat();
    };
    let spec = f.spec();
    let args = node.children();
    let unicode = mode == RenderMode::Unicode;
    match (spec.pretty, args.as_slice()) {
        (Pretty::Call, &[inner]) => pretty_func(spec.name, arena, inner, mode, depth),
        (Pretty::Heads { unicode: u, ascii }, &[inner]) => {
            pretty_func(if unicode { u } else { ascii }, arena, inner, mode, depth)
        }
        (Pretty::Brackets { unicode: u, ascii }, &[inner]) => {
            let inner_box = pretty_node(arena, inner, mode, depth);
            let delims = if unicode { u } else { ascii };
            MathBox::hcat(&[
                MathBox::text(delims.open),
                inner_box,
                MathBox::text(delims.close),
            ])
        }
        // The notations that are not a call under a head, by function.
        (Pretty::Own, _) => match (f, args.as_slice()) {
            // `|x|`.
            (Func::Abs, &[inner]) => {
                let inner_box = pretty_node(arena, inner, mode, depth);
                MathBox::abs_bars(inner_box, mode)
            }
            (Func::Conjugate, &[inner]) => {
                if unicode {
                    // Overline the argument: z̅ rendered as a bar row above.
                    let inner_box = pretty_node(arena, inner, mode, depth);
                    let needs_parens =
                        !matches!(arena.node(inner), ExprNode::Num(_) | ExprNode::Symbol(_));
                    let body = if needs_parens {
                        MathBox::parens(inner_box, mode)
                    } else {
                        inner_box
                    };
                    let bar: String = "‾".repeat(body.width());
                    let mut lines = vec![bar];
                    lines.extend(body.lines.iter().cloned());
                    MathBox {
                        lines,
                        baseline: body.baseline + 1,
                        nesting_depth: body.nesting_depth,
                    }
                } else {
                    pretty_func(spec.name, arena, inner, mode, depth)
                }
            }
            (Func::Polygamma, &[n, x]) => {
                if unicode {
                    // ψ⁽ⁿ⁾(x) as ψ with superscript (n), then the argument.
                    let n_box = pretty_node(arena, n, mode, depth);
                    let sup = MathBox::parens(n_box, mode);
                    let head = MathBox::superscript(MathBox::text("ψ"), sup);
                    let x_box = pretty_node(arena, x, mode, depth);
                    MathBox::hcat(&[head, MathBox::parens(x_box, mode)])
                } else {
                    let n_box = pretty_node(arena, n, mode, depth);
                    let x_box = pretty_node(arena, x, mode, depth);
                    let args = MathBox::hcat(&[n_box, MathBox::text(", "), x_box]);
                    MathBox::hcat(&[MathBox::text(spec.name), MathBox::parens(args, mode)])
                }
            }
            (Func::KroneckerDelta, &[i, j]) => {
                let i_box = pretty_node(arena, i, mode, depth);
                let j_box = pretty_node(arena, j, mode, depth);
                if unicode {
                    let args = MathBox::hcat(&[i_box, MathBox::text(","), j_box]);
                    MathBox::hcat(&[MathBox::text("δ"), MathBox::parens(args, mode)])
                } else {
                    let args = MathBox::hcat(&[i_box, MathBox::text(", "), j_box]);
                    MathBox::hcat(&[MathBox::text(spec.name), MathBox::parens(args, mode)])
                }
            }
            // Postfix `n!`.
            (Func::Factorial, &[inner]) => {
                let inner_box = pretty_node(arena, inner, mode, depth);
                if super::common::postfix_needs_brackets(arena, inner) {
                    MathBox::hcat(&[MathBox::parens(inner_box, mode), MathBox::text("!")])
                } else {
                    MathBox::hcat(&[inner_box, MathBox::text("!")])
                }
            }
            // A function declared `Own` without a notation here (a test in
            // `func.rs` lists the five): the flat text.
            _ => flat(),
        },
        // `Flat`: the one-line `Display` text.  (The one-argument layouts
        // are declared by one-argument functions only.)
        (Pretty::Flat | Pretty::Call | Pretty::Heads { .. } | Pretty::Brackets { .. }, _) => flat(),
    }
}

fn pretty_func(name: &str, arena: &Arena, inner: ExprId, mode: RenderMode, depth: u8) -> MathBox {
    let arg_box = pretty_node(arena, inner, mode, depth);
    if arg_box.height() <= 1 {
        // Single-line argument: func(arg)
        MathBox::hcat(&[
            MathBox::text(name),
            MathBox::text("("),
            arg_box,
            MathBox::text(")"),
        ])
    } else {
        // Multi-line argument: func followed by height-matched parens
        let paren_box = MathBox::parens(arg_box, mode);
        MathBox::hcat(&[MathBox::text(name), paren_box])
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// DisplayExpr helper — used for fallback rendering
// ═══════════════════════════════════════════════════════════════════════════

// We need a way to get the flat display string for fallback cases.
// This is done via the Display impl which is already on ExprId via
// the display module. We use a newtype wrapper.

/// Newtype for Display-formatting an ExprId given an arena reference.
pub(crate) struct DisplayExpr<'a>(pub &'a Arena, pub ExprId);

impl<'a> std::fmt::Display for DisplayExpr<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::output::display::fmt_expr(self.0, f, self.1, 0)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::arena::Arena;

    fn sym(a: &mut Arena, name: &str) -> ExprId {
        a.symbol(name)
    }

    fn pp(arena: &Arena, id: ExprId) -> String {
        pretty_print(arena, id, RenderMode::Unicode).render()
    }

    fn pp_ascii(arena: &Arena, id: ExprId) -> String {
        pretty_print(arena, id, RenderMode::Ascii).render()
    }

    // ── Atoms ──────────────────────────────────────────────────────

    #[test]
    fn pretty_integer() {
        let mut a = Arena::new();
        let n = a.int(42);
        assert_eq!(pp(&a, n), "42");
    }

    #[test]
    fn pretty_symbol() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        assert_eq!(pp(&a, x), "x");
    }

    #[test]
    fn pretty_pi() {
        let a = Arena::new();
        assert_eq!(pp(&a, a.pi), "π");
        assert_eq!(pp_ascii(&a, a.pi), "pi");
    }

    // ── Fractions ──────────────────────────────────────────────────

    #[test]
    fn pretty_fraction_half() {
        let mut a = Arena::new();
        let half = a.rational(1, 2);
        let s = pp(&a, half);
        // Should be a stacked fraction:
        //  1
        // ━━━
        //  2
        assert!(
            s.contains('━'),
            "should use heavy bar for outer fraction: {s}"
        );
        assert!(s.lines().count() == 3, "fraction should be 3 lines: {s}");
    }

    #[test]
    fn pretty_fraction_ascii() {
        let mut a = Arena::new();
        let half = a.rational(1, 2);
        let s = pp_ascii(&a, half);
        assert!(s.contains('-'), "ASCII fraction should use dashes: {s}");
        assert!(s.lines().count() == 3, "fraction should be 3 lines: {s}");
    }

    // ── Powers ─────────────────────────────────────────────────────

    #[test]
    fn pretty_power_safe_superscript() {
        // x^5 should use Unicode superscript ⁵ (EAW Neutral, safe)
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let five = a.int(5);
        let x5 = a.pow(x, five);
        let s = pp(&a, x5);
        assert!(s.contains('⁵'), "x^5 should use superscript ⁵: {s}");
    }

    #[test]
    fn pretty_power_unsafe_uses_2d() {
        // x^2 should NOT use Unicode superscript ² (EAW Ambiguous)
        // Instead should use 2D layout
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let s = pp(&a, x2);
        assert!(
            s.lines().count() == 2,
            "x^2 should use 2D superscript (2 lines), got: {s}"
        );
    }

    #[test]
    fn pretty_sqrt() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let half = a.rational(1, 2);
        let sqrt_x = a.pow(x, half);
        let s = pp(&a, sqrt_x);
        assert!(s.contains('√'), "sqrt should contain √: {s}");
    }

    // ── Addition ───────────────────────────────────────────────────

    #[test]
    fn pretty_simple_sum() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let sum = a.add(&[x, y]);
        let s = pp(&a, sum);
        assert!(s.contains('+'), "sum should contain +: {s}");
    }

    #[test]
    fn pretty_sum_with_fraction() {
        // x + 1/2 — the x should align with the fraction bar
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let half = a.rational(1, 2);
        let sum = a.add(&[x, half]);
        let s = pp(&a, sum);
        let lines: Vec<&str> = s.lines().collect();
        assert_eq!(lines.len(), 3, "sum with fraction should be 3 lines: {s}");
        // The middle line (baseline) should contain both x and the fraction bar.
        assert!(
            lines[1].contains('x') || lines[1].contains('+'),
            "baseline should have x or +: {s}"
        );
    }

    // ── Multiplication ─────────────────────────────────────────────

    #[test]
    fn pretty_product() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let prod = a.mul(&[x, y]);
        let s = pp(&a, prod);
        assert!(
            s.contains('·') || s.contains('*'),
            "product should contain multiplication: {s}"
        );
    }

    // ── Functions ──────────────────────────────────────────────────

    #[test]
    fn pretty_sin() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let sin_x = a.sin(x);
        assert_eq!(pp(&a, sin_x), "sin(x)");
    }

    #[test]
    fn pretty_gamma() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let gx = a.gamma(x);
        assert_eq!(pp(&a, gx), "Γ(x)");
        assert_eq!(pp_ascii(&a, gx), "Gamma(x)");
    }

    #[test]
    fn pretty_lambertw() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let wx = a.lambertw(x);
        assert_eq!(pp(&a, wx), "W(x)");
    }

    // ── Abs ────────────────────────────────────────────────────────

    #[test]
    fn pretty_abs() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let abs_x = a.abs(x);
        let s = pp(&a, abs_x);
        assert!(s.contains('│'), "abs should contain │: {s}");
    }

    // ── Neg ────────────────────────────────────────────────────────

    #[test]
    fn pretty_neg() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let neg_x = a.neg(x);
        let s = pp(&a, neg_x);
        assert!(s.starts_with('-'), "neg should start with -: {s}");
    }

    // ── Floor / Ceiling ────────────────────────────────────────────

    #[test]
    fn pretty_floor() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let fx = a.floor(x);
        let s = pp(&a, fx);
        assert!(s.contains('⌊') && s.contains('⌋'), "floor: {s}");
    }

    #[test]
    fn pretty_ceiling() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let cx = a.ceiling(x);
        let s = pp(&a, cx);
        assert!(s.contains('⌈') && s.contains('⌉'), "ceiling: {s}");
    }

    // ── Compound expressions ───────────────────────────────────────

    #[test]
    fn pretty_fraction_expression() {
        // (x^2 + 1) / (x - 1) — should render as stacked fraction
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let one = a.one;
        let numer = a.add(&[x2, one]);
        let x_minus_1 = a.sub(x, one);
        let neg_one = a.neg_one;
        let x_m1_pow = a.pow(x_minus_1, neg_one);
        let expr = a.mul(&[numer, x_m1_pow]);
        let s = pp(&a, expr);
        // Should be multi-line with a fraction bar.
        assert!(
            s.lines().count() >= 3,
            "fraction expression should be multi-line: {s}"
        );
    }

    #[test]
    fn pretty_factorial() {
        let mut a = Arena::new();
        let n = sym(&mut a, "n");
        let nf = a.factorial(n);
        assert_eq!(pp(&a, nf), "n!");
    }

    // ── 0.2 nodes ──────────────────────────────────────────────────────────

    #[test]
    fn pretty_named_constants() {
        let a = Arena::new();
        assert_eq!(pp(&a, a.euler_gamma), "γ");
        assert_eq!(pp(&a, a.catalan), "G");
        assert_eq!(pp(&a, a.golden_ratio), "φ");
        assert_eq!(pp_ascii(&a, a.euler_gamma), "EulerGamma");
        assert_eq!(pp_ascii(&a, a.catalan), "Catalan");
        assert_eq!(pp_ascii(&a, a.golden_ratio), "GoldenRatio");
    }

    #[test]
    fn pretty_complex_nodes() {
        let mut a = Arena::new();
        let z = sym(&mut a, "z");
        let re_z = a.intern(ExprNode::Re(z));
        assert_eq!(pp(&a, re_z), "re(z)");
        let arg_z = a.intern(ExprNode::Arg(z));
        assert_eq!(pp_ascii(&a, arg_z), "arg(z)");
        let conj_z = a.intern(ExprNode::Conjugate(z));
        // Unicode: overline above the argument.
        let rendered = pp(&a, conj_z);
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(lines.len(), 2, "{rendered}");
        assert_eq!(lines[0].trim(), "‾");
        assert_eq!(lines[1].trim(), "z");
        assert_eq!(pp_ascii(&a, conj_z), "conjugate(z)");
    }

    #[test]
    fn pretty_special_functions() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let n = sym(&mut a, "n");
        let si = a.intern(ExprNode::Si(x));
        assert_eq!(pp(&a, si), "Si(x)");
        let li = a.intern(ExprNode::Li(x));
        assert_eq!(pp_ascii(&a, li), "li(x)");
        let zeta = a.intern(ExprNode::Zeta(x));
        assert_eq!(pp(&a, zeta), "ζ(x)");
        assert_eq!(pp_ascii(&a, zeta), "zeta(x)");
        let pg = a.intern(ExprNode::Polygamma(n, x));
        let rendered = pp(&a, pg);
        assert!(
            rendered.contains('ψ') && rendered.contains("(n)"),
            "{rendered}"
        );
        assert_eq!(pp_ascii(&a, pg), "polygamma(n, x)");
        let kd = a.intern(ExprNode::KroneckerDelta(n, x));
        assert_eq!(pp(&a, kd), "δ(n,x)");
        assert_eq!(pp_ascii(&a, kd), "KroneckerDelta(n, x)");
    }
}
