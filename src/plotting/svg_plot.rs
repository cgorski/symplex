//! Self-contained SVG string generation for plotting symbolic expressions.
//!
//! Produces clean, readable SVG markup with axes, grid lines, tick labels,
//! titles, and multiple series support. NaN gaps in data are handled by
//! splitting polylines.

use std::fmt::Write;

use super::textplot::TextAxis;
use crate::base::cast::f64_to_i64;

/// Options controlling the appearance of an SVG plot.
pub struct SvgPlotOptions {
    /// SVG width in pixels (default 600).
    pub width: f64,
    /// SVG height in pixels (default 400).
    pub height: f64,
    /// Margin for axes and labels (default 60).
    pub margin: f64,
    /// Optional plot title.
    pub title: Option<String>,
    /// Optional x-axis label.
    pub xlabel: Option<String>,
    /// Optional y-axis label.
    pub ylabel: Option<String>,
    /// Whether to draw grid lines (default true).
    pub grid: bool,
    /// Colors for each series (cycles if fewer than series count).
    pub colors: Vec<String>,
    /// How each series is drawn; without one (the default) as a line.
    pub styles: Vec<SeriesStyle>,
    /// The axes; without them (the default) they are chosen for a curve.
    pub axes: Option<Axes>,
}

/// How a series is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeriesStyle {
    /// A line.
    Line,
    /// A line, and a dot at each point if there are at most [`MAX_DOTS`]; at a
    /// point between two gaps, where there is no line, in any case.
    LineAndDots,
    /// Dots alone.
    Dots,
}

/// With more points than this the dots, 5 pixels wide, touch on the 480 pixels
/// of the default plot.
const MAX_DOTS: usize = 60;

impl Default for SvgPlotOptions {
    fn default() -> Self {
        Self {
            width: 600.0,
            height: 400.0,
            margin: 60.0,
            title: None,
            xlabel: None,
            ylabel: None,
            grid: true,
            colors: vec![
                "#2266cc".to_string(),
                "#cc4422".to_string(),
                "#22aa44".to_string(),
                "#aa44cc".to_string(),
                "#ccaa22".to_string(),
                "#44aacc".to_string(),
            ],
            styles: Vec::new(),
            axes: None,
        }
    }
}

// ── Heckbert "nice numbers" tick algorithm ─────────────────────────────

/// Compute a "nice" number close to `x`.
///
/// If `round` is true, round to the nearest nice number; otherwise, ceiling.
fn nice_num(x: f64, round: bool) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let exp = x.abs().log10().floor();
    let frac = x.abs() / 10f64.powf(exp);
    let nice = if round {
        if frac < 1.5 {
            1.0
        } else if frac < 3.0 {
            2.0
        } else if frac < 7.0 {
            5.0
        } else {
            10.0
        }
    } else if frac <= 1.0 {
        1.0
    } else if frac <= 2.0 {
        2.0
    } else if frac <= 5.0 {
        5.0
    } else {
        10.0
    };
    nice * 10f64.powf(exp)
}

/// Compute nice axis bounds and tick spacing for a data range.
///
/// Returns `(graph_min, graph_max, tick_step)`.
fn nice_ticks(data_min: f64, data_max: f64, n_ticks: usize) -> (f64, f64, f64) {
    let range = data_max - data_min;
    let steps = n_ticks.max(2) as f64 - 1.0;
    // Even steps between the data ends, computed without forming the
    // range (which overflows for data near ±1.8·10³⁰⁸).
    let plain = || (data_min, data_max, data_max / steps - data_min / steps);
    if !range.is_finite() {
        return plain();
    }
    if range.abs() < 1e-15 {
        // Degenerate: constant data — fabricate a range around the value
        let center = data_min;
        let half = if center.abs() < 1e-15 {
            1.0
        } else {
            center.abs() * 0.1
        };
        return (center - half, center + half, half);
    }
    let nice_range = nice_num(range, false);
    let d = nice_num(nice_range / steps, true);
    if !d.is_finite() {
        return plain();
    }
    if d.abs() < 1e-18 {
        return (data_min, data_max, range);
    }
    let graph_min = (data_min / d).floor() * d;
    let graph_max = (data_max / d).ceil() * d;
    if !(graph_min.is_finite() && graph_max.is_finite() && (graph_max - graph_min).is_finite()) {
        // Rounding outwards to a multiple of the step overflowed.
        return plain();
    }
    (graph_min, graph_max, d)
}

// ── Axes ───────────────────────────────────────────────────────────────

/// The two axes of a plot.
pub struct Axes {
    pub x: Axis,
    pub y: Axis,
}

/// One axis: its ends, and where it has a tick with which label.
pub struct Axis {
    min: f64,
    max: f64,
    ticks: Vec<Tick>,
    /// The power of ten of the last digit that the ends and the middle between
    /// them need; nothing if the ticks are not round.
    last_digit: Option<i32>,
}

struct Tick {
    at: f64,
    label: String,
}

impl Axis {
    /// The axis of a curve of [`svg_plot`].
    fn of_curve(data_min: f64, data_max: f64, n_ticks: usize) -> Self {
        let (min, max, step) = nice_ticks(data_min, data_max, n_ticks);
        let mut ticks = Vec::new();
        let mut at = min;
        while at <= max + step * 0.001 && ticks.len() < 200 {
            let label = fmt_tick(at);
            ticks.push(Tick { at, label });
            at += step;
        }
        Axis {
            min,
            max,
            ticks,
            last_digit: None,
        }
    }

    /// The axis of measurements in some unit.  They may be of any size
    /// (charges of 10⁻¹⁹ C, 101,325 Pa), so nothing here compares with a fixed
    /// number, and the labels have the digits that tell two ticks apart.
    /// `room` is the longest label that fits, as a function of the number of
    /// ticks.
    pub(crate) fn of_measurements(
        values: impl Iterator<Item = f64> + Clone,
        n_ticks: usize,
        room: impl Fn(usize) -> usize,
    ) -> Self {
        let finite = values.filter(|v| v.is_finite());
        let low = finite.clone().fold(f64::INFINITY, f64::min);
        let high = finite.fold(f64::NEG_INFINITY, f64::max);
        let (low, high) = if low <= high { (low, high) } else { (0.0, 1.0) };
        let between = |low: f64, high: f64| {
            let of = |n| Self::with_ticks(low, high, n);
            let fits = |axis: &Axis| axis.longest_label() <= room(axis.ticks.len());
            let mut all = [n_ticks, 5, 3].into_iter().filter_map(of);
            all.find(fits).or_else(|| of(3))
        };
        // One number, or several that differ by their rounding: a tenth of it
        // to each side.  What is too small for that is as good as zero.
        let tenth = low.abs() / 10.0;
        let around = || between(low - tenth, low + tenth).or_else(|| between(-1.0, 1.0));
        let is_large = low.abs().max(high.abs()) > 1e300;
        between(low, high)
            .or_else(|| if is_large { None } else { around() })
            // At the end of the range of an `f64`.
            .unwrap_or_else(|| Self::of_curve(low.min(0.0), high.max(0.0), n_ticks))
    }

    /// Nothing if the ends are too close or too far apart for the arithmetic
    /// of an `f64`.
    fn with_ticks(low: f64, high: f64, n_ticks: usize) -> Option<Self> {
        let intervals = n_ticks.max(2) as f64 - 1.0;
        let step = Step::near((high - low) / intervals)?;
        // A value that is a tick but for its rounding is one: 100.00000000000001
        // km/h must not ask for an axis up to 120.
        let slack = 1e-9;
        let first = (low / step.times(1.0) + slack).floor();
        let last = (high / step.times(1.0) - slack).ceil();
        let (min, max) = (step.times(first), step.times(last));
        // The ends as whole numbers of the last digit.  Beyond 10¹⁴ the rounding
        // of a tick, a few units in the 16th digit, would come near to it.
        let [from, to] = [first, last].map(|count| count * step.digit);
        let is_exact = from.abs().max(to.abs()) < 1e14;
        if !(is_exact && first < last && min.is_finite() && max.is_finite()) {
            return None;
        }
        let mut places = Vec::new();
        let mut count = first;
        while count <= last {
            places.push(step.times(count));
            count += 1.0;
        }
        let labels = tick_labels(&places, step.power);
        let ticks = places.iter().zip(labels);
        // The middle may lie between two ticks, and then it needs a digit more.
        let is_between = (from + to).rem_euclid(2.0) == 1.0;
        Some(Axis {
            min,
            max,
            ticks: ticks.map(|(&at, label)| Tick { at, label }).collect(),
            last_digit: Some(step.power - i32::from(is_between)),
        })
    }

    /// The same axis for a plot in text.
    pub(crate) fn in_text(&self) -> TextAxis {
        let places = [self.min, self.min / 2.0 + self.max / 2.0, self.max];
        let labels = self.last_digit.map(|power| tick_labels(&places, power));
        let labels = labels.and_then(|labels| <[String; 3]>::try_from(labels).ok());
        TextAxis {
            min: self.min,
            max: self.max,
            labels: labels.unwrap_or_else(|| places.map(fmt_tick)),
        }
    }

    pub(crate) fn longest_label(&self) -> usize {
        let lengths = self.ticks.iter().map(|t| t.label.chars().count());
        lengths.max().unwrap_or(0)
    }
}

/// The distance of two ticks, `digit · 10^power` with 1, 2 or 5.
struct Step {
    digit: f64,
    power: i32,
}

impl Step {
    /// The step nearest to `size`, by the limits of [`nice_num`]; nothing if
    /// it is not positive, or so small that some hundred pixels over it are no
    /// `f64`.
    fn near(size: f64) -> Option<Self> {
        let power = i32::try_from(f64_to_i64(size.log10().floor())?).ok()?;
        if !(-304..=307).contains(&power) {
            return None;
        }
        let (digit, power) = match size / 10_f64.powi(power) {
            part if part < 1.5 => (1.0, power),
            part if part < 3.0 => (2.0, power),
            part if part < 7.0 => (5.0, power),
            _ => (1.0, power + 1),
        };
        Some(Step { digit, power })
    }

    /// A multiple.  Divided by 10³ and not multiplied by 0.001, so that three
    /// times 0.1 is 0.3; and with `powf`, because `powi` multiplies its way up
    /// and is off in the 14th digit at 10³⁰⁰.
    fn times(&self, count: f64) -> f64 {
        let ten = 10_f64.powf(f64::from(self.power.abs()));
        if self.power < 0 {
            count * self.digit / ten
        } else {
            count * self.digit * ten
        }
    }
}

/// The labels of ticks that are multiples of a step of size `10^power`: in
/// decimals or in powers of ten, whichever is shorter, and all in one form.
fn tick_labels(places: &[f64], power: i32) -> Vec<String> {
    let decimals = usize::try_from(-power).unwrap_or(0);
    let plain = |at: &f64| format!("{at:.decimals$}");
    let powers = |at: &f64| {
        let own = format!("{at:.14e}");
        let own = own.split_once('e').and_then(|(_, e)| e.parse::<i32>().ok());
        let digits = own.and_then(|own| usize::try_from(own - power).ok());
        format!("{at:.0$e}", digits.unwrap_or(0))
    };
    let zero = |label: String| {
        let is_zero = label.chars().all(|c| matches!(c, '0' | '.' | '-' | 'e'));
        if is_zero { "0".to_owned() } else { label }
    };
    let longest = |labels: &[String]| labels.iter().map(String::len).max().unwrap_or(0);
    let plain: Vec<String> = places.iter().map(plain).map(zero).collect();
    let powers: Vec<String> = places.iter().map(powers).map(zero).collect();
    // Six characters fit beside every axis: `101200`, `0.0005`.
    if longest(&plain) <= longest(&powers).max(6) {
        plain
    } else {
        powers
    }
}

// ── Formatting helpers ─────────────────────────────────────────────────

/// Format a coordinate value to a compact string (1 decimal or integer).
fn fmt_coord(v: f64) -> String {
    if (v - v.round()).abs() < 0.05 {
        format!("{:.0}", v)
    } else {
        format!("{:.1}", v)
    }
}

/// Format a tick label value compactly.
fn fmt_tick(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if v.abs() >= 1e5 || v.abs() < 1e-3 {
        return format!("{:.1e}", v);
    }
    // Try integer first
    if (v - v.round()).abs() < 1e-9 {
        return format!("{:.0}", v);
    }
    // Up to 4 decimal places, strip trailing zeros
    let s = format!("{:.4}", v);
    let s = s.trim_end_matches('0');
    let s = s.trim_end_matches('.');
    s.to_string()
}

/// Escape text for safe embedding in SVG/XML.  A character that XML does not
/// have, not even escaped, becomes a space: a title may come from a file.
fn xml_escape(s: &str) -> String {
    let is_no_xml = |c: char| {
        (c.is_control() && !matches!(c, '\t' | '\n' | '\r')) || matches!(c, '\u{fffe}' | '\u{ffff}')
    };
    s.replace(is_no_xml, " ")
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

// ── Main renderer ──────────────────────────────────────────────────────

/// Render plot data as an SVG string.
///
/// `series` is a slice of `(points, label)` pairs. Each point set is a
/// slice of `(x, y)` values — `NaN` y-values cause line breaks.
pub(crate) fn svg_plot(series: &[(&[(f64, f64)], &str)], opts: &SvgPlotOptions) -> String {
    let mut svg = String::with_capacity(4096);

    let margin = opts.margin;
    let plot_w = opts.width - 2.0 * margin;
    let plot_h = opts.height - 2.0 * margin;

    // ── 1. and 2. Data bounds across all series, and nice ticks ────
    let of_curves;
    let Axes {
        x: x_axis,
        y: y_axis,
    } = match &opts.axes {
        Some(given) => given,
        None => {
            let (x_min, x_max, y_min, y_max) = data_bounds(series);
            of_curves = Axes {
                x: Axis::of_curve(x_min, x_max, 8),
                y: Axis::of_curve(y_min, y_max, 6),
            };
            &of_curves
        }
    };
    let (gx_min, gx_max) = (x_axis.min, x_axis.max);
    let (gy_min, gy_max) = (y_axis.min, y_axis.max);

    // ── 3. Affine transform helpers ────────────────────────────
    // Differences of halves: `gx_max − gx_min` itself overflows for data
    // of both signs near ±1.8·10³⁰⁸ (`exp(x)` on `[690, 720]` printed
    // `NaN` coordinates up to 0.45).
    let x_half_range = gx_max / 2.0 - gx_min / 2.0;
    let y_half_range = gy_max / 2.0 - gy_min / 2.0;
    let sx = if x_half_range > 0.0 {
        plot_w / x_half_range
    } else {
        2.0
    };
    let sy = if y_half_range > 0.0 {
        plot_h / y_half_range
    } else {
        2.0
    };

    let to_svg_x = |x: f64| -> f64 { margin + (x / 2.0 - gx_min / 2.0) * sx };
    let to_svg_y = |y: f64| -> f64 { margin + (gy_max / 2.0 - y / 2.0) * sy };

    // ── 4. SVG header ──────────────────────────────────────────────
    let _ = writeln!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 0 {} {}">"##,
        fmt_coord(opts.width),
        fmt_coord(opts.height),
        fmt_coord(opts.width),
        fmt_coord(opts.height),
    );

    // Background
    let _ = writeln!(
        svg,
        r##"  <rect width="{}" height="{}" fill="white"/>"##,
        fmt_coord(opts.width),
        fmt_coord(opts.height),
    );

    // ── 5. Grid lines ──────────────────────────────────────────────
    if opts.grid {
        emit_grid(
            &mut svg,
            &to_svg_x,
            &to_svg_y,
            &GridParams {
                margin,
                plot_w,
                plot_h,
                x_axis,
                y_axis,
            },
        );
    }

    // ── 6. Axes lines ──────────────────────────────────────────────
    // Plot area border
    let _ = writeln!(
        svg,
        r##"  <rect x="{}" y="{}" width="{}" height="{}" fill="none" stroke="#333" stroke-width="1"/>"##,
        fmt_coord(margin),
        fmt_coord(margin),
        fmt_coord(plot_w),
        fmt_coord(plot_h),
    );

    // Zero lines (if visible)
    if gx_min <= 0.0 && gx_max >= 0.0 {
        let zx = to_svg_x(0.0);
        let _ = writeln!(
            svg,
            r##"  <line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#666" stroke-width="0.8" stroke-dasharray="4,2"/>"##,
            fmt_coord(zx),
            fmt_coord(margin),
            fmt_coord(zx),
            fmt_coord(margin + plot_h),
        );
    }
    if gy_min <= 0.0 && gy_max >= 0.0 {
        let zy = to_svg_y(0.0);
        let _ = writeln!(
            svg,
            r##"  <line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#666" stroke-width="0.8" stroke-dasharray="4,2"/>"##,
            fmt_coord(margin),
            fmt_coord(zy),
            fmt_coord(margin + plot_w),
            fmt_coord(zy),
        );
    }

    // ── 7. Tick marks and labels ───────────────────────────────────
    emit_x_ticks(&mut svg, &to_svg_x, margin, plot_h, x_axis);
    emit_y_ticks(&mut svg, &to_svg_y, margin, y_axis);

    // ── 8. Series polylines ────────────────────────────────────────
    for (i, (points, label)) in series.iter().enumerate() {
        let color = if opts.colors.is_empty() {
            "#2266cc"
        } else {
            &opts.colors[i % opts.colors.len()]
        };
        let style = opts.styles.get(i).copied().unwrap_or(SeriesStyle::Line);
        if style != SeriesStyle::Dots {
            emit_series(&mut svg, points, color, label, &to_svg_x, &to_svg_y);
        }
        if style != SeriesStyle::Line {
            emit_dots(&mut svg, points, color, style, &to_svg_x, &to_svg_y);
        }
    }

    // ── 9. Legend (if multiple series) ──────────────────────────────
    if series.len() > 1 {
        emit_legend(&mut svg, series, opts, &to_svg_x, &to_svg_y);
    }

    // ── 10. Title, xlabel, ylabel ──────────────────────────────────
    if let Some(ref title) = opts.title {
        let _ = writeln!(
            svg,
            r##"  <text x="{}" y="{}" text-anchor="middle" font-size="16" font-family="sans-serif" font-weight="bold">{}</text>"##,
            fmt_coord(opts.width / 2.0),
            fmt_coord(margin * 0.5),
            xml_escape(title),
        );
    }
    if let Some(ref xlabel) = opts.xlabel {
        let _ = writeln!(
            svg,
            r##"  <text x="{}" y="{}" text-anchor="middle" font-size="12" font-family="sans-serif">{}</text>"##,
            fmt_coord(opts.width / 2.0),
            fmt_coord(opts.height - 5.0),
            xml_escape(xlabel),
        );
    }
    if let Some(ref ylabel) = opts.ylabel {
        let _ = writeln!(
            svg,
            r##"  <text x="{}" y="{}" text-anchor="middle" font-size="12" font-family="sans-serif" transform="rotate(-90,{},{})">{}</text>"##,
            fmt_coord(15.0),
            fmt_coord(opts.height / 2.0),
            fmt_coord(15.0),
            fmt_coord(opts.height / 2.0),
            xml_escape(ylabel),
        );
    }

    // ── 11. Close SVG ──────────────────────────────────────────────
    svg.push_str("</svg>\n");
    svg
}

// ── Internal helpers ───────────────────────────────────────────────────

/// Compute data bounds across all series, skipping NaN values.
fn data_bounds(series: &[(&[(f64, f64)], &str)]) -> (f64, f64, f64, f64) {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;

    for (points, _) in series {
        for &(x, y) in *points {
            if x.is_finite() {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
            }
            if y.is_finite() {
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
        }
    }

    // Fallback for empty data
    if !x_min.is_finite() || !x_max.is_finite() {
        x_min = 0.0;
        x_max = 1.0;
    }
    if !y_min.is_finite() || !y_max.is_finite() {
        y_min = 0.0;
        y_max = 1.0;
    }
    // Ensure non-degenerate
    if (x_max - x_min).abs() < 1e-15 {
        x_min -= 0.5;
        x_max += 0.5;
    }
    if (y_max - y_min).abs() < 1e-15 {
        y_min -= 0.5;
        y_max += 0.5;
    }
    (x_min, x_max, y_min, y_max)
}

/// Parameters for grid rendering, bundled to avoid too many function arguments.
struct GridParams<'a> {
    margin: f64,
    plot_w: f64,
    plot_h: f64,
    x_axis: &'a Axis,
    y_axis: &'a Axis,
}

/// Emit grid lines.
fn emit_grid(
    svg: &mut String,
    to_svg_x: &dyn Fn(f64) -> f64,
    to_svg_y: &dyn Fn(f64) -> f64,
    g: &GridParams<'_>,
) {
    svg.push_str("  <!-- grid -->\n");

    // Vertical grid lines
    for tick in &g.x_axis.ticks {
        let sx = to_svg_x(tick.at);
        if sx >= g.margin - 0.5 && sx <= g.margin + g.plot_w + 0.5 {
            let _ = writeln!(
                svg,
                r##"  <line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#ddd" stroke-width="0.5"/>"##,
                fmt_coord(sx),
                fmt_coord(g.margin),
                fmt_coord(sx),
                fmt_coord(g.margin + g.plot_h),
            );
        }
    }

    // Horizontal grid lines
    for tick in &g.y_axis.ticks {
        let sy = to_svg_y(tick.at);
        if sy >= g.margin - 0.5 && sy <= g.margin + g.plot_h + 0.5 {
            let _ = writeln!(
                svg,
                r##"  <line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#ddd" stroke-width="0.5"/>"##,
                fmt_coord(g.margin),
                fmt_coord(sy),
                fmt_coord(g.margin + g.plot_w),
                fmt_coord(sy),
            );
        }
    }
}

/// Emit x-axis tick marks and labels.
fn emit_x_ticks(
    svg: &mut String,
    to_svg_x: &dyn Fn(f64) -> f64,
    margin: f64,
    plot_h: f64,
    axis: &Axis,
) {
    svg.push_str("  <!-- x ticks -->\n");
    let bottom = margin + plot_h;
    for tick in &axis.ticks {
        let sx = to_svg_x(tick.at);
        // Tick mark
        let _ = writeln!(
            svg,
            r##"  <line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#333" stroke-width="1"/>"##,
            fmt_coord(sx),
            fmt_coord(bottom),
            fmt_coord(sx),
            fmt_coord(bottom + 5.0),
        );
        // Label
        let _ = writeln!(
            svg,
            r##"  <text x="{}" y="{}" text-anchor="middle" font-size="10" font-family="sans-serif" fill="#333">{}</text>"##,
            fmt_coord(sx),
            fmt_coord(bottom + 16.0),
            xml_escape(&tick.label),
        );
    }
}

/// Emit y-axis tick marks and labels.
fn emit_y_ticks(svg: &mut String, to_svg_y: &dyn Fn(f64) -> f64, margin: f64, axis: &Axis) {
    svg.push_str("  <!-- y ticks -->\n");
    for tick in &axis.ticks {
        let sy = to_svg_y(tick.at);
        // Tick mark
        let _ = writeln!(
            svg,
            r##"  <line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#333" stroke-width="1"/>"##,
            fmt_coord(margin - 5.0),
            fmt_coord(sy),
            fmt_coord(margin),
            fmt_coord(sy),
        );
        // Label
        let _ = writeln!(
            svg,
            r##"  <text x="{}" y="{}" text-anchor="end" font-size="10" font-family="sans-serif" fill="#333">{}</text>"##,
            fmt_coord(margin - 8.0),
            fmt_coord(sy + 3.5),
            xml_escape(&tick.label),
        );
    }
}

/// Emit a single series as one or more `<polyline>` elements, breaking at NaN gaps.
fn emit_series(
    svg: &mut String,
    points: &[(f64, f64)],
    color: &str,
    label: &str,
    to_svg_x: &dyn Fn(f64) -> f64,
    to_svg_y: &dyn Fn(f64) -> f64,
) {
    // Collect segments (runs of finite points)
    let segments = split_nan_segments(points);
    if segments.is_empty() {
        return;
    }

    // Two hyphens end a comment.
    let name = xml_escape(label).replace('-', "\u{2010}");
    let _ = writeln!(svg, "  <!-- series: {name} -->");

    for seg in &segments {
        if seg.is_empty() {
            continue;
        }
        let mut pts_str = String::with_capacity(seg.len() * 16);
        for (i, &(x, y)) in seg.iter().enumerate() {
            if i > 0 {
                pts_str.push(' ');
            }
            let _ = write!(
                pts_str,
                "{},{}",
                fmt_coord(to_svg_x(x)),
                fmt_coord(to_svg_y(y))
            );
        }
        let _ = writeln!(
            svg,
            r##"  <polyline points="{}" fill="none" stroke="{}" stroke-width="2" stroke-linejoin="round"/>"##,
            pts_str,
            xml_escape(color),
        );
    }
}

/// Emit the dots of a series; see [`SeriesStyle`].
fn emit_dots(
    svg: &mut String,
    points: &[(f64, f64)],
    color: &str,
    style: SeriesStyle,
    to_svg_x: &dyn Fn(f64) -> f64,
    to_svg_y: &dyn Fn(f64) -> f64,
) {
    let segments = split_nan_segments(points);
    let all =
        style == SeriesStyle::Dots || segments.iter().map(Vec::len).sum::<usize>() <= MAX_DOTS;
    for segment in segments.iter().filter(|s| all || s.len() == 1) {
        for &(x, y) in segment {
            let _ = writeln!(
                svg,
                r##"  <circle cx="{}" cy="{}" r="2.5" fill="{}"/>"##,
                fmt_coord(to_svg_x(x)),
                fmt_coord(to_svg_y(y)),
                xml_escape(color),
            );
        }
    }
}

/// Split a point list into segments separated by NaN y-values.
fn split_nan_segments(points: &[(f64, f64)]) -> Vec<Vec<(f64, f64)>> {
    let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();

    for &(x, y) in points {
        if y.is_finite() && x.is_finite() {
            current.push((x, y));
        } else if !current.is_empty() {
            segments.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

/// Emit a legend box in the corner where it hides the least; the upper right
/// one if there is a choice.
fn emit_legend(
    svg: &mut String,
    series: &[(&[(f64, f64)], &str)],
    opts: &SvgPlotOptions,
    to_svg_x: &dyn Fn(f64) -> f64,
    to_svg_y: &dyn Fn(f64) -> f64,
) {
    let line_h = 18.0;
    // Six pixels for a character of size 11, on average.
    let longest = series.iter().map(|(_, label)| label.chars().count()).max();
    let box_w = (42.0 + 6.0 * longest.unwrap_or(0) as f64).max(120.0);
    let box_h = series.len() as f64 * line_h + 10.0;
    let near = opts.margin + 10.0;
    let right = opts.width - near - box_w;
    let low = opts.height - near - box_h;
    // The points, and seven places on the way from each to the next: two far
    // points can have a line through the box between them.
    let hidden = |&(bx, by): &(f64, f64)| {
        let covers = |x: f64, y: f64| {
            (bx..=bx + box_w).contains(&to_svg_x(x)) && (by..=by + box_h).contains(&to_svg_y(y))
        };
        let pairs = series.iter().flat_map(|(points, _)| points.windows(2));
        let covered = pairs.map(|pair| {
            let [(x0, y0), (x1, y1)] = *pair else {
                return 0;
            };
            let places = (0..=8).map(|k| f64::from(k) / 8.0);
            let on_the_way = |t: &f64| covers(x0 + t * (x1 - x0), y0 + t * (y1 - y0));
            places.filter(on_the_way).count()
        });
        covered.sum::<usize>()
    };
    let corners = [(right, near), (near, near), (right, low), (near, low)];
    let best = corners.into_iter().min_by_key(hidden);
    let (bx, by) = best.unwrap_or((right, near));

    let _ = writeln!(
        svg,
        r##"  <rect x="{}" y="{}" width="{}" height="{}" fill="white" fill-opacity="0.85" stroke="#999" stroke-width="0.5" rx="3"/>"##,
        fmt_coord(bx),
        fmt_coord(by),
        fmt_coord(box_w),
        fmt_coord(box_h),
    );

    for (i, (_, label)) in series.iter().enumerate() {
        let color = if opts.colors.is_empty() {
            "#2266cc"
        } else {
            &opts.colors[i % opts.colors.len()]
        };
        let ly = by + 8.0 + (i as f64) * line_h + line_h * 0.5;
        // Color swatch: a line, or a dot
        if opts.styles.get(i) == Some(&SeriesStyle::Dots) {
            let _ = writeln!(
                svg,
                r##"  <circle cx="{}" cy="{}" r="2.5" fill="{}"/>"##,
                fmt_coord(bx + 18.0),
                fmt_coord(ly),
                xml_escape(color),
            );
        } else {
            let _ = writeln!(
                svg,
                r##"  <line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" stroke-width="3"/>"##,
                fmt_coord(bx + 8.0),
                fmt_coord(ly),
                fmt_coord(bx + 28.0),
                fmt_coord(ly),
                xml_escape(color),
            );
        }
        // Label
        let _ = writeln!(
            svg,
            r##"  <text x="{}" y="{}" font-size="11" font-family="sans-serif" fill="#333">{}</text>"##,
            fmt_coord(bx + 34.0),
            fmt_coord(ly + 4.0),
            xml_escape(label),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_num_rounding() {
        assert!((nice_num(12.0, true) - 10.0).abs() < 1e-10);
        assert!((nice_num(35.0, true) - 50.0).abs() < 1e-10);
        assert!((nice_num(75.0, true) - 100.0).abs() < 1e-10);
    }

    #[test]
    fn nice_ticks_basic() {
        let (gmin, gmax, d) = nice_ticks(0.3, 9.7, 5);
        assert!(gmin <= 0.3);
        assert!(gmax >= 9.7);
        assert!(d > 0.0);
    }

    #[test]
    fn nice_ticks_degenerate() {
        let (gmin, gmax, d) = nice_ticks(5.0, 5.0, 5);
        assert!(gmin < gmax);
        assert!(d > 0.0);
    }

    #[test]
    fn split_nan_segments_basic() {
        let pts = vec![(0.0, 1.0), (1.0, 2.0), (2.0, f64::NAN), (3.0, 4.0)];
        let segs = split_nan_segments(&pts);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].len(), 2);
        assert_eq!(segs[1].len(), 1);
    }

    #[test]
    fn svg_basic_structure() {
        let pts: Vec<(f64, f64)> = (0..10)
            .map(|i| {
                let x = i as f64 * 0.1;
                (x, x.sin())
            })
            .collect();
        let series = vec![(pts.as_slice(), "sin(x)")];
        let opts = SvgPlotOptions::default();
        let svg = svg_plot(&series, &opts);
        assert!(svg.contains("<svg"));
        assert!(svg.contains("</svg>"));
        assert!(svg.contains("<polyline"));
    }

    #[test]
    fn svg_multi_series() {
        let pts1: Vec<(f64, f64)> = (0..5).map(|i| (i as f64, (i as f64).sin())).collect();
        let pts2: Vec<(f64, f64)> = (0..5).map(|i| (i as f64, (i as f64).cos())).collect();
        let series = vec![(pts1.as_slice(), "sin(x)"), (pts2.as_slice(), "cos(x)")];
        let opts = SvgPlotOptions::default();
        let svg = svg_plot(&series, &opts);
        let polyline_count = svg.matches("<polyline").count();
        assert!(
            polyline_count >= 2,
            "expected at least 2 polylines, got {polyline_count}"
        );
    }

    #[test]
    fn svg_with_title() {
        let pts: Vec<(f64, f64)> = vec![(0.0, 0.0), (1.0, 1.0)];
        let series = vec![(pts.as_slice(), "line")];
        let opts = SvgPlotOptions {
            title: Some("Test Title".to_string()),
            xlabel: Some("X".to_string()),
            ylabel: Some("Y".to_string()),
            ..Default::default()
        };
        let svg = svg_plot(&series, &opts);
        assert!(svg.contains("Test Title"));
    }

    #[test]
    fn fmt_tick_values() {
        assert_eq!(fmt_tick(0.0), "0");
        assert_eq!(fmt_tick(3.0), "3");
        assert_eq!(fmt_tick(1.5), "1.5");
    }

    #[test]
    fn xml_escape_works() {
        assert_eq!(xml_escape("a<b>c"), "a&lt;b&gt;c");
        assert_eq!(xml_escape("a&b"), "a&amp;b");
    }

    /// Data spanning almost the whole `f64` range (`exp(x)` near 709.78,
    /// both signs near 1.8·10³⁰⁸) gives finite coordinates and ticks.
    /// Before, the tick range rounded up to `inf` and every polyline
    /// coordinate was `NaN`.
    #[test]
    fn huge_data_gives_finite_coordinates() {
        for pts in [
            vec![
                (690.0, 690f64.exp()),
                (700.0, 700f64.exp()),
                (709.7, 709.7f64.exp()),
            ],
            vec![(0.0, -1.7e308), (1.0, 1.7e308)],
            vec![(-1.7e308, 0.0), (1.7e308, 1.0)],
        ] {
            let svg = svg_plot(&[(pts.as_slice(), "f")], &SvgPlotOptions::default());
            assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
            let line = svg.lines().find(|l| l.contains("<polyline")).unwrap();
            assert_eq!(line.matches(',').count(), pts.len());
        }
        let (lo, hi, d) = nice_ticks(-1.7e308, 1.7e308, 6);
        assert!(lo.is_finite() && hi.is_finite() && d.is_finite() && d > 0.0);
    }

    #[test]
    fn data_bounds_skips_nan() {
        let pts: Vec<(f64, f64)> = vec![(0.0, 1.0), (1.0, f64::NAN), (2.0, 3.0)];
        let series = vec![(pts.as_slice(), "test")];
        let (x_min, x_max, y_min, y_max) = data_bounds(&series);
        assert!((x_min - 0.0).abs() < 1e-10);
        assert!((x_max - 2.0).abs() < 1e-10);
        assert!((y_min - 1.0).abs() < 1e-10);
        assert!((y_max - 3.0).abs() < 1e-10);
    }
}
