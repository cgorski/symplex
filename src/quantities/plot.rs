//! Plots with the unit on the axes.

use std::ops::RangeInclusive;

use super::any::AnyUnit;
use super::columns::Column;
use super::kinds::{Compatible, MeasuredIn, QuantityKind};
use super::quantity::Quantity;
use super::storage::Arithmetic as _;
use super::text;
use super::tuple::{in_one_context, names};
use super::units::Unit;
use crate::base::errors::SymplexError;
use crate::plotting::svg_plot::{Axes, Axis, SeriesStyle, SvgPlotOptions, svg_plot};
use crate::plotting::textplot::{TextAxes, textplot};
use crate::plotting::tikz_plot::{latex_escape, tikz_plot};

/// The most rows [`Quantity::sample`] makes: two columns of 8 MB.  A plot is a
/// few hundred pixels wide.
const MAX_POINTS: usize = 1_000_000;

impl<K: QuantityKind> Quantity<K> {
    /// The values of a formula at evenly spaced places of its one symbol, as
    /// two columns: to be drawn with [`plot_svg`], or written into a table.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; t: Time);
    /// let g = ctx.rational(981, 100) * (METER / SECOND.pow::<2>());
    /// let fall = Length::of(g * t.pow::<2>() / 2);
    ///
    /// let (time, way) = fall.sample(&t, 0.0 * SECOND..=2.0 * SECOND, (SECOND, CENTIMETER), 5)?;
    /// assert_eq!(time.values(), [0.0, 0.5, 1.0, 1.5, 2.0]);
    /// assert_eq!(way.values()[4].round(), 1962.0);
    /// assert_eq!((time.header(), way.header()), ("t [s]".into(), "length [cm]".into()));
    ///
    /// let svg = plot_svg(&time, &[&way.with_title("way")])?;
    /// # assert!(svg.contains("way [cm]"));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// Both ends of the range belong to it.  The places are evenly spaced in
    /// the first of the two `units`, that of the symbol, and the values are
    /// counted in the second.  The columns are called after the symbol and
    /// after the kind of the formula; [`Column::with_title`] gives another
    /// name.  Where the formula has no real value its row is NaN, or infinite,
    /// and a plot has a gap.
    ///
    /// # Errors
    ///
    /// - [`SymplexError::InvalidArgument`] if `var` is no symbol, if the range
    ///   is empty or not finite, and for fewer than 2 or more than 1,000,000
    ///   points.
    /// - [`SymplexError::FreeSymbol`] if the formula has another symbol:
    ///   give it a value with [`subs`](Self::subs) first.
    /// - [`SymplexError::ComputationFailed`] if there is no real value in the
    ///   whole range.
    pub fn sample<X, A, UX, UY>(
        &self,
        var: &Quantity<X>,
        range: RangeInclusive<Quantity<A, f64>>,
        units: (Unit<UX>, Unit<UY>),
        points: usize,
    ) -> Result<(Column<X>, Column<K>), SymplexError>
    where
        X: QuantityKind + MeasuredIn<UX>,
        A: Compatible<X>,
        K: MeasuredIn<UY>,
    {
        const OPERATION: &str = "Quantity::sample";
        let wrong = |why: String| Err(SymplexError::invalid_argument(OPERATION, why));
        in_one_context([&self.value, &var.value], OPERATION)?;
        let name = names(&var, OPERATION)?.concat();
        let (of_x, of_y) = units;
        let ends = [range.start().value, range.end().value];
        let [from, to] = ends.map(|end| as_written(end, &of_x));
        if !(from.is_finite() && to.is_finite() && from < to) {
            let [from, to] = [from, to].map(|x| text::with_unit(x.to_string(), &of_x.to_string()));
            return wrong(format!(
                "the range from {from} to {to} is empty or has no end"
            ));
        }
        if !(2..=MAX_POINTS).contains(&points) {
            return wrong(format!("from 2 to {MAX_POINTS} points, not {points}"));
        }
        // The formula between the numbers in the two columns: the factors of
        // the units are exact there, and no number is converted twice.
        let place = var.value.to_si(&of_x);
        let formula = self.value.subs(&var.value, &place).count_in(&of_y);
        let rows = formula.plot_data(&var.value, from, to, points);
        let mut rows = rows.map_err(|e| match e {
            SymplexError::ComputationFailed { .. } => SymplexError::computation_failed(
                OPERATION,
                format!("`{self}` has no real value between {name} = {from} and {to} {of_x}"),
            ),
            other => other,
        })?;
        // Where a formula ends with the range, as the root of 0.9 mm - x does, the
        // factor of the unit can round to beyond the end: 0.9 · 0.001 > 0.0009.
        // The ends were given in SI units, and there it has its value.
        let last = rows.len() - 1;
        if rows[0].1.is_nan() || rows[last].1.is_nan() {
            let [from, to] = ends;
            let in_si = self.value.count_in(&of_y);
            if let Ok(given) = in_si.plot_data(&var.value, from, to, 2) {
                for (row, (_, y)) in [0, last].into_iter().zip(given) {
                    if rows[row].1.is_nan() {
                        rows[row].1 = y;
                    }
                }
            }
        }
        let (x, y) = rows.into_iter().unzip();
        Ok((
            Column::new(name, of_x.retyped(), x),
            Column::new(kind_in_words::<K>(), of_y.retyped(), y).computed(),
        ))
    }
}

/// The number of units in an end of a range, as it was written.  On the way to
/// SI units and back it loses its last bits: 100 km/h come back as
/// 100.00000000000001, and 0.1 °C, by way of 273.25 K, as 0.10000000000002.
/// So it is the shortest number that is the same quantity in SI units.
fn as_written<K>(si: f64, unit: &Unit<K>) -> f64 {
    let value = si.count_in(unit);
    let is_same = |number: &f64| number.to_si(unit) == si;
    let short = |digits: usize| format!("{value:.digits$e}").parse().unwrap_or(value);
    (0..16)
        .map(short)
        .chain([value, value.next_up(), value.next_down()])
        .find(is_same)
        .unwrap_or(value)
}

/// `electric charge`; nothing for a kind without a name.
fn kind_in_words<K: QuantityKind>() -> String {
    let mut words = String::new();
    for c in K::NAME.chars() {
        if c.is_uppercase() && !words.is_empty() {
            words.push(' ');
        }
        words.extend(c.to_lowercase());
    }
    words
}

/// The points of each curve, in the units of `x` and of the first of `ys`.
fn curves<X: QuantityKind, Y: QuantityKind>(
    operation: &'static str,
    x: &Column<X>,
    ys: &[&Column<Y>],
) -> Result<Vec<Vec<(f64, f64)>>, SymplexError> {
    let wrong = |why: String| Err(SymplexError::invalid_argument(operation, why));
    let Some(first) = ys.first() else {
        return wrong("there is no column to draw".into());
    };
    let unit = first.unit();
    let mut all = Vec::with_capacity(ys.len());
    for (i, y) in ys.iter().enumerate() {
        if y.len() != x.len() {
            let (of_x, of_y) = (x.len(), y.len());
            let (x, y) = (x.header(), y.header());
            return wrong(format!(
                "`{x}` has {of_x} rows, and `{y}` has {of_y}: each row is one point"
            ));
        }
        let points = x.values().iter().copied();
        all.push(match i {
            // As they were measured.
            0 => points.zip(y.values().iter().copied()).collect(),
            _ => points
                .zip(y.iter().map(|q| q.value.count_in(&unit)))
                .collect::<Vec<_>>(),
        });
    }
    let is_point = |(x, y): &(f64, f64)| x.is_finite() && y.is_finite();
    if all.iter().flatten().any(is_point) {
        Ok(all)
    } else {
        wrong("no row has a number in both columns".into())
    }
}

/// The axes around the points, in round numbers of the units; the lengths of
/// the labels that fit are those of a plot 480 pixels wide.
fn axes(curves: &[Vec<(f64, f64)>]) -> Axes {
    let drawn = curves.iter().flatten();
    let drawn = drawn.filter(|(x, y)| x.is_finite() && y.is_finite());
    // Six pixels a character, and two characters between labels.
    let room = |ticks: usize| (480 / 6 / ticks.max(2)).saturating_sub(2);
    Axes {
        x: Axis::of_measurements(drawn.clone().map(|p| p.0), 8, room),
        y: Axis::of_measurements(drawn.map(|p| p.1), 6, |_| usize::MAX),
    }
}

/// What is written along the two axes; `write` makes the text of a unit, and
/// `escape` that of a title.
fn labels<X: QuantityKind, Y: QuantityKind>(
    x: &Column<X>,
    ys: &[&Column<Y>],
    escape: fn(&str) -> String,
    write: impl Fn(AnyUnit) -> String,
) -> [Option<String>; 2] {
    let of_y = ys.first().map(|first| {
        let title = match ys {
            [only] => only.title().to_owned(),
            // Their titles stand in the legend.
            _ => kind_in_words::<Y>(),
        };
        first.headed(&escape(&title), &write(first.unit().into()))
    });
    let of_x = x.headed(&escape(x.title()), &write(x.unit().into()));
    [Some(of_x), of_y]
}

/// Computed columns are lines.  Measured ones have dots, joined in their order
/// if `x` rises or falls all the way: else the lines would cross the picture.
fn styles<X: QuantityKind, Y: QuantityKind>(x: &Column<X>, ys: &[&Column<Y>]) -> Vec<SeriesStyle> {
    let places: Vec<f64> = x
        .values()
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    let in_order = places.is_sorted() || places.iter().rev().is_sorted();
    let style = |y: &&Column<Y>| match (y.is_computed(), in_order) {
        (true, _) => SeriesStyle::Line,
        (false, true) => SeriesStyle::LineAndDots,
        (false, false) => SeriesStyle::Dots,
    };
    ys.iter().map(style).collect()
}

/// Draws columns over another one, as an SVG image with the units on its axes.
///
/// Measured columns and the computed ones of [`Quantity::sample`] go into one
/// plot:
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// let ctx = Context::new();
/// quantities!(ctx; v: Velocity);
/// // Reaction in one second, then braking with 8 m/s².
/// let a = ctx.int(8) * (METER / SECOND.pow::<2>());
/// let way = Length::of(&v * (ctx.int(1) * SECOND) + v.pow::<2>() / (2 * a));
///
/// const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
/// let (speed, computed) = way.sample(&v, 0.0 * KMH..=100.0 * KMH, (KMH, METER), 11)?;
/// let mut measured = vec![f64::NAN; 11]; // a row without a value is a gap
/// (measured[5], measured[10]) = (27.0, 79.5);
/// let measured = Column::new("measured", METER, measured);
///
/// let svg = plot_svg(&speed, &[&computed.with_title("computed"), &measured])?;
/// assert!(svg.contains(">v [km/h]</text>")); // ticks at 0, 20, …, 100
/// assert!(svg.contains(">length [m]</text>"));
/// # Ok::<(), SymplexError>(())
/// ```
///
/// The axes are in the units of the columns; the curves share that of the
/// first.  One curve gives its axis its header, several are named in a legend.
/// What [`Quantity::sample`] and [`LineFit::fitted`](super::LineFit::fitted)
/// computed is a line.  Measurements are dots (a line alone if there are more
/// than 60), and are joined in their order if `x` rises or falls from row to
/// row.  A force and a length in one plot do not compile.
///
/// Numbers that differ by less than about 10⁻¹³ of their size are drawn as one
/// number, because that is their rounding: for times since 1970 in nanoseconds
/// subtract the first one.
///
/// The image is 600 by 400 pixels.  For other pictures take the numbers,
/// [`Column::values`], and the label, [`Column::header`].
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if there is no column to draw, if one has
/// another number of rows than `x`, or if no row has a finite number in both.
pub fn plot_svg<X: QuantityKind, Y: QuantityKind>(
    x: &Column<X>,
    ys: &[&Column<Y>],
) -> Result<String, SymplexError> {
    let curves = curves("plot_svg", x, ys)?;
    let [xlabel, ylabel] = labels(x, ys, str::to_owned, |unit| unit.to_string());
    let axes = axes(&curves);
    let defaults = SvgPlotOptions::default();
    // The labels of the ticks end 8 pixels left of the plot, and the title of
    // the axis takes 20 at the edge.
    let beside = 28.0 + 6.0 * axes.y.longest_label() as f64;
    let options = SvgPlotOptions {
        margin: defaults.margin.max(beside),
        xlabel,
        ylabel,
        styles: styles(x, ys),
        axes: Some(axes),
        ..defaults
    };
    Ok(svg_plot(&named(&curves, ys), &options))
}

/// The curves with their titles, as the drawing functions take them.
fn named<'a, Y: QuantityKind>(
    curves: &'a [Vec<(f64, f64)>],
    ys: &[&'a Column<Y>],
) -> Vec<(&'a [(f64, f64)], &'a str)> {
    let named = curves.iter().zip(ys);
    named
        .map(|(points, y)| (points.as_slice(), y.title()))
        .collect()
}

/// Draws a column over another one with characters, for a terminal.
///
/// ```
/// use symplex::quantities::{kind, plot_text, Column};
///
/// let t = Column::<kind::Time>::parse("t [min]", ["0", "10", "20", "30"])?;
/// let v = Column::<kind::Temperature>::parse("oven [°C]", ["20", "95", "160", "180"])?;
/// let plot = plot_text(&t, &v)?;
/// assert!(plot.contains("oven [°C] over t [min]"));
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// # Errors
///
/// Those of [`plot_svg`].
pub fn plot_text<X: QuantityKind, Y: QuantityKind>(
    x: &Column<X>,
    y: &Column<Y>,
) -> Result<String, SymplexError> {
    let curves = curves("plot_text", x, &[y])?;
    let title: Vec<String> = labels(x, &[y], str::to_owned, |unit| unit.to_string())
        .into_iter()
        .rev()
        .flatten()
        .collect();
    let axes = axes(&curves);
    let axes = TextAxes {
        x: axes.x.in_text(),
        y: axes.y.in_text(),
    };
    let points = curves.concat();
    let title = title.join(" over ");
    Ok(textplot(&points, 60, 21, Some(&title), Some(axes)))
}

/// Draws columns over another one for a LaTeX document: a `tikzpicture` for the
/// package `pgfplots`, with the units on the axes as [`Unit::to_latex`] writes
/// them.
///
/// ```
/// use symplex::quantities::{kind, plot_tikz, Column};
///
/// let t = Column::<kind::Time>::parse("t [s]", ["0", "1", "2"])?;
/// let v = Column::<kind::Velocity>::parse("v [km/h]", ["0", "28", "55"])?;
/// let plot = plot_tikz(&t, &[&v])?;
/// assert!(plot.contains(r"ylabel={v [$\mathrm{km}/\mathrm{h}$]}"));
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// Several curves are named in a legend, as by [`plot_svg`].
///
/// # Errors
///
/// Those of [`plot_svg`].
pub fn plot_tikz<X: QuantityKind, Y: QuantityKind>(
    x: &Column<X>,
    ys: &[&Column<Y>],
) -> Result<String, SymplexError> {
    let curves = curves("plot_tikz", x, ys)?;
    let math = |unit: AnyUnit| match unit.to_latex() {
        none if none.is_empty() => none,
        unit => format!("${unit}$"),
    };
    let [xlabel, ylabel] = labels(x, ys, latex_escape, math);
    let (xlabel, ylabel) = (xlabel.as_deref(), ylabel.as_deref());
    // One curve is named by its axis.
    let mut series = named(&curves, ys);
    if let [(_, name)] = series.as_mut_slice() {
        *name = "";
    }
    let styles = styles(x, ys);
    Ok(tikz_plot(
        &series,
        None,
        xlabel,
        ylabel,
        false,
        false,
        Some(&styles),
    ))
}
