//! A line through measurements, with the units of its slope and intercept.

use std::fmt;
use std::marker::PhantomData;

use num_bigint::BigInt;
use num_traits::Zero as _;

use super::columns::Column;
use super::dim::DimDiv;
use super::kinds::{Compatible, OneZero, QuantityKind, SubKind};
use super::quantity::Quantity;
use super::storage::Arithmetic as _;
use super::text::{self, Style};
use super::units::Unit;
use crate::base::dimension::write_dim;
use crate::base::errors::{Degeneracy, SymplexError};
use crate::base::numeric::ratio_to_f64;
use crate::domains::stats::data::Q;
use crate::domains::stats::regression::sqrt_to_f64;

const OPERATION: &str = "fit_line";

/// The slope of a `Y` over an `X`.
type Slope<X, Y> =
    Quantity<<<Y as QuantityKind>::Dim as DimDiv<<X as QuantityKind>::Dim>>::Out, f64>;
/// The difference of two `Y`.
type Difference<Y> = Quantity<<Y as SubKind<Y>>::Out, f64>;

/// The straight line through measurements that [`fit_line`] finds.
///
/// What it knows are quantities: over a time, the [`slope`](Self::slope) of a
/// length is a velocity.
pub struct LineFit<X, Y> {
    rows: usize,
    /// In SI units, as all that follows.
    slope: f64,
    slope_error: f64,
    /// At the zero of `X`.  Over a scale with a zero of its own it is that of
    /// the unit of the column, and nobody can ask for it.
    intercept: f64,
    residual_error: f64,
    r_squared: f64,
    mean_x: f64,
    mean_y: f64,
    /// The unit in which `Y` was measured.
    unit: Unit<Y>,
    kinds: PhantomData<fn(X) -> Y>,
}

/// The straight line `y = intercept + slope·x` with the smallest sum of
/// squares of the distances in `y`.
///
/// ```
/// use symplex::quantities::{unit::*, *};
///
/// let t = Column::<kind::Time>::parse("time [s]", ["0", "1", "2", "3"])?;
/// let s = Column::<kind::Length>::parse("distance [km]", ["1", "3.1", "4.9", "7"])?;
/// let fit = fit_line(&t, &s)?;
///
/// let v = Velocity::of(fit.slope()); // `Acceleration::of` does not compile
/// assert_eq!(format!("{v:.0}"), "1980 m/s");
/// assert_eq!(format!("{:.0}", fit.slope_error()), "42 m/s");
/// assert_eq!(format!("{:.2}", fit.intercept().in_unit(KILOMETER)), "1.03");
/// assert_eq!(format!("{:.4}", fit.r_squared()), "0.9991");
/// // Where is it after a minute?
/// assert_eq!(format!("{:.1}", fit.at(1.0 * MINUTE)), "119830.0 m");
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// **Temperatures** may stand on both axes, because a slope is made of
/// differences: °C and K give the same line.  Zero is another place on each
/// scale, though, so a line *over* a temperature has no
/// [`intercept`](LineFit::intercept); ask for the value [`at`](LineFit::at) the
/// temperature that you mean.
///
/// ```
/// use symplex::quantities::{unit::*, *};
///
/// // A platinum thermometer.
/// let t = Column::<kind::Temperature>::parse("T [°C]", ["0", "50", "100"])?;
/// let r = Column::<kind::Resistance>::parse("R [ohm]", ["100", "119.4", "138.5"])?;
/// let fit = fit_line(&t, &r)?;
/// let r0 = fit.at(0.0 * CELSIUS);
/// assert_eq!(format!("{r0:.2}"), "100.05 Ω");
/// assert_eq!(format!("{:.3}", fit.slope()), "0.385 kg·m²/(s³·A²·K)"); // ohm per kelvin
/// assert_eq!(format!("{:.3}", fit.slope().in_unit(OHM / KELVINS)), "0.385");
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// **A sensor that always reads the same** has a line too.  Its slope and the
/// errors are zero, and [`r_squared`](LineFit::r_squared) is NaN.
///
/// Quantities that are already in a program become a column with
/// [`Column::from_quantities`].
///
/// The formulas are those of
/// [`simple_linear_regression`](crate::stats::regression::simple_linear_regression),
/// and so are the results: the sums are formed exactly, and only the results are
/// rounded, so that large numbers with small differences (times since 1970,
/// say) lose nothing.  100,000 rows take a few hundredths of a second.  For
/// weights, several columns or tests of significance take that module, with
/// [`Column::values`]; for a curve that becomes a line, make columns of the
/// logarithms or squares first.
///
/// # Errors
///
/// - [`SymplexError::InvalidArgument`] if the columns have different lengths
///   or fewer than three rows (through two points every line is perfect), or if
///   a number is NaN or infinite.
/// - [`SymplexError::DegenerateData`] if `x` has the same number in every row:
///   over a single point there is no slope.
/// - [`SymplexError::ComputationFailed`] if a result is beyond the range of an
///   `f64`.
pub fn fit_line<X: QuantityKind, Y: QuantityKind>(
    x: &Column<X>,
    y: &Column<Y>,
) -> Result<LineFit<X, Y>, SymplexError> {
    let wrong = |why: String| Err(SymplexError::invalid_argument(OPERATION, why));
    let rows = x.len();
    if rows != y.len() {
        let (x, y, of_y) = (x.header(), y.header(), y.len());
        return wrong(format!(
            "`{x}` has {rows} rows, and `{y}` has {of_y}: each row is one point"
        ));
    }
    if rows < 3 {
        return wrong(format!(
            "a line through measurements takes three rows or more, not {rows}"
        ));
    }
    let (of_x, of_y) = (Wholes::read(x)?, Wholes::read(y)?);
    let (mean_x, spread_x) = of_x.mean_and_spread();
    let (mean_y, spread_y) = of_y.mean_and_spread();
    if spread_x.is_zero() {
        let header = x.header();
        let why = format!(
            "every row of `{header}` has the same number: over a single point there is no slope"
        );
        let kind = Degeneracy::Collinear;
        return Err(SymplexError::degenerate(OPERATION, kind, why));
    }

    // The textbook, in the units of the columns.
    let common = of_x.common_spread(&of_y);
    let slope = &common / &spread_x;
    let explained = &common * &common / &spread_x;
    let variance = (&spread_y - &explained) / Q::from_integer(BigInt::from(rows - 2));
    let intercept = &mean_y - &slope * &mean_x;

    let nearest = |q: &Q| {
        ratio_to_f64(q).ok_or_else(|| {
            SymplexError::computation_failed(OPERATION, "a result is beyond the range of an f64")
        })
    };
    let (unit_x, unit_y) = (x.unit(), y.unit());
    // A step of one unit, without the zero of its scale.
    let step = |value: f64| value * unit_y.fast().up / unit_y.fast().down;
    let per_step = |value: f64| step(value) * unit_x.fast().down / unit_x.fast().up;
    let fit = LineFit {
        rows,
        slope: per_step(nearest(&slope)?),
        slope_error: per_step(sqrt_to_f64(OPERATION, &(&variance / &spread_x))?),
        intercept: nearest(&intercept)?.to_si(&unit_y),
        residual_error: step(sqrt_to_f64(OPERATION, &variance)?),
        r_squared: if spread_y.is_zero() {
            f64::NAN
        } else {
            nearest(&(&explained / &spread_y))?
        },
        mean_x: nearest(&mean_x)?.to_si(&unit_x),
        mean_y: nearest(&mean_y)?.to_si(&unit_y),
        unit: unit_y,
        kinds: PhantomData,
    };
    if [
        fit.slope,
        fit.slope_error,
        fit.intercept,
        fit.residual_error,
        fit.mean_x,
        fit.mean_y,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        Ok(fit)
    } else {
        Err(SymplexError::computation_failed(
            OPERATION,
            "a result in SI units is beyond the range of an f64",
        ))
    }
}

impl<X: QuantityKind, Y: QuantityKind> LineFit<X, Y> {
    /// How much `y` grows with `x`: a `Y` per `X`, a product without a name.
    #[must_use]
    pub fn slope(&self) -> Slope<X, Y>
    where
        Y::Dim: DimDiv<X::Dim>,
    {
        Quantity::raw(self.slope)
    }

    /// The standard error of the slope.
    #[must_use]
    pub fn slope_error(&self) -> Slope<X, Y>
    where
        Y::Dim: DimDiv<X::Dim>,
    {
        Quantity::raw(self.slope_error)
    }

    /// The value of the line where `x` is zero.
    ///
    /// Over a temperature it does not compile, because 0 °C and 0 K are two
    /// places: write `fit.at(0.0 * CELSIUS)`.
    #[must_use]
    pub fn intercept(&self) -> Quantity<Y, f64>
    where
        X: OneZero,
    {
        Quantity::raw(self.intercept)
    }

    /// The standard error of the intercept.
    #[must_use]
    pub fn intercept_error(&self) -> Difference<Y>
    where
        X: OneZero,
        Y: SubKind<Y>,
    {
        Quantity::raw(self.error_at_si(0.0))
    }

    /// The value of the line at `x`.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, *};
    ///
    /// let load = Column::<kind::Force>::parse("F [N]", ["0", "10", "20", "30"])?;
    /// let length = Column::<kind::Length>::parse("l [mm]", ["80", "84", "89", "93"])?;
    /// let l = fit_line(&load, &length)?.at(25.0 * NEWTON);
    /// assert_eq!(format!("{:.1} mm", l.in_unit(MILLIMETER)), "90.9 mm");
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    #[must_use]
    pub fn at<A: Compatible<X>>(&self, x: Quantity<A, f64>) -> Quantity<Y, f64> {
        Quantity::raw(self.at_si(x.value))
    }

    /// The standard error of the line at `x`: how far the line itself may be
    /// off there.  It is smallest in the middle of the measurements.  A single
    /// new measurement scatters around the line by
    /// [`residual_error`](Self::residual_error) besides.
    #[must_use]
    pub fn error_at<A: Compatible<X>>(&self, x: Quantity<A, f64>) -> Difference<Y>
    where
        Y: SubKind<Y>,
    {
        Quantity::raw(self.error_at_si(x.value))
    }

    /// The scatter of the measurements around the line: their standard
    /// deviation from it, with two fewer than the number of rows as divisor.
    #[must_use]
    pub fn residual_error(&self) -> Difference<Y>
    where
        Y: SubKind<Y>,
    {
        Quantity::raw(self.residual_error)
    }

    /// The share of the spread of `y` that the line explains, from 0 to 1: the
    /// square of the coefficient of correlation.  NaN if every `y` is the same:
    /// there is no spread to have a share of.
    #[must_use]
    pub fn r_squared(&self) -> f64 {
        self.r_squared
    }

    /// The line as a column beside `x`, in the unit in which `y` was measured,
    /// to be drawn or written with the measurements.
    ///
    /// ```
    /// use symplex::quantities::*;
    ///
    /// let t = Column::<kind::Time>::parse("t [s]", ["0", "1", "2", "3"])?;
    /// let v = Column::<kind::Velocity>::parse("v [km/h]", ["0", "11", "19", "30"])?;
    /// let line = fit_line(&t, &v)?.fitted(&t);
    /// assert_eq!(line.header(), "line [km/h]");
    /// let svg = plot_svg(&t, &[&v, &line])?;
    /// # assert!(svg.contains("line"));
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    #[must_use]
    pub fn fitted(&self, x: &Column<X>) -> Column<Y> {
        let line = x.iter().map(|x| Quantity::raw(self.at_si(x.value)));
        Column::from_quantities("line", self.unit, line).computed()
    }

    /// From the middle of the measurements: `intercept + slope·x` would lose
    /// digits far from zero.
    fn at_si(&self, x: f64) -> f64 {
        self.mean_y + self.slope * (x - self.mean_x)
    }

    fn error_at_si(&self, x: f64) -> f64 {
        let of_mean = self.residual_error / (self.rows as f64).sqrt();
        of_mean.hypot(self.slope_error * (x - self.mean_x))
    }
}

impl<X, Y> Clone for LineFit<X, Y> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<X, Y> Copy for LineFit<X, Y> {}

impl<X: QuantityKind, Y: QuantityKind> fmt::Debug for LineFit<X, Y> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let per = Y::DIM.checked_div(X::DIM);
        let per = per.map_or("?".into(), |dim| write_dim(dim, Style::Unicode));
        let step = write_dim(Y::DIM, Style::Unicode);
        let show = |value, unit: &str| text::with_unit(text::number(value, None), unit);
        f.debug_struct("LineFit")
            .field("rows", &self.rows)
            .field("slope", &format_args!("{}", show(self.slope, &per)))
            .field(
                "slope_error",
                &format_args!("{}", show(self.slope_error, &per)),
            )
            .field(
                "residual_error",
                &format_args!("{}", show(self.residual_error, &step)),
            )
            .field("r_squared", &self.r_squared)
            .finish()
    }
}

/// The numbers of a column as whole numbers over one power of two:
/// `number = whole / 2^scale`.  Every `f64` is one, and the sums of whole
/// numbers are exact and need no common denominator: 100,000 rows take 6 s
/// through `simple_linear_regression`, which also keeps the residual of each.
struct Wholes {
    wholes: Vec<BigInt>,
    scale: usize,
    sum: BigInt,
}

impl Wholes {
    fn read<K: QuantityKind>(column: &Column<K>) -> Result<Self, SymplexError> {
        let parts: Vec<(i64, i32)> = column
            .values()
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                split(value).ok_or_else(|| {
                    let (row, header) = (row + 1, column.header());
                    let why = format!(
                        "row {row} below the header `{header}`: {value} is no measurement; leave the row out of both columns"
                    );
                    SymplexError::invalid_argument(OPERATION, why)
                })
            })
            .collect::<Result<_, _>>()?;
        // At most 1,074, and a whole number at most 2^2098: what one `f64` needs.
        let lowest = parts.iter().map(|&(_, power)| power).min().unwrap_or(0);
        let lowest = lowest.min(0);
        let wholes: Vec<BigInt> = parts
            .into_iter()
            .map(|(whole, power)| BigInt::from(whole) << power.abs_diff(lowest))
            .collect();
        Ok(Wholes {
            sum: wholes.iter().sum(),
            wholes,
            scale: lowest.unsigned_abs() as usize,
        })
    }

    fn rows(&self) -> BigInt {
        BigInt::from(self.wholes.len())
    }

    /// The mean, and the sum of the squares of the distances from it.
    fn mean_and_spread(&self) -> (Q, Q) {
        let mean = Q::new(self.sum.clone(), self.rows() << self.scale);
        (mean, self.common_spread(self))
    }

    /// `Σ (x − x̄)(y − ȳ)`, as `(n·Σxy − Σx·Σy) / n`.
    fn common_spread(&self, other: &Self) -> Q {
        let pairs = self.wholes.iter().zip(&other.wholes);
        let products: BigInt = pairs.map(|(x, y)| x * y).sum();
        Q::new(
            products * self.rows() - &self.sum * &other.sum,
            self.rows() << (self.scale + other.scale),
        )
    }
}

/// `value = whole · 2^power`, with an odd `whole` or zero; nothing for NaN and
/// the infinities.
fn split(value: f64) -> Option<(i64, i32)> {
    if !value.is_finite() {
        return None;
    }
    let bits = value.to_bits();
    let fraction = i64::try_from(bits & ((1 << 52) - 1)).ok()?;
    let exponent = i32::try_from((bits >> 52) & 0x7ff).ok()?;
    let (whole, power) = match exponent {
        0 => (fraction, -1074),
        _ => (fraction | (1 << 52), exponent - 1075),
    };
    if whole == 0 {
        return Some((0, 0));
    }
    let twos = whole.trailing_zeros();
    let whole = whole >> twos;
    let power = power + i32::try_from(twos).ok()?;
    Some((if value < 0.0 { -whole } else { whole }, power))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_exact() {
        let smallest = f64::from_bits(1);
        for value in [
            0.0,
            -0.0,
            1.0,
            -0.1,
            1e300,
            5e-324,
            -smallest,
            f64::MAX,
            f64::MIN_POSITIVE,
        ] {
            let (whole, power) = split(value).unwrap();
            assert!(whole == 0 || whole % 2 != 0, "{value}");
            let q = crate::base::numeric::f64_to_ratio_exact(value).unwrap();
            let two = Q::from_integer(BigInt::from(2));
            assert_eq!(
                Q::from_integer(BigInt::from(whole)) * two.pow(power),
                q,
                "{value}"
            );
        }
        assert!(split(f64::NAN).is_none() && split(f64::NEG_INFINITY).is_none());
    }
}
