//! The text of a fast quantity: its number, and the width of the format.
//! Units are written by [`crate::base::dimension`].

use std::fmt::{self, Write as _};

pub(crate) use crate::base::dimension::{Style, symbol, write};
use crate::base::errors::SymplexError;

/// The value of a fast quantity as text: `{}` of the number, in powers of
/// ten where that would write a row of zeros (below 10⁻⁵ and from 10¹⁶ on,
/// as `{:?}` of an `f64` does), or with the decimals that were asked for.
pub(crate) fn number(value: f64, precision: Option<usize>) -> String {
    let plain = value == value.trunc() && value.abs() < 1e16;
    match precision {
        Some(p) => format!("{value:.p$}"),
        None if plain || !value.is_finite() || (1e-5..1e16).contains(&value.abs()) => {
            format!("{value}")
        }
        None => format!("{value:e}"),
    }
}

/// The number rounded to `digits` significant digits; zeros at the end are not
/// written.
pub(crate) fn significant(
    value: f64,
    digits: u32,
    operation: &'static str,
) -> Result<String, SymplexError> {
    if digits == 0 {
        return Err(SymplexError::invalid_argument(
            operation,
            "ask for at least one digit",
        ));
    }
    // An `f64` has 17 digits that count.
    let after = digits.min(17) as usize - 1;
    let rounded = format!("{value:.after$e}").parse().unwrap_or(value);
    Ok(number(rounded, None))
}

/// `5 km`, and `5` for a unit without a symbol.
pub(crate) fn with_unit(number: String, unit: &str) -> String {
    if unit.is_empty() {
        number
    } else {
        format!("{number} {unit}")
    }
}

/// `1.5e-7` as `1.5 \times 10^{-7}`.
pub(crate) fn latex_number(value: f64) -> String {
    if value.is_nan() {
        return r"\mathrm{NaN}".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { r"\infty" } else { r"-\infty" }.into();
    }
    let text = number(value, None);
    match text.split_once('e') {
        Some((mantissa, exponent)) => format!(r"{mantissa} \times 10^{{{exponent}}}"),
        None => text,
    }
}

/// Writes `text` with the width, the fill and the alignment of the format
/// (the precision was used for the number already).
pub(crate) fn pad(f: &mut fmt::Formatter<'_>, text: &str) -> fmt::Result {
    let missing = f.width().unwrap_or(0).saturating_sub(text.chars().count());
    let before = match f.align() {
        Some(fmt::Alignment::Right) => missing,
        Some(fmt::Alignment::Center) => missing / 2,
        Some(fmt::Alignment::Left) | None => 0,
    };
    let fill = f.fill();
    for _ in 0..before {
        f.write_char(fill)?;
    }
    f.write_str(text)?;
    for _ in before..missing {
        f.write_char(fill)?;
    }
    Ok(())
}
