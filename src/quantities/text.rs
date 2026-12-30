//! How a unit is written: one writer for units, dimensions and kinds, in
//! three styles.  `kg/m²`, `kg/(m·s²)`, `MPa·√m`, `m^(3/2)`; ASCII
//! `kg/m^2`; LaTeX `\mathrm{kg}/\mathrm{m}^{2}`.

use std::fmt::{self, Write as _};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Style {
    Unicode,
    Ascii,
    Latex,
}

impl Style {
    /// `{}` writes Unicode, `{:#}` ASCII.
    pub(crate) fn of(f: &fmt::Formatter<'_>) -> Self {
        if f.alternate() {
            Style::Ascii
        } else {
            Style::Unicode
        }
    }
}

fn symbol(style: Style, symbol: &str) -> String {
    let mut out = String::new();
    for c in symbol.chars() {
        let text = match (style, c) {
            (Style::Unicode, _) => "",
            // The micro sign, and the Greek letter of μ₀.
            (Style::Ascii, 'µ') => "u",
            (Style::Ascii, 'μ') => "mu",
            (Style::Ascii, 'ε') => "eps",
            (Style::Ascii, 'Ω') => "ohm",
            (Style::Ascii, '°') => "deg",
            (Style::Ascii, 'Å') => "angstrom",
            (Style::Ascii, '′') => "arcmin",
            (Style::Ascii, '″') => "arcsec",
            (Style::Ascii, '‰') => "permille",
            (Style::Ascii, 'ℎ') => "h_P",
            (Style::Ascii, 'ħ') => "hbar",
            (Style::Ascii, '₀') => "_0",
            (Style::Latex, 'µ' | 'μ') => r"\mu ",
            (Style::Latex, 'ε') => r"\varepsilon ",
            (Style::Latex, 'Ω') => r"\Omega ",
            (Style::Latex, '°') => r"{}^{\circ}",
            (Style::Latex, 'Å') => r"\mathring{A}",
            (Style::Latex, '′') => r"{}^{\prime}",
            (Style::Latex, '″') => r"{}^{\prime\prime}",
            (Style::Latex, '‰') => r"\text{‰}",
            (Style::Latex, 'ℎ') => "h",
            (Style::Latex, 'ħ') => r"\hbar ",
            (Style::Latex, '%') => r"\%",
            (Style::Latex, '_') => r"\_",
            (Style::Latex, '₀') => "_{0}",
            _ => "",
        };
        if text.is_empty() {
            out.push(c);
        } else {
            out.push_str(text);
        }
    }
    match style {
        Style::Latex => format!(r"\mathrm{{{}}}", out.trim_end()),
        Style::Unicode | Style::Ascii => out,
    }
}

fn superscript(n: u8) -> String {
    const DIGITS: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    n.to_string()
        .bytes()
        .map(|b| DIGITS[usize::from(b - b'0')])
        .collect()
}

fn power(style: Style, sym: &str, halves: u8) -> String {
    let s = symbol(style, sym);
    let whole = halves / 2;
    match (style, halves) {
        (_, 2) => s,
        (Style::Unicode, 1) => format!("√{s}"),
        (Style::Latex, 1) => format!(r"\sqrt{{{s}}}"),
        (Style::Unicode, h) if h % 2 == 0 => format!("{s}{}", superscript(whole)),
        (Style::Ascii, h) if h % 2 == 0 => format!("{s}^{whole}"),
        (Style::Latex, h) if h % 2 == 0 => format!("{s}^{{{whole}}}"),
        (Style::Latex, h) => format!("{s}^{{{h}/2}}"),
        (Style::Unicode | Style::Ascii, h) => format!("{s}^({h}/2)"),
    }
}

/// The parts with a positive power, a stroke, the others: in brackets if
/// they are several.  The powers count in half steps.
pub(crate) fn write<'a>(style: Style, parts: impl Iterator<Item = (&'a str, i8)>) -> String {
    let (mut up, mut down) = (Vec::new(), Vec::new());
    for (sym, halves) in parts {
        let text = || power(style, sym, halves.unsigned_abs());
        match halves {
            0 => {}
            1.. => up.push(text()),
            _ => down.push(text()),
        }
    }
    let dot = match style {
        Style::Unicode => "·",
        Style::Ascii => "*",
        Style::Latex => r"\,",
    };
    let below = match down.len() {
        0 => return up.join(dot),
        1 => down.join(dot),
        _ => format!("({})", down.join(dot)),
    };
    if up.is_empty() {
        format!("1/{below}")
    } else {
        format!("{}/{below}", up.join(dot))
    }
}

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
