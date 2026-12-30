//! The dimension of a physical quantity as a value, and the one writer of
//! units, for dimensions, units and kinds, in three styles: `kg/m²`,
//! `kg/(m·s²)`, `MPa·√m`, `m^(3/2)`; ASCII `kg/m^2`; LaTeX
//! `\mathrm{kg}/\mathrm{m}^{2}`.

use std::fmt;

/// The powers of the seven base quantities, counted in **half steps**: `2`
/// is the first power, `1` the square root, `-4` the inverse square.
///
/// The order is length, mass, time, electric current, temperature, amount of
/// substance, luminous intensity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DimValue(pub [i8; 7]);

/// The dimension in base units, in the order of the SI brochure:
/// `kg·m²/s²`; nothing for a pure number.
pub(crate) fn write_dim(dim: DimValue, style: Style) -> String {
    let DimValue([length, mass, time, current, temperature, amount, luminous]) = dim;
    let parts = [
        ("kg", mass),
        ("m", length),
        ("s", time),
        ("A", current),
        ("K", temperature),
        ("mol", amount),
        ("cd", luminous),
    ];
    write(style, parts.into_iter())
}

/// In base units: `kg·m²/s²`; `{:#}` writes ASCII, `kg*m^2/s^2`.
///
/// ```
/// use symplex::quantities::Energy;
/// assert_eq!(Energy::dimension().to_string(), "kg·m²/s²");
/// assert_eq!(format!("{:#}", Energy::dimension()), "kg*m^2/s^2");
/// ```
impl fmt::Display for DimValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&write_dim(*self, Style::of(f)))
    }
}

/// How a unit is written.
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
            (Style::Latex, '&') => r"\&",
            (Style::Latex, '$') => r"\$",
            (Style::Latex, '#') => r"\#",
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
