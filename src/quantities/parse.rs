//! Units and quantities read from text.
//!
//! The grammar is on the module page.  One reader goes over the text from
//! left to right, without recursion (parentheses are kept on a stack), and
//! every refusal says what was found, where, and what to write.

use std::borrow::Cow;
use std::fmt;
use std::num::FpCategory;
use std::str::FromStr;
use std::sync::LazyLock;

use num_bigint::BigInt;
use num_rational::Ratio;
use num_traits::{One as _, Pow as _, Zero as _};
use rustc_hash::FxHashMap;

use super::any::{AnyQuantity, AnyUnit, Label};
use super::kinds::QuantityKind;
use super::quantity::Quantity;
use super::storage::Storage;
use super::tables::{UNITS, kind};
use super::text::{self, Style};
use super::units::{PREFIXES, Part, Prefix, Unit};
use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;
use crate::base::numeric::ratio_to_f64;

/// The longest text that is read, in bytes: room for a number of 1,000
/// digits, and for a unit of eight parts under any names.
const MAX_TEXT: usize = 4096;
/// The deepest parentheses.  No unit that is written has more than two.
const MAX_DEPTH: usize = 16;
/// The largest power of ten of an exact number, that of the expression
/// parser.
const MAX_EXPONENT: i64 = 10_000;

// ═══════════════════════════════════════════════════════════════════════════
// Names
// ═══════════════════════════════════════════════════════════════════════════

/// Which prefixes a unit takes, as the smallest and the largest power of
/// ten.  A unit that is not here takes none.
const PREFIXED: &[(&str, i8, i8)] = &[
    ("m", -30, 30),
    ("g", -30, 30),
    ("s", -30, 30),
    ("A", -30, 30),
    ("K", -30, 30),
    ("mol", -30, 30),
    ("cd", -30, 30),
    ("rad", -30, 30),
    ("sr", -30, 30),
    ("Hz", -30, 30),
    ("N", -30, 30),
    ("J", -30, 30),
    ("W", -30, 30),
    ("Pa", -30, 30),
    ("C", -30, 30),
    ("V", -30, 30),
    ("F", -30, 30),
    ("Ω", -30, 30),
    ("S", -30, 30),
    ("Wb", -30, 30),
    ("T", -30, 30),
    ("H", -30, 30),
    ("lm", -30, 30),
    ("lx", -30, 30),
    ("Bq", -30, 30),
    ("Gy", -30, 30),
    ("Sv", -30, 30),
    ("kat", -30, 30),
    ("L", -30, 30),
    ("eV", -30, 30),
    ("bar", -30, 30),
    ("Ah", -30, 30),
    ("Wh", -30, 30),
    ("Da", -30, 30),
    ("Gs", -30, 30),
    ("Ci", -30, 30),
    // In use with small prefixes only, or with large ones only; the others
    // would be another unit's name (a "ft" is a foot, a "ha" a hectare).
    ("Torr", -30, -3),
    ("psi", 3, 3),
    ("b", -30, -6),
    ("t", 3, 9),
    ("a", 3, 9),
    ("pc", 3, 30),
    ("ly", 3, 30),
    ("u", 3, 9),
];

/// Other symbols of a unit of the table.
const ALIASES: &[(&str, &str)] = &[
    ("l", "L"),
    ("ℓ", "L"),
    ("Ohm", "Ω"),
    ("sec", "s"),
    ("secs", "s"),
    ("mins", "min"),
    ("hr", "h"),
    ("hrs", "h"),
    ("yr", "a"),
    ("yrs", "a"),
    ("lbs", "lb"),
    ("r", "rev"),
    ("amp", "A"),
    ("amps", "A"),
    // As `{:#}` wrote it up to 0.64.
    ("eps_0", "ε₀"),
];

/// Long names beside those of the constants (`METER` is `meter`, `meters`,
/// `metre`, `metres`).
const LONG: &[(&str, &str)] = &[
    ("feet", "ft"),
    ("inches", "in"),
    ("henries", "H"),
    ("amp", "A"),
    ("amps", "A"),
    ("electron_volt", "eV"),
    ("electron_volts", "eV"),
    ("year", "a"),
    ("years", "a"),
    ("turn", "rev"),
    ("turns", "rev"),
    ("micron", "µm"),
    ("microns", "µm"),
    ("metric_ton", "t"),
    ("metric_tons", "t"),
    ("light_years", "ly"),
    ("arcminute", "′"),
    ("arcseconds", "″"),
    ("deg_c", "°C"),
    ("degree_celsius", "°C"),
    ("degrees_celsius", "°C"),
    ("deg_f", "°F"),
    ("degree_fahrenheit", "°F"),
    ("degrees_fahrenheit", "°F"),
    ("°_c", "°C"),
    ("°_f", "°F"),
];

/// Constants whose name in the source is no word for the unit.
const NO_WORDS: &[&str] = &[
    "CALORIE",
    "KILOCALORIE",
    "DEGREE",
    "KELVINS",
    "CELSIUS_DEGREES",
    "FAHRENHEIT_DEGREES",
];

/// Names that stand for a formula: one meaning, and no symbol of their own in
/// the table.
const FORMULAS: &[(&str, &str)] = &[
    ("mph", "mi/h"),
    ("kph", "km/h"),
    ("kmh", "km/h"),
    ("Nm", "N·m"),
    ("kNm", "kN·m"),
    ("mNm", "mN·m"),
    ("Ncm", "N·cm"),
    ("Nmm", "N·mm"),
    ("VA", "V·A"),
    ("kVA", "kV·A"),
    ("MVA", "MV·A"),
    ("cP", "mPa·s"),
    ("cSt", "mm²/s"),
    ("ksi", "kpsi"),
];

const TON: &str =
    "`t` (1000 kg), `short_ton` (US, 907.18474 kg) or `long_ton` (British, 1016.0469088 kg)";
const MIL: &str = "`thou` (a thousandth of an inch, 25.4 µm) or `mrad` (an angle)";
const CAL: &str =
    "`cal_th` (thermochemical, 4.184 J), or in joules: the calorie of the steam table is 4.1868 J";
const KCAL: &str = "`kcal_th` (thermochemical, 4184 J, that of food), or in joules: the kilocalorie of the steam table is 4186.8 J";
const GRAIN: &str = "`g` (a gram) or `grain` (64.79891 mg)";
const TROY: &str = "`g`: an ounce troy is 31.1034768 g, and `oz` the ordinary one, 28.349523125 g";
const GALLON: &str = "`gal_US` (3.785411784 L) or `gal_imp` (4.54609 L); the galileo is `cm/s^2`";
const FLUID_OUNCE: &str = "`floz_US` (29.5735295625 mL), or `mL`: the British one is 28.4130625 mL";
const PINT: &str = "`pt_US` (473.176473 mL), or `mL`: a British pint is 568.26125 mL; a typographic point is 1/72 `in`";
const QUART: &str = "`qt_US` (946.352946 mL), or `mL`: a British quart is 1136.5225 mL";
const CUP: &str = "`mL`: a US cup is 236.5882365 mL, in US food labels 240 mL, a metric one 250 mL";
const SPOON: &str = "`tbsp_US` (a US tablespoon, 14.78676478125 mL), or `mL`: a metric tablespoon is 15 or 20 mL, a teaspoon a third of 14.8 or 15 mL";
const DEGREE: &str = "`°` or `deg` (an angle), `°C` or `degC`, `°F` or `degF`";
const PRIME: &str = "`ft` (a foot) or `′`, `arcmin` (a minute of arc)";
const DOUBLE_PRIME: &str = "`in` (an inch) or `″`, `arcsec` (a second of arc)";
const GAUSS: &str =
    "`Gs` (gauss, 1e-4 T), `g₀` (the acceleration of gravity) or `G_N` (Newton's constant)";
const MOLAR: &str = "`mol/L` for a concentration (with a prefix `mmol/L`)";
const BIT: &str = "`b` for a barn (1e-28 m²) and small prefixes of it from `µb` on; bits and bytes are no units here";
const MILLIBAR: &str = "`mbar` (100 Pa) or `1e-3 b` (a millibarn)";
const KNOT: &str = "`kn` (a knot, 1852 m/h) or `1000 t` (a kilotonne)";

/// Names with more than one meaning, and what to write instead.  None of
/// them is a symbol that the library writes (a test checks it).
const DOUBTFUL: &[(&str, &str)] = &[
    ("ton", TON),
    ("tons", TON),
    ("mil", MIL),
    ("mils", MIL),
    ("cal", CAL),
    ("calorie", CAL),
    ("calories", CAL),
    ("Cal", KCAL),
    ("kcal", KCAL),
    ("kilocalorie", KCAL),
    ("kilocalories", KCAL),
    ("gr", GRAIN),
    ("grs", GRAIN),
    ("ozt", TROY),
    ("oz_t", TROY),
    ("gal", GALLON),
    ("Gal", GALLON),
    ("gallon", GALLON),
    ("gallons", GALLON),
    ("floz", FLUID_OUNCE),
    ("fl_oz", FLUID_OUNCE),
    ("fluid_ounce", FLUID_OUNCE),
    ("fluid_ounces", FLUID_OUNCE),
    ("pt", PINT),
    ("pint", PINT),
    ("pints", PINT),
    ("qt", QUART),
    ("quart", QUART),
    ("quarts", QUART),
    ("cup", CUP),
    ("cups", CUP),
    ("tsp", SPOON),
    ("tbsp", SPOON),
    ("teaspoon", SPOON),
    ("teaspoons", SPOON),
    ("tablespoon", SPOON),
    ("tablespoons", SPOON),
    ("degree", DEGREE),
    ("degrees", DEGREE),
    ("'", PRIME),
    ("\"", DOUBLE_PRIME),
    ("G", GAUSS),
    ("M", MOLAR),
    ("mM", MOLAR),
    ("µM", MOLAR),
    ("uM", MOLAR),
    ("nM", MOLAR),
    ("B", BIT),
    ("kB", BIT),
    ("MB", BIT),
    ("GB", BIT),
    ("TB", BIT),
    ("kb", BIT),
    ("Mb", BIT),
    ("Gb", BIT),
    ("Tb", BIT),
    ("mb", MILLIBAR),
    ("kt", KNOT),
];

/// Symbols that are written for another one: °C as `C`, m·K as `mK`.  When a
/// text has another dimension than was asked for, and the right one with the
/// second symbol in the place of the first, the message says so.
const CONFUSED: &[(&str, &str)] = &[
    ("C", "°C"),
    ("F", "°F"),
    ("mK", "m·K"),
    ("′", "ft"),
    ("″", "in"),
    ("m", "min"),
    ("lb", "lbf"),
    ("kg", "kgf"),
    ("oz", "floz_US"),
    ("g", "g₀"),
];

const GAUGE: &str = "write `psi` or `bar`; a gauge pressure is a difference, a `Pressure`";
const ABSOLUTE: &str = "write `psi` or `bar`, and read it as an `AbsolutePressure`";

/// Names that are no units here, and what to write instead.
const HINTS: &[(&str, &str)] = &[
    ("month", "a month has no fixed length: write days, `d`"),
    ("months", "a month has no fixed length: write days, `d`"),
    ("°K", "write `K`"),
    ("mcg", "write `µg` or `ug`"),
    ("cc", "write `cm^3` or `mL`"),
    ("y", "write `a` or `year`"),
    ("mas", "write `1e-3 arcsec`"),
    ("kilotonne", "write `Gg`: `kt` is a knot for others"),
    ("kilotonnes", "write `Gg`: `kt` is a knot for others"),
    ("stone", "write `lb`: a stone is 14 lb"),
    ("inHg", "write `Pa`: an inch of mercury is 3386.389 Pa"),
    ("mmH", "write `Pa`: a millimetre of water is 9.80665 Pa"),
    ("cmH", "write `Pa`: a centimetre of water is 98.0665 Pa"),
    ("cycle", "write `Hz` for cycles per second"),
    ("cycles", "write `Hz` for cycles per second"),
    ("psig", GAUGE),
    ("barg", GAUGE),
    ("psia", ABSOLUTE),
    ("bara", ABSOLUTE),
    ("ppb", "write `1e-9`: a billion is 10⁹ or 10¹²"),
    ("ppt", "write `1e-12`, or `‰` for a thousandth"),
    ("dB", "logarithmic units are not here"),
    ("dBm", "logarithmic units are not here"),
    ("Np", "logarithmic units are not here"),
    ("sq", "write the power behind the unit: `ft^2`"),
    ("square", "write the power behind the unit: `ft^2`"),
    ("cu", "write the power behind the unit: `ft^3`"),
    ("cubic", "write the power behind the unit: `ft^3`"),
    ("squared", "write the power as a number: `s^2`"),
    ("cubed", "write the power as a number: `m^3`"),
    ("inf", "infinity is not read"),
    ("nan", "NaN is not read"),
    ("NaN", "NaN is not read"),
    ("infinity", "infinity is not read"),
    ("∞", "infinity is not read"),
];

/// The characters that are typed for others: the Greek letter for the micro
/// sign, the signs of ohm, kelvin and angstrom, curly quotes.
fn fold(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            'μ' => out.push('µ'),
            '\u{2126}' => out.push('Ω'),
            '\u{212A}' => out.push('K'),
            '\u{212B}' => out.push('Å'),
            'º' | '˚' => out.push('°'),
            '\u{2103}' => out.push_str("°C"),
            '\u{2109}' => out.push_str("°F"),
            '’' | '‘' => out.push('\''),
            '”' | '“' => out.push('"'),
            _ => out.push(c),
        }
    }
    out
}

/// What the names of the table say, for the reader.
struct Index {
    /// The units, one for each symbol.
    units: Vec<AnyUnit>,
    /// Symbols, in Unicode and in ASCII, and their other forms.
    symbols: FxHashMap<String, usize>,
    /// Long names, in small letters.
    long: FxHashMap<String, usize>,
    /// The range of prefixes of a unit.
    prefixes: Vec<Option<(i8, i8)>>,
}

static INDEX: LazyLock<Index> = LazyLock::new(Index::new);

impl Index {
    fn new() -> Self {
        let mut index = Index {
            units: Vec::new(),
            symbols: FxHashMap::default(),
            long: FxHashMap::default(),
            prefixes: Vec::new(),
        };
        for row in UNITS {
            let symbol = fold(row.part.sym);
            // The place comes first in the table: °C is `CELSIUS`.
            let at = match index.symbols.get(&symbol) {
                Some(&at) => at,
                None => {
                    let mut unit = (row.any)();
                    if unit.label.is::<kind::Temperature>() && !unit.unit.has_zero() {
                        unit.label = Label::Kelvin;
                    }
                    index.units.push(unit);
                    let range = PREFIXED.iter().find(|p| p.0 == row.part.sym);
                    index.prefixes.push(range.map(|p| (p.1, p.2)));
                    index.units.len() - 1
                }
            };
            index.symbols.entry(symbol).or_insert(at);
            let ascii = text::write(Style::Ascii, std::iter::once((row.part.sym, 2)));
            index.symbols.entry(ascii).or_insert(at);
            if NO_WORDS.contains(&row.name) {
                continue;
            }
            let word = row.name.to_lowercase();
            for word in [
                word.replace("meter", "metre"),
                word.replace("liter", "litre"),
                word,
            ] {
                index.long.entry(format!("{word}s")).or_insert(at);
                index.long.entry(word).or_insert(at);
            }
        }
        for (names, table) in [(ALIASES, false), (LONG, true)] {
            for &(name, symbol) in names {
                if let Some(&at) = index.symbols.get(symbol) {
                    let map = if table {
                        &mut index.long
                    } else {
                        &mut index.symbols
                    };
                    map.insert(name.to_owned(), at);
                }
            }
        }
        index
    }

    /// `name` as a prefix and a name of `map`.
    fn prefixed(&self, name: &str, long: bool) -> Option<AnyUnit> {
        for (i, &Prefix { symbol, word, ten }) in PREFIXES.iter().enumerate() {
            let rest = if long {
                name.strip_prefix(word)
            } else {
                // `u` for the micro sign, as the ASCII style writes it.
                name.strip_prefix(symbol)
                    .or_else(|| name.strip_prefix('u').filter(|_| symbol == "µ"))
            };
            let map = if long { &self.long } else { &self.symbols };
            let Some(&at) = rest.and_then(|rest| map.get(rest)) else {
                continue;
            };
            let takes = self.prefixes.get(at).copied().flatten();
            if takes.is_some_and(|(least, most)| (least..=most).contains(&ten)) {
                return self.with_prefix(at, i);
            }
        }
        None
    }

    fn with_prefix(&self, at: usize, prefix: usize) -> Option<AnyUnit> {
        let base = self.units.get(at)?;
        let unit = base.unit.with_prefix(prefix)?;
        // A unit that the table has under this very symbol is that one.
        // One that would be written like another unit is none: a petasiemens
        // would be `PS`, and that is a horsepower.
        let symbol = fold(&unit.to_string());
        let known = self.symbols.get(&symbol).and_then(|&at| self.units.get(at));
        match known {
            Some(known) => Some(known.clone()).filter(|known| known.dim == base.dim),
            None if doubtful(&symbol).is_some() => None,
            None => Some(AnyUnit {
                unit,
                dim: base.dim,
                label: base.label,
            }),
        }
    }

    /// The unit with this name.
    fn find(&self, name: &str) -> Option<AnyUnit> {
        let known = |at: &usize| self.units.get(*at).cloned();
        if let Some(unit) = self.symbols.get(name).and_then(known) {
            return Some(unit);
        }
        if doubtful(name).is_some() {
            return None;
        }
        if let Some(unit) = self.prefixed(name, false) {
            return Some(unit);
        }
        let small = name.to_lowercase();
        if doubtful(&small).is_some_and(|_| small.len() > 2) {
            return None;
        }
        self.long
            .get(&small)
            .and_then(known)
            .or_else(|| self.prefixed(&small, true))
    }

    /// Names that are close to one that is unknown: the same letters in
    /// another case, two units without a sign between them, one letter wrong.
    fn close_to(&self, name: &str) -> Vec<String> {
        let small = name.to_lowercase();
        let mut found: Vec<String> = Vec::new();
        let symbols = || self.symbols.iter().map(|(s, &at)| (s.as_str(), at));
        for (symbol, at) in symbols() {
            if symbol.to_lowercase() == small {
                found.push(symbol.to_owned());
            }
            let Some((least, most)) = self.prefixes.get(at).copied().flatten() else {
                continue;
            };
            for Prefix {
                symbol: prefix,
                ten,
                ..
            } in PREFIXES
            {
                let whole = format!("{prefix}{symbol}");
                if (least..=most).contains(&ten)
                    && whole.to_lowercase() == small
                    && doubtful(&whole).is_none()
                {
                    found.push(whole);
                }
            }
        }
        let formulas = FORMULAS.iter().map(|f| f.0);
        found.extend(
            formulas
                .filter(|f| f.to_lowercase() == small)
                .map(str::to_owned),
        );
        for (i, _) in name.char_indices().skip(1) {
            let (a, b) = name.split_at(i);
            if self.find(a).is_some() && self.find(b).is_some() {
                found.push(format!("{a}·{b}"));
            }
        }
        if found.is_empty() && name.chars().count() > 3 {
            let words = self.long.keys().chain(self.symbols.keys());
            found.extend(words.filter(|w| one_edit(&small, w)).cloned());
        }
        found.sort_by(|a, b| (a.len(), a).cmp(&(b.len(), b)));
        found.dedup();
        found.truncate(6);
        found
    }
}

/// Does one letter more, less or other make `b` of `a`, or two that changed
/// places?
fn one_edit(a: &str, b: &str) -> bool {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    let head = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let tail = |a: &[char], b: &[char]| {
        let same = a.iter().rev().zip(b.iter().rev());
        same.take_while(|(x, y)| x == y).count()
    };
    let (ra, rb) = (&a[head..], &b[head..]);
    let same = tail(ra, rb);
    let (da, db) = (&ra[..ra.len() - same], &rb[..rb.len() - same]);
    match (da, db) {
        ([], [_]) | ([_], []) | ([_], [_]) => true,
        ([p, q], [r, s]) => p == s && q == r,
        _ => false,
    }
}

fn doubtful(name: &str) -> Option<&'static str> {
    DOUBTFUL.iter().find(|d| d.0 == name).map(|d| d.1)
}

/// The names that a reader of units knows: the standard ones, and those that
/// the program adds.
///
/// ```
/// use symplex::quantities::{unit::*, UnitNames};
///
/// // In this file a "ton" is the American one, and there are smoots.
/// let names = UnitNames::standard()
///     .with("ton", SHORT_TON)
///     .with("smoot", FOOT.multiple("smoot", 67, 12));
/// assert_eq!(names.quantity("3 ton")?.to_string(), "2721.55422 kg");
/// assert_eq!(names.quantity("364.4 smoot")?.in_unit("km")?.round(), 1.0);
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct UnitNames {
    /// The longest name first.
    own: Vec<(String, AnyUnit)>,
}

impl UnitNames {
    /// The names on the [module page](super#units-that-arrive-as-text), those
    /// that [`AnyUnit::parse`] and `"5 km".parse()` know.
    pub fn standard() -> Self {
        Self::default()
    }

    /// One more name, for a unit of one's own, or to settle what a doubtful
    /// name means here.  It goes before the standard names, and a later one
    /// before an earlier one.  Any text can be a name, also `"` or `fl oz`;
    /// prefixes are not put before it, and an empty one is never found.
    pub fn with(mut self, name: &str, unit: impl Into<AnyUnit>) -> Self {
        self.own.retain(|(known, _)| known != name);
        self.own.push((name.to_owned(), unit.into()));
        self.own
            .sort_by_key(|(name, _)| std::cmp::Reverse(name.len()));
        self
    }

    /// Reads a unit, as [`AnyUnit::parse`].
    ///
    /// # Errors
    ///
    /// Those of [`AnyUnit::parse`].
    pub fn unit(&self, text: &str) -> Result<AnyUnit, SymplexError> {
        let mut reader = Reader::new(text, self)?;
        reader.spaces();
        let rest = reader.rest();
        let unit = if rest.is_empty() || rest.trim_end() == "1" {
            reader.at = text.len();
            AnyUnit::number()
        } else {
            reader.unit()?
        };
        reader.spaces();
        if reader.rest().is_empty() {
            Ok(unit)
        } else {
            Err(reader.unexpected("the end of the unit"))
        }
    }

    /// Reads a quantity, as `"9.81 m/s^2".parse()`.
    ///
    /// # Errors
    ///
    /// Of kind [`Syntax`](crate::errors::ErrorKind::Syntax), with the place in
    /// the text, for a text that is no quantity;
    /// [`InvalidArgument`](SymplexError::InvalidArgument) for a value out of
    /// the range of `f64`.
    pub fn quantity(&self, text: &str) -> Result<AnyQuantity, SymplexError> {
        self.read(text)?.fast(text, None)
    }

    /// Reads a quantity of a kind that the program knows, as
    /// `"90 km/h".parse::<Velocity<f64>>()`.  The kind decides what a degree
    /// is.
    ///
    /// ```
    /// use symplex::quantities::{kind, unit::*, UnitNames};
    ///
    /// let names = UnitNames::standard().with("grad", CELSIUS);
    /// let place = names.quantity_of::<kind::Temperature>("20 grad")?;
    /// let distance = names.quantity_of::<kind::TemperatureDifference>("20 grad")?;
    /// assert_eq!((place.to_string(), distance.to_string()), ("293.15 K".into(), "20 K".into()));
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`quantity`](Self::quantity), and
    /// [`InvalidArgument`](SymplexError::InvalidArgument) if the text is a
    /// quantity of another kind.
    pub fn quantity_of<K: QuantityKind>(
        &self,
        text: &str,
    ) -> Result<Quantity<K, f64>, SymplexError> {
        let reading = self.for_kind::<K>().read(text)?;
        reading.fast(text, Some(Target::of::<K>()))?.named_or(
            || (Quoted(text).to_string(), reading.confused(K::DIM)),
            READ,
        )
    }

    /// Reads a quantity exactly: 9.81 is 981/100.
    ///
    /// # Errors
    ///
    /// Those of [`quantity`](Self::quantity); a power of ten beyond ±10,000 is
    /// an error instead of the range of `f64`.
    pub fn exact_quantity(
        &self,
        ctx: &Context,
        text: &str,
    ) -> Result<AnyQuantity<Ex>, SymplexError> {
        self.read(text)?.exact(ctx, text, None)
    }

    /// Reads an exact quantity of a kind that the program knows, as
    /// [`quantity_of`](Self::quantity_of).
    ///
    /// # Errors
    ///
    /// Those of [`exact_quantity`](Self::exact_quantity) and of
    /// [`quantity_of`](Self::quantity_of).
    pub fn exact_quantity_of<K: QuantityKind>(
        &self,
        ctx: &Context,
        text: &str,
    ) -> Result<Quantity<K>, SymplexError> {
        let reading = self.for_kind::<K>().read(text)?;
        reading.exact(ctx, text, Some(Target::of::<K>()))?.named_or(
            || (Quoted(text).to_string(), reading.confused(K::DIM)),
            READ,
        )
    }

    /// The units for a menu: every unit of the library for this dimension,
    /// those of the base units first, and then the names that were added.
    ///
    /// ```
    /// use symplex::quantities::{Velocity, UnitNames};
    ///
    /// let names = UnitNames::standard();
    /// let menu: Vec<String> = names.of_dimension(Velocity::dimension()).map(|u| u.to_string()).collect();
    /// assert_eq!(menu, ["m/s", "kn", "c"]);
    /// ```
    ///
    /// The units differ in kind: for the dimension of an energy there are the
    /// joule and, among the base units, kg·m²/s², which is a unit of a torque
    /// as well.  [`AnyUnit::kind_name`] and
    /// [`try_into_unit`](AnyUnit::try_into_unit) tell them apart.
    pub fn of_dimension(&self, dimension: DimValue) -> impl Iterator<Item = AnyUnit> + '_ {
        let base = base_units(dimension);
        let base = base.filter(|u| u.single().is_none() && !u.unit.is_one());
        // The angles per time, whose dimension says nothing of the angle.
        let turning = ["rad/s", "rad/s^2"].into_iter();
        let turning = turning.filter_map(|u| UnitNames::standard().unit(u).ok());
        let turning = turning.filter(move |u| u.dim == dimension);
        let table = INDEX.units.iter().filter(move |u| u.dim == dimension);
        let own = self.own.iter().map(|(_, unit)| unit);
        let own = own.filter(move |u| u.dim == dimension);
        base.into_iter()
            .chain(turning)
            .chain(table.chain(own).cloned())
    }

    /// With the symbol of a kind that the program has declared,
    /// `quantity!(Lum(LumKind): "nt" = …)`: a `Lum` is written `250 nt`.
    fn for_kind<K: QuantityKind>(&self) -> Cow<'_, Self> {
        let &[(symbol, 2)] = K::UNIT else {
            return Cow::Borrowed(self);
        };
        let ascii = text::write(Style::Ascii, std::iter::once((symbol, 2)));
        let unit = AnyUnit::from(Unit::<K>::new(symbol, 1, 1));
        let knows = |name: &str| {
            let at = INDEX.symbols.get(&fold(name));
            let standard = at.and_then(|&at| INDEX.units.get(at));
            self.own.iter().any(|(own, _)| own == name)
                || standard.is_some_and(|known| *known == unit && known.label == unit.label)
        };
        let mut names = Cow::Borrowed(self);
        for name in [symbol, ascii.as_str()] {
            if !knows(name) {
                names = Cow::Owned(names.into_owned().with(name, unit.clone()));
            }
        }
        names
    }

    fn read(&self, text: &str) -> Result<Reading, SymplexError> {
        Reader::new(text, self)?.quantity()
    }
}

/// The product of base units with this dimension.
fn base_units(dimension: DimValue) -> Option<AnyUnit> {
    let mut unit = AnyUnit::one();
    let DimValue([length, mass, time, current, temperature, amount, luminous]) = dimension;
    for (symbol, halves) in [
        ("kg", mass),
        ("m", length),
        ("s", time),
        ("A", current),
        ("K", temperature),
        ("mol", amount),
        ("cd", luminous),
    ] {
        if halves != 0 {
            let part = INDEX.find(symbol)?;
            unit = unit.try_mul(&half_steps(&part, halves).ok()?).ok()?;
        }
    }
    Some(unit)
}

/// `unit` to the power `halves/2`.
fn half_steps(unit: &AnyUnit, halves: i8) -> Result<AnyUnit, SymplexError> {
    if halves % 2 == 0 {
        unit.try_pow(halves / 2)
    } else {
        unit.try_sqrt()?.try_pow(halves)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Numbers
// ═══════════════════════════════════════════════════════════════════════════

/// The operation in the messages.
const READ: &str = "reading a quantity";

/// A number as it was written, without its sign.
struct Number {
    /// Digits and at most one point.
    digits: String,
    exponent: i64,
    /// The denominator of `1/2`: digits, not all of them 0.
    below: Option<String>,
}

impl Number {
    fn is_zero(&self) -> bool {
        self.digits.bytes().all(|b| b == b'0' || b == b'.')
    }

    fn exact(&self) -> Result<Ratio<BigInt>, SymplexError> {
        let (whole, part) = self.digits.split_once('.').unwrap_or((&self.digits, ""));
        let all: BigInt = format!("0{whole}{part}").parse().unwrap_or_default();
        if all.is_zero() {
            return Ok(Ratio::zero());
        }
        if self.exponent.abs() > MAX_EXPONENT {
            return Err(SymplexError::invalid_argument(
                READ,
                format!("a power of ten beyond ±{MAX_EXPONENT} is not read exactly"),
            ));
        }
        let places = i64::try_from(part.len()).unwrap_or(i64::MAX);
        let value = Ratio::from(all) * power_of_ten(self.exponent - places);
        Ok(match &self.below {
            // Not zero: checked where it was read.
            Some(below) => {
                value
                    / Ratio::from(
                        below
                            .parse::<BigInt>()
                            .unwrap_or_default()
                            .max(BigInt::one()),
                    )
            }
            None => value,
        })
    }

    /// Correctly rounded.
    fn fast(&self) -> Result<f64, SymplexError> {
        let value = match self.below {
            Some(_) => ratio_to_f64(&self.exact()?).unwrap_or(f64::INFINITY),
            None => format!("{}e{}", self.digits, self.exponent)
                .parse()
                .unwrap_or(f64::NAN),
        };
        in_range(value, self.is_zero())
    }
}

/// A value that is finite, and 0 only if the number is.
fn in_range(value: f64, is_zero: bool) -> Result<f64, SymplexError> {
    if value.is_finite() && (is_zero || value.classify() != FpCategory::Zero) {
        return Ok(value);
    }
    Err(SymplexError::invalid_argument(
        READ,
        "the value is out of the range of `f64` in SI units; read it exactly, with `AnyQuantity::parse_in`",
    ))
}

fn power_of_ten(e: i64) -> Ratio<BigInt> {
    let size = BigInt::from(10).pow(u32::try_from(e.unsigned_abs()).unwrap_or(u32::MAX));
    if e < 0 {
        Ratio::from(size).recip()
    } else {
        Ratio::from(size)
    }
}

/// The kind that is wanted, and its dimension.
#[derive(Clone, Copy)]
struct Target {
    label: Label,
    dim: DimValue,
}

impl Target {
    fn of<K: QuantityKind>() -> Self {
        Target {
            label: Label::of::<K>(),
            dim: K::DIM,
        }
    }

    /// Is a number without a unit one of these?  An angle has a unit.
    fn is_number(&self) -> bool {
        self.label.is::<kind::Ratio>()
            || self.label == Label::Bare && self.dim == DimValue::default()
    }
}

/// What a quantity in a text consists of.
struct Reading {
    negative: bool,
    /// One, or several in falling size: `5 ft 6 in`.
    parts: Vec<(Number, AnyUnit)>,
    /// Was a unit written?
    has_unit: bool,
}

impl Reading {
    /// A single number and a unit, or the sum counted in the smallest unit.
    fn total(&self) -> Result<(Option<Ratio<BigInt>>, &AnyUnit), SymplexError> {
        let nothing = || SymplexError::invalid_argument(READ, "the text is empty");
        let (_, last) = self.parts.last().ok_or_else(nothing)?;
        if self.parts.len() == 1 {
            return Ok((None, last));
        }
        let smallest = last.single().as_ref().map(size);
        let mut sum = Ratio::zero();
        for (number, unit) in &self.parts {
            let many = match (unit.single().as_ref().map(size), &smallest) {
                (Some(size), Some(smallest)) => size / smallest,
                _ => return Err(nothing()),
            };
            sum += number.exact()? * many;
        }
        Ok((Some(sum), last))
    }

    /// The unit as the target reads it: a degree can be a distance.
    fn unit_for(unit: &AnyUnit, target: Option<Target>) -> AnyUnit {
        let distance = target.is_some_and(|t| t.label.is::<kind::TemperatureDifference>());
        if distance && unit.unit.has_zero() {
            unit.as_distance()
        } else {
            unit.clone()
        }
    }

    fn check(&self, text: &str, target: Option<Target>) -> Result<(), SymplexError> {
        match target {
            Some(target) if !self.has_unit && !target.is_number() => {
                Err(SymplexError::invalid_argument(
                    READ,
                    format!(
                        "{} has no unit, expected {}: write the unit behind the number",
                        Quoted(text),
                        target.label.describe(target.dim)
                    ),
                ))
            }
            _ => Ok(()),
        }
    }

    /// `: was `°C` meant, and not `C`?` if that gives the dimension `wanted`.
    fn confused(&self, wanted: DimValue) -> String {
        for (_, unit) in &self.parts {
            for part in unit.unit.parts() {
                let symbol = part.symbol();
                for &(wrong, right) in CONFUSED.iter().filter(|c| c.0 == symbol) {
                    let names = UnitNames::standard();
                    let (Ok(from), Ok(to)) = (names.unit(wrong), names.unit(right)) else {
                        continue;
                    };
                    let fits = (0..7).all(|i| {
                        let at = |d: DimValue| i16::from(d.0[i]);
                        // The powers of both are whole: twice a whole number.
                        let more = (at(to.dim) - at(from.dim)) / 2 * i16::from(part.halves);
                        at(unit.dim) + more == at(wanted)
                    });
                    if fits {
                        return format!(": was `{right}` meant, and not `{wrong}`?");
                    }
                }
            }
        }
        String::new()
    }

    fn fast(&self, text: &str, target: Option<Target>) -> Result<AnyQuantity<f64>, SymplexError> {
        self.check(text, target)?;
        let (total, unit) = self.total()?;
        let (number, is_zero) = match (total, self.parts.first()) {
            (Some(total), _) => {
                let is_zero = total.is_zero();
                let value = ratio_to_f64(&total).unwrap_or(f64::INFINITY);
                (in_range(value, is_zero)?, is_zero)
            }
            (None, Some((number, _))) => (number.fast()?, number.is_zero()),
            (None, None) => (0.0, true),
        };
        let number = if self.negative { -number } else { number };
        let unit = Self::unit_for(unit, target);
        let q = AnyQuantity::new(number, &unit);
        in_range(q.value, is_zero || unit.unit.has_zero())?;
        Ok(q)
    }

    fn exact(
        &self,
        ctx: &Context,
        text: &str,
        target: Option<Target>,
    ) -> Result<AnyQuantity<Ex>, SymplexError> {
        self.check(text, target)?;
        let (total, unit) = self.total()?;
        let number = match (total, self.parts.first()) {
            (Some(total), _) => total,
            (None, Some((number, _))) => number.exact()?,
            (None, None) => Ratio::zero(),
        };
        let number = if self.negative { -number } else { number };
        let unit = Self::unit_for(unit, target);
        Ok(AnyQuantity::new(ctx.from_ratio(number), &unit))
    }
}

/// The factor of one named unit, without its power of π.
fn size(part: &Part) -> Ratio<BigInt> {
    Ratio::new(part.num.into(), part.den.into()) * power_of_ten(part.ten.into())
}

// ═══════════════════════════════════════════════════════════════════════════
// The reader
// ═══════════════════════════════════════════════════════════════════════════

/// The text in quotes, shortened.
struct Quoted<'a>(&'a str);

impl fmt::Display for Quoted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SHOWN: usize = 60;
        match self.0.char_indices().nth(SHOWN) {
            Some((end, _)) => write!(f, "{:?}…", self.0.get(..end).unwrap_or_default()),
            None => write!(f, "{:?}", self.0),
        }
    }
}

struct Reader<'a> {
    text: &'a str,
    /// A byte offset, always between two characters.
    at: usize,
    names: &'a UnitNames,
}

/// What joins two units.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Joint {
    Times,
    Per,
}

/// A product inside of parentheses, or the whole.
struct Group {
    total: AnyUnit,
    /// How the group belongs to the one around it.
    joint: Joint,
    root: bool,
    /// Was there a stroke?
    stroke: bool,
    /// Where it begins.
    start: usize,
}

const fn is_dot(c: char) -> bool {
    matches!(c, '*' | '·' | '⋅' | '∙' | '×')
}

const fn is_stroke(c: char) -> bool {
    matches!(c, '/' | '∕' | '⁄')
}

const fn is_minus(c: char) -> bool {
    matches!(c, '-' | '−')
}

/// The signs that are a name by themselves.
const fn is_sign(c: char) -> bool {
    matches!(
        c,
        '%' | '‰' | '′' | '″' | '\'' | '"' | '’' | '‘' | '”' | '“' | '\u{2103}' | '\u{2109}'
    )
}

const fn is_degree(c: char) -> bool {
    matches!(c, '°' | 'º' | '˚')
}

fn is_letter(c: char) -> bool {
    (c.is_alphabetic() || c == '_' || matches!(c, '$' | '€' | '#' | '&' | '∞')) && !is_degree(c)
}

/// A letter or the index of a symbol: g₀, ε₀.
fn is_inner(c: char) -> bool {
    is_letter(c) || matches!(c, '₀'..='₉')
}

fn superscript(c: char) -> Option<char> {
    Some(match c {
        '⁰' => '0',
        '¹' => '1',
        '²' => '2',
        '³' => '3',
        '⁴'..='⁹' => char::from_digit(c as u32 - '⁰' as u32, 10)?,
        '⁻' => '-',
        '⁺' => '+',
        _ => return None,
    })
}

impl<'a> Reader<'a> {
    fn new(text: &'a str, names: &'a UnitNames) -> Result<Self, SymplexError> {
        if text.len() > MAX_TEXT {
            return Err(SymplexError::invalid_argument(
                READ,
                format!(
                    "a text of {} bytes: at most {MAX_TEXT} are read",
                    text.len()
                ),
            ));
        }
        Ok(Reader { text, at: 0, names })
    }

    fn rest(&self) -> &'a str {
        self.text.get(self.at..).unwrap_or_default()
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    /// Takes the next character if it is one of these.
    fn take(&mut self, wanted: impl FnOnce(char) -> bool) -> bool {
        match self.peek() {
            Some(c) if wanted(c) => {
                self.at += c.len_utf8();
                true
            }
            _ => false,
        }
    }

    fn take_text(&mut self, text: &str) -> bool {
        let found = self.rest().starts_with(text);
        if found {
            self.at += text.len();
        }
        found
    }

    /// Takes characters as long as they are such; what was taken.
    fn run(&mut self, wanted: impl Fn(char) -> bool) -> &'a str {
        let rest = self.rest();
        let end = rest.find(|c| !wanted(c)).unwrap_or(rest.len());
        self.at += end;
        rest.get(..end).unwrap_or_default()
    }

    fn spaces(&mut self) -> bool {
        !self.run(char::is_whitespace).is_empty()
    }

    fn error(&self, at: usize, message: impl fmt::Display) -> SymplexError {
        SymplexError::syntax(at, format!("in {}: {message}", Quoted(self.text)))
    }

    /// The error at the place where the reader stands.
    fn unexpected(&self, wanted: &str) -> SymplexError {
        let found = match self.peek() {
            Some(c) => format!("found {c:?}"),
            None => "the text ends".into(),
        };
        let hint = match self.peek() {
            Some(':') => "; a time is written `1 h 30 min`",
            Some('±') => "; a tolerance is not read",
            Some('–' | '—') => "; a minus is `-` or `−`, and this is a dash",
            _ => "",
        };
        self.error(self.at, format_args!("{found}, expected {wanted}{hint}"))
    }

    // ── Numbers ──────────────────────────────────────────────────────────

    fn quantity(mut self) -> Result<Reading, SymplexError> {
        self.spaces();
        let negative = self.take(is_minus);
        if !negative {
            self.take(|c| c == '+');
        }
        self.spaces();
        let mut parts = Vec::new();
        let first = self.number()?;
        self.spaces();
        if self.rest().is_empty() {
            parts.push((first, AnyUnit::number()));
            return Ok(Reading {
                negative,
                parts,
                has_unit: false,
            });
        }
        let bracket = self.take(|c| c == '[');
        let unit = self.unit_after_number()?;
        self.spaces();
        if bracket && !self.take(|c| c == ']') {
            return Err(self.unexpected("`]`"));
        }
        parts.push((first, unit));
        self.spaces();
        while !self.rest().is_empty() && !bracket {
            self.further(&mut parts)?;
            self.spaces();
        }
        if !self.rest().is_empty() {
            return Err(self.unexpected("the end"));
        }
        Ok(Reading {
            negative,
            parts,
            has_unit: true,
        })
    }

    /// `6 in` after `5 ft`.
    fn further(&mut self, parts: &mut Vec<(Number, AnyUnit)>) -> Result<(), SymplexError> {
        let at = self.at;
        match self.peek() {
            Some(c) if c.is_ascii_digit() || c == '.' => {}
            Some(c) if is_minus(c) || c == '+' || c == '±' => {
                return Err(self.error(at, "one sign, in front, belongs to the whole"));
            }
            _ => return Err(self.unexpected("a number, a unit or the end")),
        }
        let number = self.number()?;
        self.spaces();
        if self.rest().is_empty() {
            return Err(self.error(at, "the last number has no unit"));
        }
        let Some((_, before)) = parts.last() else {
            return Err(self.unexpected("one quantity"));
        };
        let unit = match (before.single().map(|p| p.sym), self.peek()) {
            // After a degree the quotes are minutes and seconds of arc.
            (Some("°" | "′"), Some(c @ ('\'' | '"' | '’' | '”'))) => {
                self.take(|_| true);
                let sign = if matches!(c, '\'' | '’') {
                    "′"
                } else {
                    "″"
                };
                INDEX.find(sign).unwrap_or_else(AnyUnit::one)
            }
            _ => self.unit_after_number()?,
        };
        let refuse = |hint: &str| {
            Err(self.error(
                at,
                format_args!(
                    "`{before}` and `{unit}` are not read as one quantity{hint}; several numbers are \
                     for named units of one kind in falling size, `5 ft 6 in`, `1 h 30 min`"
                ),
            ))
        };
        let (Some(a), Some(b)) = (before.single(), unit.single()) else {
            // `W/m2K`
            let joined = !self
                .text
                .get(..at)
                .unwrap_or_default()
                .ends_with(char::is_whitespace);
            return refuse(if joined {
                " (is it a power? Write `W/(m^2·K)`)"
            } else {
                ""
            });
        };
        if before.dim != unit.dim {
            let minutes = b.sym == "s" && a.sym == "m";
            return refuse(if minutes { " (a minute is `min`)" } else { "" });
        }
        if before.label != unit.label || before.unit.has_zero() || a.pi != b.pi {
            return refuse("");
        }
        if size(&a) <= size(&b) {
            return refuse("");
        }
        parts.push((number, unit));
        Ok(())
    }

    /// A number without a sign.
    fn number(&mut self) -> Result<Number, SymplexError> {
        let start = self.at;
        let digit = |c: char| c.is_ascii_digit();
        self.run(digit);
        if self.take(|c| c == '.') {
            self.run(digit);
        }
        let digits = self.text.get(start..self.at).unwrap_or_default();
        if !digits.bytes().any(|b| b.is_ascii_digit()) {
            self.at = start;
            let word = self.run(is_letter);
            self.at = start;
            return Err(match hint(word) {
                Some(hint) => self.error(start, hint),
                None => self.unexpected("a number"),
            });
        }
        self.no_comma(start)?;
        let mut number = Number {
            digits: digits.to_owned(),
            exponent: 0,
            below: None,
        };
        let end = self.at;
        if self.take(|c| matches!(c, 'e' | 'E')) {
            let exponent = self.signed_digits();
            match exponent {
                Some(e) => {
                    number.exponent = e;
                    return Ok(number);
                }
                // `5 eV` without its space, and `5e` without a number.
                None if self.peek().is_some_and(is_inner) => self.at = end,
                None => {
                    return Err(self.error(
                        end,
                        "a power of ten needs its digits, `1e3`; the elementary charge is `1 e`",
                    ));
                }
            }
        }
        // 10^3
        if digits == "10"
            && self
                .peek()
                .is_some_and(|c| c == '^' || superscript(c).is_some())
        {
            number.digits = "1".into();
            number.exponent = self.exponent_of_ten()?;
            return Ok(number);
        }
        self.spaces();
        let next = self.at;
        // 6.02·10^23
        if self.take(|c| is_dot(c) || matches!(c, 'x' | 'X')) {
            self.spaces();
            let ten = self.at;
            if self.take_text("10") && !self.peek().is_some_and(digit) {
                if self
                    .peek()
                    .is_some_and(|c| matches!(c, '^' | '*') || superscript(c).is_some())
                {
                    number.exponent = self.exponent_of_ten()?;
                    return Ok(number);
                }
                return Err(self.error(ten, "a factor 10 needs its power, `6.02·10^23`"));
            }
            if self.at != ten || self.peek().is_some_and(digit) {
                self.at = ten;
                return Err(self.unexpected("a unit, or a power of ten, `10^3`"));
            }
            self.at = next;
        }
        // 1/2, and not 1/s
        if self.take(is_stroke) {
            self.spaces();
            let below = self.run(digit);
            if below.is_empty() {
                self.at = next;
                return Ok(number);
            }
            self.no_comma(next)?;
            if digits.contains('.') || self.peek() == Some('.') {
                return Err(self.error(start, "a fraction has whole numbers, `1/2`"));
            }
            if below.bytes().all(|b| b == b'0') {
                return Err(self.error(next, "the denominator is 0"));
            }
            number.below = Some(below.to_owned());
            return Ok(number);
        }
        // 5 1/2
        if self.at > end && self.peek().is_some_and(digit) {
            let second = self.at;
            self.run(digit);
            self.spaces();
            let fraction = self.take(is_stroke) && {
                self.spaces();
                self.peek().is_some_and(digit)
            };
            self.at = second;
            let refused = fraction || {
                // `5 1/s`: the unit is 1/s.
                self.take_text("1");
                self.spaces();
                let stroke = self.peek().is_some_and(is_stroke);
                self.at = second;
                !stroke
            };
            if refused {
                return Err(self.error(
                    second,
                    if fraction {
                        "a whole number and a fraction are not read: write `11/2` or `5.5` for 5 1/2"
                    } else {
                        "two numbers: write a number without spaces, `1234`"
                    },
                ));
            }
        }
        self.at = end;
        Ok(number)
    }

    /// A comma after digits: the two ways to read it.
    fn no_comma(&mut self, start: usize) -> Result<(), SymplexError> {
        let comma = self.at;
        let mut look = self.rest().chars();
        if look.next() != Some(',') || !look.next().is_some_and(|c| c.is_ascii_digit()) {
            return Ok(());
        }
        self.run(|c| c.is_ascii_digit() || matches!(c, ',' | '.'));
        let whole = self.text.get(start..self.at).unwrap_or_default();
        let whole = whole.trim_end_matches([',', '.']);
        let without = whole.replace(',', "");
        let mut readings = Vec::new();
        if without.matches('.').count() <= 1 {
            readings.push(without);
        }
        if whole.matches(',').count() == 1 {
            let point = whole.replace('.', "").replace(',', ".");
            readings.insert(0, point);
        }
        let readings: Vec<String> = readings.iter().map(|r| format!("`{r}`")).collect();
        Err(self.error(
            comma,
            format_args!(
                "a comma is not read, because it is a decimal point here and a separator there: write {}",
                readings.join(" or ")
            ),
        ))
    }

    /// `^23`, `^-3`, `**3`, `²³` after a 10.
    fn exponent_of_ten(&mut self) -> Result<i64, SymplexError> {
        let at = self.at;
        let found = if self.take(|c| c == '^') || self.take_text("**") {
            let bracket = self.take(|c| c == '(');
            let e = self.signed_digits();
            if bracket && !self.take(|c| c == ')') {
                None
            } else {
                e
            }
        } else {
            self.raised()
        };
        found.ok_or_else(|| self.error(at, "the power of ten is a whole number, `10^-3`"))
    }

    /// A whole number, with a sign.  A long one is too large for everything
    /// that follows, and stays that.
    fn signed_digits(&mut self) -> Option<i64> {
        let start = self.at;
        let negative = self.take(is_minus);
        if !negative {
            self.take(|c| c == '+');
        }
        let digits = self.run(|c| c.is_ascii_digit());
        if digits.is_empty() {
            self.at = start;
            return None;
        }
        let value = digits.parse::<i64>().unwrap_or(1 << 60);
        Some(if negative { -value } else { value })
    }

    /// Is it a superscript, also one behind an ordinary minus, `s−¹`?
    fn raised_follows(&self) -> bool {
        let digit = |c: Option<char>| c.is_some_and(|c| superscript(c).is_some());
        let mut next = self.rest().chars();
        match next.next() {
            Some(c) if is_minus(c) => digit(next.next()),
            c => digit(c),
        }
    }

    /// A whole number in superscripts.
    fn raised(&mut self) -> Option<i64> {
        let minus = self.take(is_minus);
        let text: String = self
            .run(|c| superscript(c).is_some())
            .chars()
            .filter_map(superscript)
            .collect();
        match text.trim_start_matches(['+', '-']) {
            digits if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) => {
                let value = text.parse().unwrap_or(1 << 60);
                match (minus, value) {
                    (true, value) if value < 0 => None,
                    (true, value) => Some(-value),
                    (false, value) => Some(value),
                }
            }
            _ => None,
        }
    }

    // ── Units ────────────────────────────────────────────────────────────

    /// `5·m` and `5*m` are 5 m.
    fn unit_after_number(&mut self) -> Result<AnyUnit, SymplexError> {
        if self.take(is_dot) {
            self.spaces();
        }
        self.unit()
    }

    /// A unit, up to the end, a bracket, or the number that follows.
    fn unit(&mut self) -> Result<AnyUnit, SymplexError> {
        let mut groups: Vec<Group> = Vec::new();
        let mut group = Group {
            total: AnyUnit::one(),
            joint: Joint::Times,
            root: false,
            stroke: false,
            start: self.at,
        };
        // `1/s`, `/s`, `per second`
        let mut joint = self.opening(&mut group);
        loop {
            self.spaces();
            let start = self.at;
            let root = self.take(|c| c == '√') || self.take_root();
            if self.take(|c| c == '(') {
                if groups.len() >= MAX_DEPTH {
                    return Err(self.error(start, "too many parentheses"));
                }
                let inner = Group {
                    total: AnyUnit::one(),
                    joint,
                    root,
                    stroke: false,
                    start: self.at,
                };
                groups.push(std::mem::replace(&mut group, inner));
                self.spaces();
                group.start = self.at;
                joint = self.opening(&mut group);
                continue;
            }
            let unit = self.named_unit()?;
            let mut term = (unit, joint, root, start);
            // The term is complete; it may complete groups.
            loop {
                let (unit, joint, root, start) = term;
                let unit = if root {
                    self.placed(start, unit.try_sqrt())?
                } else {
                    unit
                };
                let halves = self.power()?;
                let unit = match halves {
                    None => unit,
                    // √m² is √(m²) for one reader and m for another.
                    Some(_) if root => {
                        return Err(
                            self.error(start, "a root of a power needs parentheses: `√(m^2)`")
                        );
                    }
                    Some(halves) => self.placed(start, half_steps(&unit, halves))?,
                };
                let total = match joint {
                    Joint::Times => group.total.try_mul(&unit),
                    Joint::Per => group.total.try_div(&unit),
                };
                group.total = self.placed(start, total)?;
                let here = self.at;
                self.spaces();
                if self.peek() == Some(')') && !groups.is_empty() {
                    self.take(|_| true);
                    if let Some(outer) = groups.pop() {
                        let inner = std::mem::replace(&mut group, outer);
                        term = (inner.total, inner.joint, inner.root, inner.start);
                        continue;
                    }
                }
                self.at = here;
                break;
            }
            match self.joint(&mut group)? {
                Some(next) => joint = next,
                None if groups.is_empty() => return Ok(group.total),
                None => return Err(self.unexpected("`)`")),
            }
        }
    }

    /// An error of the arithmetic, with the text.
    fn placed<T>(&self, at: usize, result: Result<T, SymplexError>) -> Result<T, SymplexError> {
        result.map_err(|e| match e {
            SymplexError::InvalidArgument { reason, .. } => self.error(at, reason),
            other => other,
        })
    }

    /// The 1 of `1/s`, and the stroke behind it.
    fn opening(&mut self, group: &mut Group) -> Joint {
        let start = self.at;
        if self.take(|c| c == '1') {
            self.spaces();
        }
        if self.take(is_stroke) || self.take_per() {
            group.stroke = true;
            Joint::Per
        } else {
            self.at = start;
            Joint::Times
        }
    }

    /// `sqrt` before a parenthesis.
    fn take_root(&mut self) -> bool {
        let start = self.at;
        let found = self.take_text("sqrt") && self.peek() == Some('(');
        if !found {
            self.at = start;
        }
        found
    }

    fn take_per(&mut self) -> bool {
        let start = self.at;
        let found = self.run(is_inner) == "per";
        if !found {
            self.at = start;
        }
        found
    }

    /// What joins the next unit; `None` at the end, or before a number.
    fn joint(&mut self, group: &mut Group) -> Result<Option<Joint>, SymplexError> {
        let space = self.spaces();
        let at = self.at;
        let Some(c) = self.peek() else {
            return Ok(None);
        };
        if self.take(is_stroke) || space && self.take_per() {
            group.stroke = true;
            return Ok(Some(Joint::Per));
        }
        // `N.m`, but `5 ft .5 in`
        let point = c == '.' && !space && self.rest().chars().nth(1).is_some_and(is_letter);
        let dot = is_dot(c) || point;
        let begins = is_letter(c) || is_degree(c) || is_sign(c) || matches!(c, '√' | '(');
        // `MPa√m`: the root separates.
        if dot || begins && (space || c == '√') {
            if dot {
                self.take(|_| true);
            }
            if group.stroke {
                return Err(self.ambiguous(group, at));
            }
            return Ok(Some(Joint::Times));
        }
        let digit = self
            .rest()
            .chars()
            .nth(1)
            .is_some_and(|c| c.is_ascii_digit());
        if c == '.' && !digit {
            return Err(self.error(at, "a unit has no full stop behind it: `in`, not `in.`"));
        }
        if begins && group.stroke {
            return Err(self.ambiguous(group, at));
        }
        if begins {
            return Err(self.error(
                at,
                "two units need a sign between them: `N·m`, `N*m` or `N m`",
            ));
        }
        if is_minus(c) && !space {
            return Err(self.error(at, "a hyphen joins no units: write `N·m`, `N*m` or `N m`"));
        }
        if matches!(c, '^') {
            return Err(self.error(at, "a second power: write one, `m^6`"));
        }
        Ok(None)
    }

    /// `J/kg K`: J/(kg·K) or J·K/kg?
    fn ambiguous(&mut self, group: &Group, at: usize) -> SymplexError {
        // `per second squared`
        let word = self.run(is_letter);
        if let Some(hint) = hint(word) {
            return self.error(at, format_args!("`{word}`: {hint}"));
        }
        self.at -= word.len();
        let before = self.text.get(group.start..at).unwrap_or_default().trim();
        let next = self.run(|c| !c.is_whitespace() && !is_stroke(c) && c != ')');
        let next = next.trim_matches(is_dot);
        let (up, down) = before
            .split_once(is_stroke)
            .map_or((before, ""), |(up, down)| (up.trim(), down.trim()));
        let hint = if down.is_empty() || next.is_empty() || down.contains(is_stroke) {
            String::new()
        } else {
            let up = if up.is_empty() { "1" } else { up };
            let above = if up == "1" {
                next.to_owned()
            } else {
                format!("{up}·{next}")
            };
            format!(": write `{up}/({down}·{next})` or `{above}/{down}`")
        };
        self.error(
            at,
            format_args!("after a stroke a product needs parentheses{hint}"),
        )
    }

    /// The power behind a unit, in half steps.
    fn power(&mut self) -> Result<Option<i8>, SymplexError> {
        let at = self.at;
        let halves = if self.take(|c| c == '^') || self.take_text("**") {
            if self.take(|c| c == '(') {
                self.spaces();
                let up = self.signed_digits();
                self.spaces();
                let down = if self.take(is_stroke) {
                    self.spaces();
                    self.signed_digits()
                } else {
                    Some(1)
                };
                self.spaces();
                if !self.take(|c| c == ')') {
                    return Err(self.unexpected("`)` behind the power"));
                }
                match (up, down) {
                    (Some(up), Some(1)) => up.checked_mul(2),
                    (Some(up), Some(2)) => Some(up),
                    _ => None,
                }
            } else {
                let minus = self.peek().is_some_and(is_minus);
                let whole = self.signed_digits().and_then(|n| n.checked_mul(2));
                let half = self.take_text(".5");
                if !half {
                    self.take_text(".0");
                }
                whole.and_then(|n| {
                    n.checked_add(match (half, minus) {
                        (false, _) => 0,
                        (true, false) => 1,
                        (true, true) => -1,
                    })
                })
            }
        } else if self.raised_follows() {
            self.raised().and_then(|n| n.checked_mul(2))
        } else {
            return self.glued();
        };
        let mut next = self.rest().chars();
        let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
        // `m^2.s` is a product.
        let more = match next.next() {
            Some('.') => digit(next.next()),
            c => digit(c),
        };
        if more {
            return Err(self.error(at, "a power is a whole number or a half, `m^2`, `m^(1/2)`"));
        }
        match halves.map(i8::try_from) {
            Some(Ok(halves)) if halves > i8::MIN => Ok(Some(halves)),
            Some(_) => Err(self.error(at, "a power beyond ±63")),
            None => Err(self.error(at, "a power is a whole number or a half, `m^2`, `m^(1/2)`")),
        }
    }

    /// `m2`, `m3`, `s-1`: a power without a sign.  Only what nobody means
    /// otherwise: in `1h30` the 30 are minutes.
    fn glued(&mut self) -> Result<Option<i8>, SymplexError> {
        let at = self.at;
        let minus = self.take(is_minus);
        let digits = self.run(|c| c.is_ascii_digit());
        let mut next = self.rest().chars();
        let ends = match next.next() {
            // `m-1.s-1`, and not `6.5 in`
            Some('.') => next.next().is_some_and(is_letter),
            Some(c) => !(c.is_alphanumeric() || is_degree(c) || is_sign(c)),
            None => true,
        };
        // `1 e3 m` is a thousand metres with a blank too many.
        let mut before = self.text.get(..at).unwrap_or_default().chars().rev();
        let charge = before.next() == Some('e') && !before.next().is_some_and(is_inner);
        if charge && !digits.is_empty() {
            return Err(self.error(
                at,
                format_args!(
                    "a power of ten is written without a blank, `1e{0}{digits}`; the elementary \
                     charge to a power is `e^{0}{digits}`",
                    if minus { "-" } else { "" }
                ),
            ));
        }
        let value = digits.parse::<i8>().ok();
        match (minus, value) {
            _ if digits.is_empty() => {
                self.at = at;
                Ok(None)
            }
            (true, Some(n @ 1..=6)) if ends => Ok(Some(-2 * n)),
            (false, Some(n @ 2..=3)) if ends => Ok(Some(2 * n)),
            // `1h30min`: the next number.
            (false, _) if !ends => {
                self.at = at;
                Ok(None)
            }
            _ => Err(self.error(
                at,
                format_args!(
                    "{} without a unit: a power is written `^{}{digits}`",
                    self.text.get(at..self.at).unwrap_or_default(),
                    if minus { "-" } else { "" }
                ),
            )),
        }
    }

    /// A unit by its name.
    fn named_unit(&mut self) -> Result<AnyUnit, SymplexError> {
        let start = self.at;
        if let Some(unit) = self.own_unit() {
            return Ok(unit);
        }
        if self.peek().is_some_and(|c| c.is_ascii_digit()) {
            return Err(self.error(start, self.number_in_a_unit()));
        }
        let Some(c) = self.peek() else {
            return Err(self.unexpected("a unit"));
        };
        if is_sign(c) {
            self.take(|_| true);
        } else if is_degree(c) {
            // `°C`, `°F`, or an angle.
            self.take(|_| true);
            self.run(is_inner);
        } else if is_letter(c) {
            // The index of `g_0`, `mu_0` as the ASCII style writes it.
            if self.run(is_inner).ends_with('_') {
                self.take(|c| c == '0');
            }
        } else {
            return Err(self.unexpected("a unit"));
        }
        let name = fold(self.text.get(start..self.at).unwrap_or_default());
        if let Some(unit) = self.pair(&name, start)? {
            return Ok(unit);
        }
        if let Some((_, formula)) = FORMULAS.iter().find(|f| f.0 == name) {
            // `Nm²` is N·m² in every book, and (N·m)² by the letter.
            if formula.replace('·', "") == name
                && let Some(halves) = self.power()?
            {
                let power = if halves % 2 == 0 {
                    (halves / 2).to_string()
                } else {
                    format!("({halves}/2)")
                };
                return Err(self.error(
                    start,
                    format_args!(
                        "a power behind `{name}`: write `{formula}^{power}` or `({formula})^{power}`"
                    ),
                ));
            }
            return UnitNames::standard().unit(formula);
        }
        INDEX.find(&name).ok_or_else(|| self.unknown(&name, start))
    }

    /// What to write for a number where a unit has to stand.
    fn number_in_a_unit(&self) -> &'static str {
        let before = self.text.get(..self.at).unwrap_or_default().trim_end();
        if before.is_empty() {
            return "a number, expected a unit alone; both together are a quantity";
        }
        let power = before.trim_end_matches(is_stroke).trim_end();
        let base = power.trim_end_matches(|c: char| c.is_ascii_digit());
        if power.len() < before.len() && base.len() < power.len() && base.ends_with(['^', '-', '*'])
        {
            "a number, expected a unit; a root is `m^(1/2)`"
        } else {
            "a number, expected a unit: a unit has no factor inside, write 7.8 L/100km as \
             `0.078 L/km`, or give the unit a name with `UnitNames::with`"
        }
    }

    /// A name that the program added.
    fn own_unit(&mut self) -> Option<AnyUnit> {
        let rest = self.rest();
        let (name, unit) = self.names.own.iter().find(|(name, _)| {
            let ends = |rest: &str| {
                let (last, next) = (name.chars().next_back(), rest.chars().next());
                let word = last.is_some_and(|c| c.is_alphanumeric() || is_degree(c));
                !(word && next.is_some_and(is_inner))
            };
            !name.is_empty() && rest.strip_prefix(name.as_str()).is_some_and(ends)
        })?;
        self.at += name.len();
        Some(unit.clone())
    }

    /// A name of two or three words: `nautical mile`, `light-year`, `fl oz`.
    fn pair(&mut self, first: &str, start: usize) -> Result<Option<AnyUnit>, SymplexError> {
        let end = self.at;
        let mut name = first.to_owned();
        let mut found = None;
        for _ in 0..2 {
            if !self.take(|c| c == '-') && !self.spaces() {
                break;
            }
            let word = self.run(is_letter);
            if word.is_empty() {
                break;
            }
            name.push('_');
            name.push_str(&fold(word));
            let small = name.to_lowercase();
            if doubtful(&small).is_some() {
                return Err(self.unknown(&small, start));
            }
            // Not among the symbols: `m e` is no electron mass, `m_e`.
            if let Some(&at) = INDEX.long.get(&small) {
                found = INDEX.units.get(at).map(|unit| (unit.clone(), self.at));
            } else if let Some(unit) = INDEX.prefixed(&small, true) {
                found = Some((unit, self.at));
            }
        }
        self.at = end;
        Ok(found.map(|(unit, end)| {
            self.at = end;
            unit
        }))
    }

    /// Why a name is not read.
    fn unknown(&self, name: &str, start: usize) -> SymplexError {
        if let Some(choices) = doubtful(name).or_else(|| doubtful(&name.to_lowercase())) {
            return self.error(
                start,
                format_args!(
                    "`{}` has several meanings: write {choices}; `UnitNames::with` settles it for a program",
                    name.replace('_', " ")
                ),
            );
        }
        if let Some(hint) = hint(name) {
            return self.error(start, format_args!("`{name}`: {hint}"));
        }
        let bare = PREFIXES.iter().find_map(|Prefix { symbol, word, .. }| {
            let rest = name
                .strip_prefix(symbol)
                .or_else(|| name.strip_prefix(word))?;
            let is_bare = INDEX.symbols.contains_key(rest) || INDEX.long.contains_key(rest);
            (is_bare && INDEX.prefixed(rest, false).is_none()).then_some(rest)
        });
        if let Some(rest) = bare
            && INDEX.close_to(name).iter().all(|c| c.contains('·'))
        {
            let joined = INDEX.close_to(name).join("`, `");
            let hint = if joined.is_empty() {
                String::new()
            } else {
                format!("; a product is written `{joined}`")
            };
            return self.error(
                start,
                format_args!(
                    "the unit `{name}` is unknown: `{rest}` does not take this prefix{hint}"
                ),
            );
        }
        if let Some(stem) = name.strip_suffix('s')
            && INDEX.find(stem).is_some()
        {
            return self.error(
                start,
                format_args!(
                    "the unit `{name}` is unknown: a symbol has no plural, write `{stem}`, or \
                     `{stem}·s` for a product with seconds"
                ),
            );
        }
        let short: String = name.chars().take(24).collect();
        let close = if short.len() == name.len() {
            INDEX.close_to(name)
        } else {
            Vec::new()
        };
        let close: Vec<String> = close.iter().map(|c| format!("`{c}`")).collect();
        if close.is_empty() {
            self.error(start, format_args!("the unit `{short}` is unknown"))
        } else {
            self.error(
                start,
                format_args!(
                    "the unit `{short}` is unknown; near it: {}",
                    close.join(", ")
                ),
            )
        }
    }
}

fn hint(name: &str) -> Option<&'static str> {
    HINTS.iter().find(|h| h.0 == name).map(|h| h.1)
}

// ═══════════════════════════════════════════════════════════════════════════
// The ways in
// ═══════════════════════════════════════════════════════════════════════════

/// [`AnyUnit::parse`].
impl FromStr for AnyUnit {
    type Err = SymplexError;
    fn from_str(text: &str) -> Result<Self, SymplexError> {
        AnyUnit::parse(text)
    }
}

/// A unit for the types: `let u: Unit<kind::Velocity> = "km/h".parse()?;`.  The
/// kind that is asked for is checked, as by [`AnyUnit::try_into_unit`].
///
/// ```
/// use symplex::quantities::{kind, unit::*, Unit};
///
/// let wanted: Unit<kind::Length> = "mi".parse()?;
/// assert_eq!((8.04672 * KILOMETER).in_unit(wanted), 5.0);
/// assert!("kg".parse::<Unit<kind::Length>>().is_err());
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
impl<K: QuantityKind> FromStr for Unit<K> {
    type Err = SymplexError;
    fn from_str(text: &str) -> Result<Self, SymplexError> {
        let names = UnitNames::standard();
        names.for_kind::<K>().unit(text)?.try_into_unit()
    }
}

/// What is read from a text alone: the fast quantities.  An exact number
/// lives in a context.
#[diagnostic::on_unimplemented(
    message = "`parse()` reads a fast quantity, `Velocity<f64>`, and an exact one is read in a context: `Velocity::parse_in(&ctx, text)`",
    label = "exact: here `<f64>` is missing",
    note = "`Velocity` is short for `Velocity<Ex>`; `AnyQuantity` is the fast one, `AnyQuantity<f64>`"
)]
pub trait ReadFromText: Sized {
    fn read_text(text: &str) -> Result<Self, SymplexError>;
}

#[diagnostic::do_not_recommend]
impl ReadFromText for AnyQuantity<f64> {
    fn read_text(text: &str) -> Result<Self, SymplexError> {
        UnitNames::standard().quantity(text)
    }
}

#[diagnostic::do_not_recommend]
impl<K: QuantityKind> ReadFromText for Quantity<K, f64> {
    fn read_text(text: &str) -> Result<Self, SymplexError> {
        UnitNames::standard().quantity_of(text)
    }
}

/// `"9.81 m/s^2".parse::<AnyQuantity>()`: the number rounded to an `f64`
/// once, times the unit as in `9.81 * (METER / SECOND.pow::<2>())`.  An exact
/// quantity is read with [`parse_in`](AnyQuantity::parse_in).
impl<V: Storage> FromStr for AnyQuantity<V>
where
    AnyQuantity<V>: ReadFromText,
{
    type Err = SymplexError;
    fn from_str(text: &str) -> Result<Self, SymplexError> {
        Self::read_text(text)
    }
}

/// `"90 km/h".parse::<Velocity<f64>>()`: a quantity of another kind is an
/// error.
///
/// ```
/// use symplex::quantities::*;
///
/// let v: Velocity<f64> = "90 km/h".parse()?;
/// assert_eq!(v.to_string(), "25 m/s");
/// let e = "9.81 m/s^2".parse::<Velocity<f64>>().unwrap_err();
/// assert_eq!(
///     e.to_string(),
///     "reading a quantity: invalid argument: \"9.81 m/s^2\" is an Acceleration (m/s²), expected a Velocity (m/s)"
/// );
/// // The kind decides what a degree is: a place on the scale or a distance.
/// assert_eq!("20 °C".parse::<Temperature<f64>>()?.to_string(), "293.15 K");
/// assert_eq!("20 °C".parse::<TemperatureDifference<f64>>()?.to_string(), "20 K");
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
impl<K: QuantityKind, V: Storage> FromStr for Quantity<K, V>
where
    Quantity<K, V>: ReadFromText,
{
    type Err = SymplexError;
    fn from_str(text: &str) -> Result<Self, SymplexError> {
        Self::read_text(text)
    }
}

impl AnyQuantity<Ex> {
    /// Reads a quantity exactly.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::AnyQuantity;
    ///
    /// let ctx = Context::new();
    /// let g = AnyQuantity::parse_in(&ctx, "9.81 m/s^2")?;
    /// assert_eq!(*g.si(), ctx.rational(981, 100));
    /// assert_eq!(g.to_string(), "981/100 [m/s²]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`UnitNames::exact_quantity`].
    pub fn parse_in(ctx: &Context, text: &str) -> Result<Self, SymplexError> {
        UnitNames::standard().exact_quantity(ctx, text)
    }
}

impl<K: QuantityKind> Quantity<K> {
    /// Reads an exact quantity of this kind: `Length::parse_in(&ctx, "5 ft 6 in")`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::Length;
    ///
    /// let ctx = Context::new();
    /// assert_eq!(Length::parse_in(&ctx, "5 ft 6 in")?.to_string(), "4191/2500 [m]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`UnitNames::exact_quantity_of`].
    pub fn parse_in(ctx: &Context, text: &str) -> Result<Self, SymplexError> {
        UnitNames::standard().exact_quantity_of(ctx, text)
    }
}
