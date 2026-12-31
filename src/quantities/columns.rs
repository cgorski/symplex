//! Columns of measurements: numbers with one unit and a title, as they stand
//! in a table.

use std::fmt;

use super::any::{AnyQuantity, AnyUnit};
use super::fast::reason;
use super::kinds::{MeasuredIn, QuantityKind};
use super::parse::UnitNames;
use super::quantity::Quantity;
use super::storage::Arithmetic as _;
use super::units::Unit;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;

/// How a header names its unit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Form {
    /// `distance [km]`
    Square,
    /// `distance (km)`
    Round,
    /// `distance / km`
    Stroke,
    /// `count`: a pure number.
    Bare,
}

/// A header, taken apart.
#[derive(Clone, Debug)]
struct Header {
    title: String,
    /// Empty in the form [`Form::Bare`].
    unit: String,
    form: Form,
}

impl Header {
    /// The unit is what stands in square brackets, wherever they are; or else
    /// in round ones at the end; or else what follows the first stroke: one
    /// with spaces if there is one, because a title may have one without,
    /// `load/unload time / s`.
    fn read(text: &str) -> Self {
        let text = text.trim();
        let parts = |title: &str, unit: &str, form| Header {
            title: title.trim().to_owned(),
            unit: unit.trim().to_owned(),
            form,
        };
        if let Some((before, after)) = text.rfind(']').map(|at| text.split_at(at + 1))
            && let Some((title, unit)) = last_group(before, '[', ']')
        {
            // `speed [km/h] (mean)`
            let title = format!("{} {}", title.trim(), after.trim());
            return parts(&title, unit, Form::Square);
        }
        if let Some((title, unit)) = last_group(text, '(', ')')
            // `v / (km/h)` and `k / W/(m·K)` have a stroke before it.
            && !title.trim_end().ends_with(['/', '·', '*'])
        {
            return parts(title, unit, Form::Round);
        }
        match text.split_once(" / ").or_else(|| text.split_once('/')) {
            Some((title, unit)) => parts(title, unit, Form::Stroke),
            None => parts(text, "", Form::Bare),
        }
    }

    /// Another unit of the dimension of `unit`, in brackets at the end of the
    /// title: `v (m/s) [km/h]`.
    fn second_unit(&self, unit: &AnyUnit, names: &UnitNames) -> Option<AnyUnit> {
        let (_, text) = last_group(&self.title, '(', ')')
            .or_else(|| last_group(&self.title, '[', ']'))
            .filter(|(_, text)| !text.trim().is_empty())?;
        let second = names.unit(text).ok()?;
        (second.dimension() == unit.dimension() && second != *unit).then_some(second)
    }
}

/// `text` in front of the bracket that its last character closes, and what
/// stands in that bracket.
fn last_group(text: &str, open: char, close: char) -> Option<(&str, &str)> {
    let inside = text.strip_suffix(close)?;
    let mut depth = 1_usize;
    for (at, c) in inside.char_indices().rev() {
        if c == close {
            depth += 1;
        } else if c == open {
            depth -= 1;
            if depth == 0 {
                return Some((&inside[..at], &inside[at + open.len_utf8()..]));
            }
        }
    }
    None
}

/// The number in a cell: that of a quantity without a unit, in decimals.
fn number(cell: &str) -> Result<f64, String> {
    let text = cell.trim();
    if text.is_empty() {
        return Err("the cell is empty".into());
    }
    // Neither `1/2` nor `45%`; a minus from a typeset table is U+2212.
    let is_decimal = |c: char| c.is_ascii_digit() || matches!(c, '.' | '+' | '-' | '−' | 'e' | 'E');
    if text.chars().all(is_decimal) {
        match UnitNames::standard().quantity(text) {
            // `1e` is an elementary charge.
            Ok(q) if q.dimension() == DimValue::default() => return Ok(*q.si()),
            Err(SymplexError::InvalidArgument { .. }) => {
                return Err(format!("`{text}` is beyond the range of an f64"));
            }
            _ => {}
        }
    }
    Err(if text.contains(',') {
        format!("`{text}` has a comma: write a decimal point, and no separator between thousands")
    } else {
        format!("`{text}` is not a number")
    })
}

/// The numbers below a header, as they stand there.
fn read_cells<C: AsRef<str>>(
    operation: &'static str,
    header: &str,
    cells: impl IntoIterator<Item = C>,
) -> Result<Vec<f64>, SymplexError> {
    let cells = cells.into_iter().enumerate();
    cells
        .map(|(row, cell)| {
            number(cell.as_ref()).map_err(|why| {
                let place = format!("row {} below the header `{}`", row + 1, header.trim());
                SymplexError::invalid_argument(operation, format!("{place}: {why}"))
            })
        })
        .collect()
}

/// A header and its unit, as `typed` takes it; `own` is the unit of the kind
/// that is asked for, for the messages.
fn read_header<U>(
    operation: &'static str,
    header: &str,
    names: &UnitNames,
    own: &str,
    typed: impl FnOnce(&AnyUnit) -> Result<U, SymplexError>,
) -> Result<(Header, U), SymplexError> {
    let read = Header::read(header);
    let own = if own.is_empty() { "1" } else { own };
    let unit = match read.unit.as_str() {
        // A pure number, as a table writes it.
        "-" | "–" | "−" => Ok(AnyUnit::one()),
        name => names.unit(name),
    };
    let is_unit = unit.is_ok();
    let unit = unit.and_then(|unit| match read.second_unit(&unit, names) {
        None => typed(&unit),
        Some(second) => Err(SymplexError::invalid_argument(
            operation,
            format!("it names two units, `{second}` and `{unit}`"),
        )),
    });
    match unit {
        Ok(unit) => Ok((read, unit)),
        Err(e) => {
            let (title, text) = (&read.title, header.trim());
            let why = match read.form {
                Form::Bare => {
                    format!("it names no unit; write it behind the title, as in `{title} [{own}]`")
                }
                Form::Square => reason(e),
                Form::Round if is_unit => reason(e),
                Form::Round => format!(
                    "{}; if `({})` belongs to the title, write the unit behind it, as in `{text} [{own}]`",
                    reason(e),
                    read.unit
                ),
                Form::Stroke => format!(
                    "{}; a unit with a stroke stands in brackets, as in `speed [km/h]`",
                    reason(e)
                ),
            };
            Err(SymplexError::invalid_argument(
                operation,
                format!("the header `{header}`: {why}"),
            ))
        }
    }
}

/// A column of measurements: numbers in the unit in which they were measured,
/// and a title.
///
/// The numbers stay as they are; [`get`](Self::get) and [`iter`](Self::iter)
/// give each of them as a [`Quantity`] when it is asked for.
///
/// ```
/// use symplex::quantities::{kind, unit::*, Column, Length};
///
/// let run = Column::<kind::Length>::parse("distance [km]", ["1.5", "2", "10"])?;
/// assert_eq!(run.title(), "distance");
/// assert_eq!(run.get(1), Some(2.0 * KILOMETER));
/// assert_eq!(run.iter().sum::<Length<f64>>(), 13.5 * KILOMETER);
/// assert_eq!(run.in_unit(METER), [1500.0, 2000.0, 10000.0]);
/// assert_eq!(run.header(), "distance [km]");
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// # Headers
///
/// | written | |
/// |---|---|
/// | `distance [km]` | square brackets go before the other forms, also in `distance [km] (total)` |
/// | `distance (km)` | at the end; the last bracket, if there are several |
/// | `distance / km` | as in ISO 80000; `v / (km/h)` and `v / km/h` are one |
/// | `count`, `count [1]`, `count [-]` | a pure number |
///
/// A header without a unit is an error for every other kind, and so is one with
/// two units, `v (m/s) [km/h]`.
pub struct Column<K> {
    title: String,
    form: Form,
    /// Is the unit written in ASCII?
    ascii: bool,
    unit: Unit<K>,
    values: Vec<f64>,
    /// Do the numbers lie on a curve, and were not measured?  A plot joins
    /// them without dots.
    computed: bool,
}

impl<K: QuantityKind> Column<K> {
    /// The numbers `values`, measured in `unit`.
    pub fn new(title: impl Into<String>, unit: Unit<K>, values: Vec<f64>) -> Self {
        Column {
            title: title.into(),
            form: Form::Square,
            ascii: true,
            unit,
            values,
            computed: false,
        }
    }

    /// The same column, as points of a curve.
    pub(super) fn computed(self) -> Self {
        let computed = true;
        Column { computed, ..self }
    }

    pub(super) fn is_computed(&self) -> bool {
        self.computed
    }

    /// Quantities as a column in `unit`, to be written into a table.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, *};
    ///
    /// const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
    /// let speeds = [25.0, 30.0].map(|v| Velocity::of(v * METER / (1.0 * SECOND)));
    /// let column = Column::from_quantities("speed", KMH, speeds);
    /// assert_eq!(column.header(), "speed [km/h]");
    /// assert_eq!(column.values(), [90.0, 108.0]);
    /// ```
    pub fn from_quantities(
        title: impl Into<String>,
        unit: Unit<K>,
        quantities: impl IntoIterator<Item = Quantity<K, f64>>,
    ) -> Self {
        let values = quantities.into_iter().map(|q| q.value.count_in(&unit));
        let values = values.collect();
        Self::new(title, unit, values)
    }

    /// Numbers under a header that names their unit.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the header names no unit of a
    /// `K`.
    pub fn with_header(header: &str, values: Vec<f64>) -> Result<Self, SymplexError> {
        Self::empty("Column::with_header", header, &UnitNames::standard())
            .map(|column| Column { values, ..column })
    }

    /// The cells of a column, as text, under a header that names their unit.
    ///
    /// ```
    /// use symplex::quantities::{kind, Column};
    ///
    /// let e = Column::<kind::Time>::parse("time / s", ["0.1", "", "0.3"]).unwrap_err();
    /// assert!(e.to_string().ends_with("row 2 below the header `time / s`: the cell is empty"));
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the header names no unit of a `K`,
    /// and for a cell that is empty or no finite number, with its row: 1 is
    /// the first below the header.
    pub fn parse<C: AsRef<str>>(
        header: &str,
        cells: impl IntoIterator<Item = C>,
    ) -> Result<Self, SymplexError> {
        Self::read("Column::parse", header, cells, &UnitNames::standard())
    }

    fn read<C: AsRef<str>>(
        operation: &'static str,
        header: &str,
        cells: impl IntoIterator<Item = C>,
        names: &UnitNames,
    ) -> Result<Self, SymplexError> {
        let column = Self::empty(operation, header, names)?;
        let values = read_cells(operation, header, cells)?;
        Ok(Column { values, ..column })
    }

    /// The column of a header, without numbers.
    fn empty(
        operation: &'static str,
        header: &str,
        names: &UnitNames,
    ) -> Result<Self, SymplexError> {
        let own = super::quantity::unit_of::<K>(super::text::Style::Unicode);
        let (read, unit) = read_header(operation, header, names, &own, AnyUnit::try_into_unit)?;
        let ascii = read.unit.is_ascii();
        let Header { title, form, .. } = read;
        Ok(Column {
            title,
            form,
            ascii,
            unit,
            values: Vec::new(),
            computed: false,
        })
    }

    /// The title, without the unit.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// The same column under another title.
    ///
    /// ```
    /// use symplex::quantities::{unit::METER, Column};
    ///
    /// let height = Column::new("h", METER, vec![1.5, 2.0]).with_title("height");
    /// assert_eq!(height.header(), "height [m]");
    /// ```
    #[must_use]
    pub fn with_title(self, title: impl Into<String>) -> Self {
        let title = title.into();
        Column { title, ..self }
    }

    /// The unit in which the numbers were measured.
    pub fn unit(&self) -> Unit<K> {
        self.unit
    }

    /// The title and the unit, for a table that is written: in the form in
    /// which they were read, with `°C` or `degC` as it was there, and else as
    /// `distance [km]`, in ASCII.  It is read back.
    pub fn header(&self) -> String {
        let unit = if self.ascii {
            format!("{:#}", self.unit)
        } else {
            self.unit.to_string()
        };
        self.headed(&self.title, &unit)
    }

    /// A title and a unit in the form of this column.
    pub(super) fn headed(&self, title: &str, unit: &str) -> String {
        let header = match self.form {
            _ if unit.is_empty() => title.to_owned(),
            Form::Square | Form::Bare => format!("{title} [{unit}]"),
            Form::Round => format!("{title} ({unit})"),
            Form::Stroke if unit.contains('/') => format!("{title} / ({unit})"),
            Form::Stroke => format!("{title} / {unit}"),
        };
        header.trim_start().to_owned()
    }

    /// The numbers as they were measured, in [`unit`](Self::unit).
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Has it no rows?
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The quantity in a row, counted from 0.
    pub fn get(&self, row: usize) -> Option<Quantity<K, f64>> {
        self.values.get(row).map(|&value| value * self.unit)
    }

    /// The quantities, row by row.
    pub fn iter(
        &self,
    ) -> impl DoubleEndedIterator<Item = Quantity<K, f64>> + ExactSizeIterator + '_ {
        self.values.iter().map(|&value| value * self.unit)
    }

    /// The numbers in another unit.
    pub fn in_unit<U>(&self, unit: Unit<U>) -> Vec<f64>
    where
        K: MeasuredIn<U>,
    {
        self.iter().map(|q| q.in_unit(unit)).collect()
    }

    /// The arithmetic mean; `None` without rows.  Temperatures have a mean,
    /// although they have no sum.
    ///
    /// ```
    /// use symplex::quantities::{kind, unit::CELSIUS, Column};
    ///
    /// let day = Column::<kind::Temperature>::parse("outside [°C]", ["12", "18", "15"])?;
    /// let mean = day.mean().expect("three rows");
    /// assert_eq!(format!("{:.1}", mean.in_unit(CELSIUS)), "15.0");
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    pub fn mean(&self) -> Option<Quantity<K, f64>> {
        if self.is_empty() {
            return None;
        }
        // Of the numbers as measured: on a scale with a zero of its own the
        // mean is the same in every unit.
        let sum: f64 = self.values.iter().sum();
        Some(sum / self.values.len() as f64 * self.unit)
    }
}

impl<K> Clone for Column<K> {
    fn clone(&self) -> Self {
        Column {
            title: self.title.clone(),
            form: self.form,
            ascii: self.ascii,
            unit: self.unit,
            values: self.values.clone(),
            computed: self.computed,
        }
    }
}

impl<K: QuantityKind> fmt::Debug for Column<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Column")
            .field("header", &self.header())
            .field("values", &self.values)
            .finish()
    }
}

/// A table of text whose headers name units: the rows of a CSV file, split
/// into cells by the reader of your choice.
///
/// ```
/// use symplex::quantities::{kind, Table, Velocity};
///
/// let file = "runner,distance [km],time [min]\nAda,10,42.5\nBen,5,20\n";
/// let table = Table::from_rows(file.lines().map(|line| line.split(',')))?;
///
/// let distance = table.column::<kind::Length>("distance")?;
/// let time = table.column::<kind::Time>("time")?;
/// let speeds: Vec<String> = distance
///     .iter()
///     .zip(time.iter())
///     .map(|(s, t)| format!("{:.2}", Velocity::of(s / t)))
///     .collect();
/// assert_eq!(speeds, ["3.92 m/s", "4.17 m/s"]);
/// assert_eq!(table.cells("runner")?, ["Ada", "Ben"]);
///
/// // A column of something else is an error, not a wrong number.
/// assert!(table.column::<kind::Mass>("distance").is_err());
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// Nothing is read before it is asked for, so a table may have columns of
/// names and dates beside those of numbers.  In a table where every cell has a
/// unit of its own, read the cells:
///
/// ```
/// use symplex::quantities::{Table, Velocity};
///
/// let table = Table::from_rows([["speed"], ["36 km/h"], ["12 m/s"]])?;
/// let speeds: Vec<Velocity<f64>> =
///     table.cells("speed")?.iter().map(|cell| cell.parse()).collect::<Result<_, _>>()?;
/// assert_eq!(speeds[0].to_string(), "10 m/s");
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Table {
    names: UnitNames,
    columns: Vec<TextColumn>,
    rows: usize,
}

#[derive(Clone, Debug)]
struct TextColumn {
    header: String,
    title: String,
    cells: Vec<String>,
}

impl Table {
    /// The rows of a table; the first has the headers.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if there is no row, or one with
    /// another number of cells than there are headers.  Rows are counted from
    /// 1, the first below the headers.
    pub fn from_rows<R>(rows: impl IntoIterator<Item = R>) -> Result<Self, SymplexError>
    where
        R: IntoIterator<Item: Into<String>>,
    {
        let wrong = |why: String| SymplexError::invalid_argument("Table::from_rows", why);
        let mut rows = rows.into_iter();
        let headers = rows
            .next()
            .ok_or_else(|| wrong("a table has at least the row of its headers".into()))?;
        let mut columns: Vec<TextColumn> = headers
            .into_iter()
            .map(|header| {
                // Excel begins a "CSV UTF-8" file with a byte order mark.
                let header = header.into();
                let header = header.trim_start_matches('\u{feff}').trim().to_owned();
                TextColumn {
                    title: Header::read(&header).title,
                    header,
                    cells: Vec::new(),
                }
            })
            .collect();
        let mut count = 0;
        for row in rows {
            count += 1;
            let cells: Vec<String> = row.into_iter().map(Into::into).collect();
            if cells.len() != columns.len() {
                return Err(wrong(format!(
                    "row {count} has {} cells, and there are {} headers",
                    cells.len(),
                    columns.len()
                )));
            }
            for (column, cell) in columns.iter_mut().zip(cells) {
                column.cells.push(cell);
            }
        }
        Ok(Table {
            names: UnitNames::standard(),
            columns,
            rows: count,
        })
    }

    /// The same table, with the units in its headers read by `names`: units
    /// of one's own, and what a doubtful name means in this file.
    pub fn with_names(self, names: UnitNames) -> Self {
        Table { names, ..self }
    }

    /// The headers, as they were read.
    pub fn headers(&self) -> impl Iterator<Item = &str> {
        self.columns.iter().map(|c| c.header.as_str())
    }

    /// The number of rows below the headers.
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Has it no rows below the headers?
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// The column with this title, or with this whole header.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if there is none or several, and as
    /// [`Column::parse`].
    pub fn column<K: QuantityKind>(&self, title: &str) -> Result<Column<K>, SymplexError> {
        const OP: &str = "Table::column";
        let column = self.find(OP, title)?;
        Column::read(OP, &column.header, &column.cells, &self.names)
    }

    /// The quantities of a column whose kind only its header tells.  Under a
    /// header without a unit they are pure numbers.
    ///
    /// ```
    /// use symplex::quantities::Table;
    ///
    /// let table = Table::from_rows([["probe", "load [kN]"], ["a", "1.5"], ["b", "2"]])?;
    /// let loads = table.quantities("load")?;
    /// assert_eq!(loads[0].kind_name(), Some("Force"));
    /// assert_eq!(loads[0].in_unit("N")?, 1500.0);
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`column`](Self::column), but for the kind.
    pub fn quantities(&self, title: &str) -> Result<Vec<AnyQuantity>, SymplexError> {
        const OP: &str = "Table::quantities";
        let column = self.find(OP, title)?;
        let any = |unit: &AnyUnit| Ok(unit.clone());
        let (_, unit) = read_header(OP, &column.header, &self.names, "m", any)?;
        let values = read_cells(OP, &column.header, &column.cells)?;
        Ok(values
            .into_iter()
            .map(|x| AnyQuantity::new(x, &unit))
            .collect())
    }

    /// The text of the column with this title, or with this whole header:
    /// names, dates.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if there is none or several.
    pub fn cells(&self, title: &str) -> Result<&[String], SymplexError> {
        self.find("Table::cells", title)
            .map(|column| column.cells.as_slice())
    }

    fn find(&self, operation: &'static str, title: &str) -> Result<&TextColumn, SymplexError> {
        let title = title.trim();
        let whole = self.columns.iter().filter(|c| c.header == title);
        let by_title = self.columns.iter().filter(|c| c.title == title);
        let wrong = |why: String| Err(SymplexError::invalid_argument(operation, why));
        for found in [whole.collect::<Vec<_>>(), by_title.collect()] {
            match found.as_slice() {
                [] => {}
                [column] => return Ok(column),
                _ => return wrong(format!("several columns are called `{title}`")),
            }
        }
        let headers: Vec<String> = self.headers().map(|h| format!("`{h}`")).collect();
        wrong(format!(
            "there is no column `{title}`, but {}",
            headers.join(", ")
        ))
    }
}
