//! Generated Rust and C with the units of the arguments and the result.
//!
//! The kinds say what crosses the border of a generated function; inside it
//! are plain numbers in coherent SI units.  How a kind is written there, as a
//! comment, as a type of this crate or as one of `uom`, is decided here; the
//! bodies are written by [`crate::output::codegen`].

use std::fmt::{self, Write as _};

use super::any::{AnyUnit, Class, Label};
use super::kinds::{MeasuredIn, QuantityKind};
use super::quantity::Quantity;
use super::storage::Arithmetic as _;
use super::tables::{KINDS, kind};
use super::text::Style;
use super::tuple::{Quantities, formulas, in_one_context, names, units};
use super::units::Unit;
use crate::api::expr::Ex;
use crate::base::assumptions::{Assumptions, Props};
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;
use crate::base::node::ExprId;
use crate::output::codegen::units::{Borders, FLOAT, Sides, unit_comment};
use crate::output::codegen::{self, CodegenOptions, UnitLabel};

// ── What stands at the border ──────────────────────────────────────────────

impl UnitLabel {
    /// The coherent SI unit of a kind.
    pub(super) fn of<K: QuantityKind>() -> Self {
        let label = Label::of::<K>();
        let unit = label.unit_text(K::DIM, Style::Ascii);
        UnitLabel {
            what: label.describe(K::DIM),
            symplex: symplex_type(&label, K::DIM, &unit),
            uom: uom_type(&label, K::DIM, &unit),
            unit,
        }
    }
}

impl From<&AnyUnit> for UnitLabel {
    fn from(any: &AnyUnit) -> Self {
        let unit = format!("{any:#}");
        let coherent = !any.unit.has_zero() && any.factor_f64().to_bits() == 1f64.to_bits();
        let refused = || {
            format!(
                "the number is counted in `{unit}`, and a type with a unit holds SI units; leave \
                 the unit to the caller, or take `UnitAnnotation::Comments`"
            )
        };
        let (symplex, uom) = if coherent {
            (
                symplex_type(&any.label, any.dim, &unit),
                uom_type(&any.label, any.dim, &unit),
            )
        } else {
            (Err(refused()), Err(refused()))
        };
        UnitLabel {
            what: any.label.describe(any.dim),
            symplex,
            uom,
            unit,
        }
    }
}

impl From<AnyUnit> for UnitLabel {
    fn from(unit: AnyUnit) -> Self {
        UnitLabel::from(&unit)
    }
}

impl<K: QuantityKind> From<Unit<K>> for UnitLabel {
    fn from(unit: Unit<K>) -> Self {
        UnitLabel::from(&AnyUnit::from(unit))
    }
}

/// The row of a kind of the library; `None` for a product without a name and
/// a plain kind of the user's own, which go by their dimension.
fn row(label: &Label) -> Result<Option<(&'static str, InUom)>, String> {
    let row = library_kind(label);
    let by_word = label.is_class(Class::Twin) || label.is_class(Class::Absolute);
    if row.is_none() && by_word {
        return Err(
            "a kind of your own that is chosen by a word, or has a zero of its own, cannot be \
             named in generated code; `unnamed()` or `absolute()` gives one that can"
                .into(),
        );
    }
    Ok(row)
}

/// `::symplex::quantities::Mass<f64>`, or why there is none.
fn symplex_type(label: &Label, dim: DimValue, unit: &str) -> Result<String, String> {
    Ok(match row(label)? {
        Some((name, _)) => format!("::symplex::quantities::{name}<f64>"),
        None => format!(
            "::symplex::quantities::Quantity<::symplex::quantities::Dim<{}>, f64> {}",
            exponents(dim, "::symplex::quantities::exponent::"),
            unit_comment(unit)
        ),
    })
}

/// `::uom::si::{float}::Mass`, or why there is none.
fn uom_type(label: &Label, dim: DimValue, unit: &str) -> Result<String, String> {
    let named = row(label)?;
    match named {
        Some((_, InUom::Type(name))) => return Ok(format!("::uom::si::{FLOAT}::{name}")),
        Some((_, InUom::Refused(why))) => return Err(why.into()),
        Some((_, InUom::Dimension)) | None => {}
    }
    if dim.0.iter().any(|halves| halves % 2 != 0) {
        return Err(
            "uom has whole powers only; take `UnitAnnotation::Comments` or `Symplex`".into(),
        );
    }
    if named.is_none()
        && let Some(choice) = choice(dim)
    {
        return Err(format!("say which is meant, {choice}"));
    }
    Ok(format!(
        "::uom::si::Quantity<::uom::si::ISQ<{}>, ::uom::si::SI<{FLOAT}>, {FLOAT}> {}",
        exponents(dim, "::uom::typenum::"),
        unit_comment(unit)
    ))
}

/// `P1, Z0, N1_2, …`, each behind `path`.
fn exponents(dim: DimValue, path: &str) -> String {
    let name = |halves: i8| {
        let (sign, size) = match halves {
            0 => return format!("{path}Z0"),
            1.. => ('P', halves.unsigned_abs()),
            _ => ('N', halves.unsigned_abs()),
        };
        if size.is_multiple_of(2) {
            format!("{path}{sign}{}", size / 2)
        } else {
            format!("{path}{sign}{size}_2")
        }
    };
    dim.0.map(name).join(", ")
}

/// The kinds of a dimension that all have to be chosen by a word: "an
/// AngularVelocity (rad/s), …".
fn choice(dim: DimValue) -> Option<String> {
    let mut all = KINDS.iter().filter(|k| k.dim == dim).peekable();
    all.peek()?;
    let mut text = String::new();
    for k in all {
        if !k.is_choice {
            return None;
        }
        let before = if text.is_empty() { "" } else { " or " };
        let unit = super::text::write(Style::Unicode, k.unit.iter().copied());
        // Writing to a `String` does not fail.
        let _ = write!(text, "{before}`{}` ({unit})", k.name);
    }
    Some(text)
}

/// What uom 0.36 has for a kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InUom {
    /// A type of its name, `uom::si::f64::Force`.
    Type(&'static str),
    /// No name.  The type of the dimension takes nothing for it that is
    /// counted in another unit.
    Dimension,
    /// Its type would take another unit for this one.
    Refused(&'static str),
}

macro_rules! in_uom {
    ($($Kind:ident => $uom:expr;)*) => {
        /// The row of a kind of the library; `None` for one of the user's
        /// own, and for what has no name.
        fn library_kind(label: &Label) -> Option<(&'static str, InUom)> {
            use InUom::*;
            $(
                if label.is::<kind::$Kind>() {
                    return Some((stringify!($Kind), $uom));
                }
            )*
            None
        }

        /// Every kind, for the tests.
        #[cfg(test)]
        fn rows() -> Vec<(&'static str, DimValue, Option<(&'static str, InUom)>)> {
            vec![$((
                stringify!($Kind),
                <kind::$Kind as QuantityKind>::DIM,
                library_kind(&Label::of::<kind::$Kind>()),
            )),*]
        }
    };
}

// uom gives an angle, a torque, a temperature on the scale and a
// concentration a marker beside the dimension: only the name leads to their
// types.  For the others the name and the dimension are one type, and the
// name is there to be read: where it would mislead (a kinematic viscosity as
// `DiffusionCoefficient`) the dimension stands instead.
in_uom! {
    Ratio => Type("Ratio");
    Angle => Type("Angle");
    SolidAngle => Type("SolidAngle");
    Length => Type("Length");
    Mass => Type("Mass");
    Time => Type("Time");
    Current => Type("ElectricCurrent");
    TemperatureDifference => Type("TemperatureInterval");
    Temperature => Type("ThermodynamicTemperature");
    ThermodynamicTemperature => Type("ThermodynamicTemperature");
    Amount => Type("AmountOfSubstance");
    LuminousIntensity => Type("LuminousIntensity");
    LuminousFlux => Refused("uom would take candela for lumen; `unnamed()` says that this is meant");
    Area => Type("Area");
    Volume => Type("Volume");
    Wavenumber => Type("ReciprocalLength");
    Velocity => Type("Velocity");
    Acceleration => Type("Acceleration");
    Jerk => Type("Jerk");
    AngularVelocity => Type("AngularVelocity");
    Frequency => Type("Frequency");
    Activity => Type("Radioactivity");
    AngularAcceleration => Type("AngularAcceleration");
    Force => Type("Force");
    Energy => Type("Energy");
    Torque => Type("Torque");
    Power => Type("Power");
    Pressure => Type("Pressure");
    AbsolutePressure => Refused("uom has one `Pressure` for absolute and gauge pressure; make it a `Pressure`");
    EnergyDensity => Dimension;
    Stiffness => Dimension;
    SurfaceTension => Dimension;
    Damping => Dimension;
    MassFlow => Type("MassRate");
    VolumeFlow => Type("VolumeRate");
    Momentum => Type("Momentum");
    AngularMomentum => Dimension;
    Action => Type("Action");
    MomentOfInertia => Type("MomentOfInertia");
    Density => Type("MassDensity");
    SpecificVolume => Type("SpecificVolume");
    DynamicViscosity => Type("DynamicViscosity");
    KinematicViscosity => Dimension;
    Diffusivity => Type("DiffusionCoefficient");
    Charge => Type("ElectricCharge");
    Voltage => Type("ElectricPotential");
    Resistance => Type("ElectricalResistance");
    Conductance => Type("ElectricalConductance");
    Capacitance => Type("Capacitance");
    Inductance => Type("Inductance");
    MagneticFlux => Type("MagneticFlux");
    MagneticFluxDensity => Type("MagneticFluxDensity");
    ElectricField => Type("ElectricField");
    Resistivity => Type("ElectricalResistivity");
    Permittivity => Type("ElectricPermittivity");
    Permeability => Type("MagneticPermeability");
    HeatCapacity => Type("HeatCapacity");
    Entropy => Dimension;
    SpecificHeatCapacity => Type("SpecificHeatCapacity");
    ThermalConductivity => Type("ThermalConductivity");
    HeatTransferCoefficient => Type("HeatTransfer");
    HeatFlux => Type("HeatFluxDensity");
    MolarMass => Type("MolarMass");
    Concentration => Type("MolarConcentration");
    CatalyticActivity => Type("CatalyticActivity");
    MolarFlow => Dimension;
    Illuminance => Refused("uom would take cd/m² for lux; `unnamed()` says that this is meant");
    Luminance => Type("Luminance");
    SpecificEnergy => Type("AvailableEnergy");
    AbsorbedDose => Refused("uom has one type for gray, sievert and J/kg; `unnamed()` says that this is meant");
    DoseEquivalent => Refused("uom has one type for gray, sievert and J/kg; `unnamed()` says that this is meant");
    FractureToughness => Dimension;
    VoltageNoise => Dimension;
}

// ── Functions ──────────────────────────────────────────────────────────────

/// A function to be written in Rust or C: its name, its formulas and its
/// arguments, with their units.
///
/// ```
/// use symplex::codegen::{CodegenOptions, UnitAnnotation};
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// let ctx = Context::new();
/// quantities!(ctx; x: Length, k: Stiffness);
/// let (force, energy) = (Force::of(&k * &x), Energy::of(&k * &x.pow::<2>() / 2));
///
/// let spring = QuantityFn::new("spring", (&force, &energy), (&x, &k))?;
/// let rust = spring.to_rust(&CodegenOptions::default())?;
/// assert!(rust.contains(
///     "pub fn spring(x: f64 /* m */, k: f64 /* N/m */) -> (f64 /* N */, f64 /* J */) {"
/// ));
/// let c = spring.to_c(&CodegenOptions::default())?;
/// assert!(c.contains(
///     "void spring(double x /* m */, double k /* N/m */, double out[2] /* N, J */) {"
/// ));
/// # Ok::<(), SymplexError>(())
/// ```
///
/// For one formula [`Quantity::to_rust_fn`] and [`Quantity::to_c_fn`] are
/// shorter.  How the units are written is chosen by
/// [`CodegenOptions::unit_annotation`]:
///
/// | | an argument | for |
/// |---|---|---|
/// | [`Comments`](codegen::UnitAnnotation::Comments), the default | `m: f64 /* kg */`, `double m /* kg */` | C, and Rust without a dependency |
/// | [`Symplex`](codegen::UnitAnnotation::Symplex) | `m: ::symplex::quantities::Mass<f64>` | programs that have symplex when they run |
/// | [`Uom`](codegen::UnitAnnotation::Uom) | `m: ::uom::si::f32::Mass` | firmware: `no_std`, `f32` or `f64`, with the crates `uom` and `libm` |
///
/// The numbers are in coherent SI units in all of them;
/// [`with_unit`](Self::with_unit) takes km/h and gives kW, in comments.  A
/// product without a name, and a kind of your own, is written by its dimension.
///
/// With [`Precision::F32`](codegen::Precision::F32) the constants of the
/// formula are multiplied beforehand, in `f64`, and one that an `f32` cannot
/// hold is an error that names it.  Intermediate results that depend on the
/// arguments are not checked: one above 3.4e38 is ∞ when the program runs, one
/// below 1.2e-38 loses digits or is 0.
///
/// ```
/// use symplex::codegen::{CodegenOptions, Precision};
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// let ctx = Context::new();
/// quantities!(ctx; u: Voltage, m: Mass, x: Length);
/// let h = PLANCK.constant(&ctx);
/// let (m_e, e) = (ELECTRON_MASS.constant(&ctx), ELEMENTARY_CHARGE.constant(&ctx));
/// let single = CodegenOptions { precision: Precision::F32, ..Default::default() };
///
/// // `e * m_e` is 1.5e-49, which is 0 in an `f32`: it is not left to the program.
/// let wavelength = Length::of(&h / (2 * &m_e * &e * &u).sqrt());
/// let c = wavelength.to_c_fn_with_options("wavelength", &u, &single)?;
/// assert!(c.contains("return 1.2264259653234233e-9f * powf(u, (-0.5f));"));
///
/// let level = Energy::of(&h * &h / (8 * &m * &x * &x));
/// let refused = level.to_c_fn_with_options("level", (&m, &x), &single).unwrap_err();
/// assert!(refused.to_string().contains("does not fit into an `f32`"));
/// # Ok::<(), SymplexError>(())
/// ```
#[derive(Clone)]
pub struct QuantityFn {
    name: String,
    results: Vec<Ex>,
    args: Vec<String>,
    borders: Borders,
    /// The arguments and results that are counted in a unit of choice, each
    /// with its place.
    counted: Vec<(Place, Ex, Unit<()>)>,
}

/// An argument or a result of a function, by its number.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Argument(usize),
    Result(usize),
}

impl QuantityFn {
    /// The function `name` of the symbols `args` with the values `results`:
    /// each one reference, or a tuple of one to eight, as in
    /// [`compile`](super::compile).
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if an argument is no symbol or is
    /// given twice, if the quantities belong to different contexts, or if the
    /// function or an argument has a name that is none in a program (`x'`).
    pub fn new(
        name: &str,
        results: impl Quantities,
        args: impl Quantities,
    ) -> Result<Self, SymplexError> {
        const OPERATION: &str = "QuantityFn::new";
        let formulas_in = formulas(&results);
        in_one_context(
            formulas_in.iter().copied().chain(formulas(&args)),
            OPERATION,
        )?;
        let names = names(&args, OPERATION)?;
        for word in names.iter().map(String::as_str).chain([name]) {
            if !is_word(word) {
                return Err(SymplexError::invalid_argument(
                    OPERATION,
                    format!("`{word}` is no name in a program: use letters, digits and `_`"),
                ));
            }
        }
        let borders = Sides {
            params: units(&args).into_iter().map(Some).collect(),
            results: units(&results).into_iter().map(Some).collect(),
        };
        Ok(QuantityFn {
            name: name.into(),
            results: formulas_in.into_iter().cloned().collect(),
            args: names,
            borders,
            counted: Vec::new(),
        })
    }

    /// Counts an argument or a result in a unit of your choice instead of the
    /// SI unit: `quantity` is one of those that [`new`](Self::new) was given.
    ///
    /// ```
    /// use symplex::codegen::CodegenOptions;
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
    /// let ctx = Context::new();
    /// quantities!(ctx; v: Velocity, f: Force);
    /// let power = Power::of(&f * &v);
    ///
    /// let drive = QuantityFn::new("drive", &power, (&f, &v))?
    ///     .with_unit(&v, KMH)?
    ///     .with_unit(&power, KILOWATT)?;
    /// let c = drive.to_c(&CodegenOptions::default())?;
    /// assert!(c.contains("double drive(double f /* N */, double v /* km/h */) /* kW */ {"));
    /// // 3600 N at 1 km/h are 1 kW.
    /// assert!(c.contains("return 0.0002777777777777778 * f * v;"));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// The conversion is a part of the formula, exact before it is written,
    /// with the zero of °C.  Types hold SI units: with
    /// [`UnitAnnotation::Symplex`](codegen::UnitAnnotation::Symplex) and
    /// [`Uom`](codegen::UnitAnnotation::Uom) the caller converts, and such a
    /// unit is an error.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `quantity` is neither an argument
    /// nor a result of the function, or a symbol with an assumption that its
    /// number in `unit` need not fulfil: a temperature above zero in °C, a
    /// whole number of metres in feet.
    pub fn with_unit<K, U>(
        mut self,
        quantity: &Quantity<K>,
        unit: Unit<U>,
    ) -> Result<Self, SymplexError>
    where
        K: QuantityKind + MeasuredIn<U>,
        U: QuantityKind,
    {
        let ruler: Unit<()> = unit.retyped();
        let formula = quantity.si();
        let symbol = formula.as_symbol().map(|symbol| symbol.name());
        let argument = symbol.and_then(|name| self.args.iter().position(|arg| *arg == name));
        let results = self.results.iter().enumerate();
        let results = results.filter(|(_, result)| *result == formula);
        let places: Vec<Place> = argument
            .map(Place::Argument)
            .into_iter()
            .chain(results.map(|(i, _)| Place::Result(i)))
            .collect();
        if places.is_empty() || !self.results.iter().all(|result| result.goes_with(formula)) {
            return Err(SymplexError::invalid_argument(
                "QuantityFn::with_unit",
                format!(
                    "`{formula}` is neither an argument nor a result of `{}`",
                    self.name
                ),
            ));
        }
        if argument.is_some()
            && let Some(symbol) = formula.as_symbol()
            && !holds_in_any_unit(symbol.assumptions(), ruler.has_zero())
        {
            return Err(SymplexError::invalid_argument(
                "QuantityFn::with_unit",
                format!(
                    "what is assumed of `{formula}` in SI units need not hold for its number in \
                     `{unit}`: declare it without assumptions"
                ),
            ));
        }
        for place in places {
            let border = match place {
                Place::Argument(i) => self.borders.params.get_mut(i),
                Place::Result(i) => self.borders.results.get_mut(i),
            };
            if let Some(border) = border {
                *border = Some(UnitLabel::from(unit));
            }
            self.counted.retain(|(known, ..)| *known != place);
            self.counted.push((place, formula.clone(), ruler));
        }
        Ok(self)
    }

    /// The formulas between the numbers that go in and those that come out.
    fn counted_results(&self) -> Vec<Ex> {
        // The number of an argument has the name of the argument.
        let arguments = self.counted.iter();
        let arguments = arguments.filter(|(place, ..)| matches!(place, Place::Argument(_)));
        let taken: Vec<(&Ex, Ex)> = arguments
            .map(|(_, number, unit)| (number, number.to_si(unit)))
            .collect();
        let taken: Vec<(&Ex, &Ex)> = taken.iter().map(|(a, b)| (*a, b)).collect();
        let results = self.results.iter().enumerate().map(|(i, result)| {
            let value = if taken.is_empty() {
                result.clone()
            } else {
                result.subs_map(&taken)
            };
            let mut units = self.counted.iter();
            match units.find(|(place, ..)| *place == Place::Result(i)) {
                Some((_, _, unit)) => value.count_in(unit),
                None => value,
            }
        });
        results.collect()
    }

    /// The function in Rust; several formulas give a tuple.
    ///
    /// # Errors
    ///
    /// Those of [`Ex::to_rust_fn`]; [`SymplexError::InvalidArgument`] with the
    /// name of the argument if its unit cannot be written: with
    /// [`UnitAnnotation::Symplex`](codegen::UnitAnnotation::Symplex) any at
    /// [`Precision::F32`](codegen::Precision::F32), with
    /// [`UnitAnnotation::Uom`](codegen::UnitAnnotation::Uom) a half power (`√m`) and a kind that uom would
    /// take for another (lumen and candela, gray and sievert, an unnamed 1/s);
    /// if a name is a keyword of Rust; and at `F32` for a constant that no
    /// `f32` holds (`h²/8` = 5.5e-68).
    pub fn to_rust(&self, options: &CodegenOptions) -> Result<String, SymplexError> {
        self.refuse_words("to_rust_fn", "Rust", RUST_WORDS)?;
        // `fn f(None: f64)` is a pattern, no name.
        let of_prelude = |arg: &&String| ["Some", "None", "Ok", "Err"].contains(&arg.as_str());
        if let Some(arg) = self.args.iter().find(of_prelude) {
            return Err(SymplexError::invalid_argument(
                "to_rust_fn",
                format!("an argument cannot be called `{arg}` in Rust: use another name"),
            ));
        }
        self.write(|arena, ids, args| match ids {
            [one] => {
                codegen::scalar_to_rust_fn(arena, *one, &self.name, args, options, &self.borders)
            }
            all => codegen::several_to_rust_fn(
                arena,
                all,
                &self.name,
                args,
                options,
                &self.borders,
                codegen::Shape::Tuple,
            ),
        })
    }

    /// The function in C99; several formulas are stored in `double out[n]`,
    /// the last argument.
    ///
    /// # Errors
    ///
    /// Those of [`Ex::to_c_fn`]; [`SymplexError::InvalidArgument`] for a
    /// [`unit_annotation`](CodegenOptions::unit_annotation) that needs types,
    /// and if a name is a keyword of C or that of a function of `<math.h>`
    /// (`exp`, `round`, `log`).
    pub fn to_c(&self, options: &CodegenOptions) -> Result<String, SymplexError> {
        self.refuse_words("to_c_fn", "C", C_WORDS)?;
        if is_c_function(&self.name) {
            return Err(SymplexError::invalid_argument(
                "to_c_fn",
                format!("C has a function `{}` already: use another name", self.name),
            ));
        }
        let code = self.write(|arena, ids, args| match ids {
            [one] => codegen::codegen_c::scalar_to_c_fn(
                arena,
                *one,
                &self.name,
                args,
                options,
                &self.borders,
            ),
            all => codegen::codegen_c::several_to_c_fn(
                arena,
                all,
                &self.name,
                args,
                options,
                &self.borders,
            ),
        })?;
        // `double f(double sin) { return sin(sin); }`
        let is_called = |arg: &&String| is_c_function(arg) && calls(&code, arg);
        match self.args.iter().find(is_called) {
            None => Ok(code),
            Some(arg) => Err(SymplexError::invalid_argument(
                "to_c_fn",
                format!(
                    "the formula calls the C function `{arg}`, and an argument has its name: use \
                     another"
                ),
            )),
        }
    }

    /// The generated Rust function called with these numbers, each in its
    /// unit; for the tests that `symplex-build` writes.
    #[doc(hidden)]
    pub fn rust_call(
        &self,
        point: &[f64],
        options: &CodegenOptions,
    ) -> Result<String, SymplexError> {
        if point.len() != self.args.len() {
            return Err(SymplexError::invalid_argument(
                "rust_call",
                format!("{} arguments, {} numbers", self.args.len(), point.len()),
            ));
        }
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let float = options.precision.type_name();
        let params = self.borders.in_rust(&args, options)?.params;
        let given: Vec<String> = params
            .iter()
            .zip(point)
            .map(|(crossing, number)| crossing.given(&format!("{number:?}_{float}")))
            .collect();
        Ok(format!("{}({})", self.name, given.join(", ")))
    }

    /// The numbers in `value`, the name of a variable with what
    /// [`rust_call`](Self::rust_call) gave.
    #[doc(hidden)]
    pub fn rust_numbers(
        &self,
        value: &str,
        options: &CodegenOptions,
    ) -> Result<Vec<String>, SymplexError> {
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let results = self.borders.in_rust(&args, options)?.results;
        Ok(match &results[..] {
            [one] => vec![one.number_in(value)],
            all => {
                let all = all.iter().enumerate();
                all.map(|(i, crossing)| crossing.number_in(&format!("{value}.{i}")))
                    .collect()
            }
        })
    }

    /// The name of the function.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The number of arguments.
    #[doc(hidden)]
    pub fn arity(&self) -> usize {
        self.args.len()
    }

    fn write(
        &self,
        text: impl FnOnce(
            &mut crate::base::arena::Arena,
            &[ExprId],
            &[&str],
        ) -> Result<String, SymplexError>,
    ) -> Result<String, SymplexError> {
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let results = if self.counted.is_empty() {
            self.results.clone()
        } else {
            self.counted_results()
        };
        let ids: Vec<ExprId> = results.iter().map(Ex::raw_id).collect();
        // A tuple of `Quantities` has at least one entry.
        let Some(first) = results.first() else {
            return Ok(String::new());
        };
        text(&mut first.inner.write().arena, &ids, &args)
    }

    fn refuse_words(
        &self,
        operation: &'static str,
        language: &str,
        words: &str,
    ) -> Result<(), SymplexError> {
        let mut all = self.args.iter().chain([&self.name]);
        match all.find(|name| words.split_whitespace().any(|word| word == *name)) {
            None => Ok(()),
            Some(word) => Err(SymplexError::invalid_argument(
                operation,
                format!("`{word}` is a keyword of {language}: use another name"),
            )),
        }
    }
}

impl fmt::Debug for QuantityFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "QuantityFn({}({}))", self.name, self.args.join(", "))
    }
}

/// Does what is assumed of a quantity hold for its number in another unit as
/// well?  A sign does, unless the unit has a zero of its own; that the number
/// is whole or a fraction does not.
fn holds_in_any_unit(assumed: Assumptions, has_zero: bool) -> bool {
    let mut real = Assumptions::default();
    real.assert_true(Props::REAL);
    if has_zero {
        assumed == Assumptions::default() || assumed == real
    } else {
        assumed.query(Props::RATIONAL).is_none()
    }
}

/// A letter or `_`, then letters, digits and `_`: a name in Rust and in C.
fn is_word(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
        && name != "_"
}

/// The keywords of Rust 2024, and those kept for later.
const RUST_WORDS: &str = "abstract as async await become box break const continue crate do dyn else \
    enum extern false final fn for gen if impl in let loop macro match mod move mut override priv \
    pub ref return self Self static struct super trait true try type typeof unsafe unsized use \
    virtual where while yield";

/// The keywords of C99 and C11 that are words, those that C23 adds, and the
/// macros of `<math.h>` that would replace the name.
const C_WORDS: &str = "alignas alignof auto bool break case char const constexpr continue default do \
    double else enum extern false float for goto if inline int long nullptr register restrict \
    return short signed sizeof static static_assert struct switch thread_local true typedef typeof \
    typeof_unqual union unsigned void volatile while NAN INFINITY HUGE_VAL HUGE_VALF HUGE_VALL";

/// The functions of `<math.h>` in C99, each also with `f` and `l` at its end.
const C_MATH: &str = "acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc \
    exp exp2 expm1 fabs fdim floor fma fmax fmin fmod frexp hypot ilogb ldexp lgamma llrint \
    llround log log10 log1p log2 logb lrint lround modf nan nearbyint nextafter nexttoward pow \
    remainder remquo rint round scalbln scalbn sin sinh sqrt tan tanh tgamma trunc";

/// Its macros that look like functions, and the functions that a compiler
/// knows without a header.
const C_OTHER: &str = "abs fpclassify isfinite isgreater isgreaterequal isinf isless islessequal \
    islessgreater isnan isnormal isunordered labs llabs main signbit";

/// Is `name` a function that a C program has with `<math.h>`?  Its own
/// `double exp(double x)` would call itself.
fn is_c_function(name: &str) -> bool {
    let is_in = |all: &str, name: &str| all.split_whitespace().any(|word| word == name);
    let stem = name.strip_suffix(['f', 'l']).unwrap_or(name);
    is_in(C_MATH, name) || is_in(C_MATH, stem) || is_in(C_OTHER, name)
}

/// Is `name(` in the code, as a word?
fn calls(code: &str, name: &str) -> bool {
    code.match_indices(name).any(|(at, _)| {
        let before = code[..at].chars().next_back();
        code[at + name.len()..].starts_with('(')
            && !before.is_some_and(|c| c.is_alphanumeric() || c == '_')
    })
}

impl<K: QuantityKind> Quantity<K> {
    /// The formula as a function in Rust, with the units of its arguments and
    /// of its value in comments.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, a: Acceleration);
    /// let code = Force::of(&m * &a).to_rust_fn("force", (&m, &a))?;
    /// assert_eq!(
    ///     code,
    ///     "#[must_use]\n\
    ///      pub fn force(m: f64 /* kg */, a: f64 /* m/s^2 */) -> f64 /* N */ {\n    a * m\n}"
    /// );
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// Types instead of comments:
    /// [`to_rust_fn_with_options`](Self::to_rust_fn_with_options).  Several
    /// formulas at once: [`QuantityFn`].
    ///
    /// # Errors
    ///
    /// Those of [`QuantityFn::new`] and [`QuantityFn::to_rust`].
    pub fn to_rust_fn(&self, name: &str, args: impl Quantities) -> Result<String, SymplexError> {
        self.to_rust_fn_with_options(name, args, &CodegenOptions::default())
    }

    /// The formula as a function in Rust.
    ///
    /// ```
    /// use symplex::codegen::{CodegenOptions, UnitAnnotation};
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, a: Acceleration);
    /// let force = Force::of(&m * &a);
    ///
    /// // For a program that has symplex when it runs.
    /// let typed = CodegenOptions::default().with_units(UnitAnnotation::Symplex);
    /// let code = force.to_rust_fn_with_options("force", (&m, &a), &typed)?;
    /// assert!(code.contains("m: ::symplex::quantities::Mass<f64>"));
    ///
    /// // For firmware: `f32`, `no_std`, the types of the crate `uom`.
    /// let chip = CodegenOptions::embedded_f32().with_units(UnitAnnotation::Uom);
    /// let code = force.to_rust_fn_with_options("force", (&m, &a), &chip)?;
    /// assert!(code.contains("m: ::uom::si::f32::Mass"));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`QuantityFn::new`] and [`QuantityFn::to_rust`].
    pub fn to_rust_fn_with_options(
        &self,
        name: &str,
        args: impl Quantities,
        options: &CodegenOptions,
    ) -> Result<String, SymplexError> {
        QuantityFn::new(name, self, args)?.to_rust(options)
    }

    /// The formula as a function in C99, with the units of its arguments and
    /// of its value in comments.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, v: Velocity);
    /// let code = Energy::of(&m * &v.pow::<2>() / 2).to_c_fn("kinetic", (&m, &v))?;
    /// assert!(code.contains("double kinetic(double m /* kg */, double v /* m/s */) /* J */ {"));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`QuantityFn::new`] and [`QuantityFn::to_c`].
    pub fn to_c_fn(&self, name: &str, args: impl Quantities) -> Result<String, SymplexError> {
        self.to_c_fn_with_options(name, args, &CodegenOptions::default())
    }

    /// The formula as a function in C99, with options: `float`
    /// ([`Precision::F32`](codegen::Precision::F32)), `static inline`, no fused multiply-add.
    ///
    /// ```
    /// use symplex::codegen::{CodegenOptions, Precision};
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; u: Voltage, r: Resistance);
    /// let single = CodegenOptions { precision: Precision::F32, ..Default::default() };
    /// let code = Current::of(&u / &r).to_c_fn_with_options("current", (&u, &r), &single)?;
    /// assert!(code.contains("float current(float u /* V */, float r /* ohm */) /* A */ {"));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`QuantityFn::new`] and [`QuantityFn::to_c`].
    pub fn to_c_fn_with_options(
        &self,
        name: &str,
        args: impl Quantities,
        options: &CodegenOptions,
    ) -> Result<String, SymplexError> {
        QuantityFn::new(name, self, args)?.to_c(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table has a row for each kind of the library, in its order: a new
    /// kind without one would be written by its dimension without a word.
    #[test]
    fn every_kind_has_a_row() {
        let rows: Vec<&str> = rows().iter().map(|(name, ..)| *name).collect();
        let kinds: Vec<&str> = KINDS.iter().map(|k| k.name).collect();
        assert_eq!(rows, kinds);
    }

    /// Every type name of the table against uom 0.36 itself
    /// (`tests/quantities/uom_0_36.tsv`, read out of its source): it exists
    /// and has the dimension of the kind.  A kind that goes by its dimension
    /// is not confused with a type that uom marks.
    #[test]
    fn every_name_is_one_of_uom() {
        let table = include_str!("../../tests/quantities/uom_0_36.tsv");
        let uom: Vec<Vec<&str>> = table
            .lines()
            .skip(1)
            .map(|line| line.split('\t').collect())
            .collect();
        for (name, dim, row) in rows() {
            let Some((_, InUom::Type(ty))) = row else {
                continue;
            };
            let row = uom.iter().find(|row| row[1] == ty);
            let row = row.unwrap_or_else(|| panic!("uom has no `{ty}` for {name}"));
            assert_eq!(row[2], exponents(dim, "").replace(',', ""), "{name}");
        }
    }
}
