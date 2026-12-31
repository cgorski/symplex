//! The units at the border of a generated function: comments, or types around
//! the plain numbers.  What a unit is called in each style is decided where
//! the kinds are known (`quantities/code.rs`); here it is text.

use super::{CodegenOptions, Precision, UnitAnnotation};
use crate::base::errors::SymplexError;

/// The unit of an argument or a result of a generated function, as
/// [`CodegenOptions::param_unit`] takes it: made from a unit of
/// `symplex::quantities` by `into()`.
///
/// ```
/// use symplex::codegen::{CodegenOptions, UnitLabel};
/// use symplex::quantities::{unit::*, AnyUnit};
///
/// let speed: AnyUnit = "km/h".parse()?;
/// let label = UnitLabel::from(speed);
/// assert_eq!(label.to_string(), "km/h");
/// let options = CodegenOptions::default().param_unit("v", label).return_unit(METER);
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
#[derive(Debug, Clone)]
pub struct UnitLabel {
    /// `an Illuminance (lx)`, for messages.
    pub(crate) what: String,
    /// The unit in ASCII; empty for a pure number.
    pub(crate) unit: String,
    /// The type of this crate, or why there is none.
    pub(crate) symplex: Result<String, String>,
    /// The type of uom with [`FLOAT`] for `f32` or `f64`, or why there is none.
    pub(crate) uom: Result<String, String>,
}

/// Stands for the float type in [`UnitLabel::uom`].
pub(crate) const FLOAT: &str = "{float}";

impl std::fmt::Display for UnitLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(&self.unit)
    }
}

/// `/* kg*m/s^2 */`; `/* 1 */` for a pure number.
pub(crate) fn unit_comment(unit: &str) -> String {
    // A symbol of the user's own must not end the comment.
    let unit = unit.replace("*/", "* /").replace("/*", "/ *");
    let unit = unit.replace(['\n', '\r'], " ");
    format!("/* {} */", if unit.is_empty() { "1" } else { &unit })
}

/// One thing for each argument of a function and one for each result.
#[derive(Debug, Clone)]
pub(crate) struct Sides<T> {
    pub(crate) params: Vec<T>,
    pub(crate) results: Vec<T>,
}

/// The units of a function: `None` where nothing is known.
pub(crate) type Borders = Sides<Option<UnitLabel>>;

impl Borders {
    /// Those that the options name, for a bare expression: every result has
    /// the same unit.
    pub(crate) fn of_options(args: &[&str], results: usize, options: &CodegenOptions) -> Self {
        let unit_of = |arg: &&str| {
            let mut given = options.param_units.iter().rev();
            given
                .find(|(name, _)| name == arg)
                .map(|(_, unit)| unit.clone())
        };
        Sides {
            params: args.iter().map(unit_of).collect(),
            results: vec![options.return_unit.clone(); results],
        }
    }

    /// Is the unit of any argument or result known?
    pub(crate) fn are_known(&self) -> bool {
        self.params.iter().chain(&self.results).any(Option::is_some)
    }

    /// How the arguments and the results are written in Rust.
    pub(crate) fn in_rust(
        &self,
        args: &[&str],
        options: &CodegenOptions,
    ) -> Result<Sides<Crossing>, SymplexError> {
        let params = args.iter().zip(&self.params);
        let params = params.map(|(arg, label)| {
            Crossing::new(label.as_ref(), options, || format!("the argument `{arg}`"))
        });
        let results = self.results.iter();
        let results =
            results.map(|label| Crossing::new(label.as_ref(), options, || "the result".into()));
        Ok(Sides {
            params: params.collect::<Result<_, _>>()?,
            results: results.collect::<Result<_, _>>()?,
        })
    }

    /// The comments of the arguments and of the results for C, each with a
    /// space before it, or empty.
    pub(crate) fn in_c(&self, options: &CodegenOptions) -> Result<Sides<String>, SymplexError> {
        let style = match options.unit_annotation {
            UnitAnnotation::Uom => "Uom",
            UnitAnnotation::Symplex => "Symplex",
            UnitAnnotation::Comments | UnitAnnotation::None => "",
        };
        if self.are_known() && !style.is_empty() {
            return Err(SymplexError::invalid_argument(
                "to_c_fn",
                format!(
                    "C has no types with units: write `UnitAnnotation::Comments`, not `{style}`"
                ),
            ));
        }
        let comments = |all: &[Option<UnitLabel>]| {
            all.iter()
                .map(|label| comment(label.as_ref(), options))
                .collect()
        };
        Ok(Sides {
            params: comments(&self.params),
            results: comments(&self.results),
        })
    }
}

/// The comment behind a plain number, with a space before it, or nothing.
fn comment(label: Option<&UnitLabel>, options: &CodegenOptions) -> String {
    match label {
        Some(label) if options.unit_annotation == UnitAnnotation::Comments => {
            format!(" {}", unit_comment(&label.unit))
        }
        _ => String::new(),
    }
}

/// How a number becomes a value with a unit, and back.
#[derive(Debug, Clone, Copy)]
enum Wrap {
    Nothing,
    Symplex,
    Uom,
}

/// One argument or result of a generated Rust function.
#[derive(Debug, Clone)]
pub(crate) struct Crossing {
    /// `f64`, `f64 /* kg */`, `::uom::si::f32::Mass`
    pub(crate) ty: String,
    wrap: Wrap,
}

impl Crossing {
    fn new(
        label: Option<&UnitLabel>,
        options: &CodegenOptions,
        place: impl FnOnce() -> String,
    ) -> Result<Self, SymplexError> {
        let float = options.precision.type_name();
        let (label, ty, wrap) = match (label, options.unit_annotation) {
            (Some(label), UnitAnnotation::Symplex) => {
                let ty = match options.precision {
                    Precision::F64 => label.symplex.clone(),
                    Precision::F32 => Err(
                        "a quantity of symplex holds an `f64`; for `f32` take `UnitAnnotation::Uom`"
                            .to_string(),
                    ),
                };
                (label, ty, Wrap::Symplex)
            }
            (Some(label), UnitAnnotation::Uom) => {
                let ty = label.uom.clone().map(|ty| ty.replace(FLOAT, float));
                (label, ty, Wrap::Uom)
            }
            _ => {
                return Ok(Crossing {
                    ty: format!("{float}{}", comment(label, options)),
                    wrap: Wrap::Nothing,
                });
            }
        };
        match ty {
            Ok(ty) => Ok(Crossing { ty, wrap }),
            Err(why) => Err(SymplexError::invalid_argument(
                "to_rust_fn",
                format!("{} is {}: {why}", place(), label.what),
            )),
        }
    }

    /// The statement that takes the number out of the argument `name`.
    pub(crate) fn taken(&self, name: &str) -> Option<String> {
        match self.wrap {
            Wrap::Nothing => None,
            Wrap::Symplex => Some(format!("    let {name} = *{name}.si();")),
            Wrap::Uom => Some(format!("    let {name} = {name}.value;")),
        }
    }

    /// The number `code` as a value of the type.
    pub(crate) fn given(&self, code: &str) -> String {
        match self.wrap {
            Wrap::Nothing => code.into(),
            Wrap::Symplex => format!("::symplex::quantities::Quantity::from_si({code})"),
            Wrap::Uom => format!(
                "::uom::si::Quantity {{ dimension: ::core::marker::PhantomData, \
                 units: ::core::marker::PhantomData, value: {code} }}"
            ),
        }
    }

    /// The number in `code`, a value of the type.
    pub(crate) fn number_in(&self, code: &str) -> String {
        match self.wrap {
            Wrap::Nothing => code.into(),
            Wrap::Symplex => format!("(*{code}.si())"),
            Wrap::Uom => format!("{code}.value"),
        }
    }
}
