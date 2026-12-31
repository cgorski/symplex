//! Error types for symplex.
//!
//! An error has a [kind](ErrorKind) to branch on, data for the kinds that
//! have some ([`SymplexError::limit`], [`degeneracy`](SymplexError::degeneracy),
//! …), and a message for people.  Inside the crate an error is built by a
//! constructor (`SymplexError::invalid_argument(..)`), never by writing a
//! variant: the literals live in this file only.

use std::error::Error as StdError;
use std::fmt;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::str::FromStr;
use std::sync::Arc;

use crate::base::budget::BudgetKind;

/// The most characters of one expression that a message quotes.
const MAX_QUOTED_CHARS: usize = 300;

/// The most characters of a message.
const MAX_MESSAGE_CHARS: usize = 2_000;

/// A message as an error keeps it: each expression quoted between backticks
/// cut after [`MAX_QUOTED_CHARS`] characters, the whole after
/// [`MAX_MESSAGE_CHARS`], with the length of what was cut.  Every
/// constructor of [`SymplexError`] passes its message through here, so a
/// call site quotes an expression as it is.
fn said(message: impl Into<String>) -> String {
    let message = message.into();
    if message.len() <= MAX_QUOTED_CHARS {
        return message;
    }
    let cut = |text: &str, room: usize| match text.char_indices().nth(room) {
        Some((end, _)) => format!(
            "{}… ({} characters)",
            text.get(..end).unwrap_or(text),
            text.chars().count()
        ),
        None => text.to_owned(),
    };
    let mut out = String::with_capacity(message.len().min(4 * MAX_MESSAGE_CHARS));
    for (i, part) in message.split('`').enumerate() {
        if i > 0 {
            out.push('`');
        }
        if i % 2 == 1 {
            out.push_str(&cut(part, MAX_QUOTED_CHARS));
        } else {
            out.push_str(part);
        }
    }
    cut(&out, MAX_MESSAGE_CHARS)
}

/// `std`'s `Result` with symplex's error as the default error type; also
/// `symplex::Result`.  It is not in the prelude, where it would shadow
/// `std`'s under a glob import.
///
/// ```
/// use symplex::prelude::*;
///
/// fn half(ctx: &Context, text: &str) -> symplex::Result<f64> {
///     let e = ctx.parse(text).map_err(|e| {
///         symplex::errors::SymplexError::invalid_argument("half", e.to_string())
///     })?;
///     (e / 2).eval_f64()
/// }
/// assert_eq!(half(&Context::new(), "3").unwrap(), 1.5);
/// ```
pub type Result<T, E = SymplexError> = std::result::Result<T, E>;

/// Errors that can occur during symbolic computation.
///
/// A message quotes at most 300 characters of an expression (the text
/// between two backticks) and has at most 2,000.
///
/// Code that acts on a failure reads its [`kind`](Self::kind) (or matches
/// its variant), never its message:
/// a budget that ran out is [`BudgetExhausted`](Self::BudgetExhausted), a
/// matrix whose entries outgrew the expression budget is
/// [`ExpressionSwell`](Self::ExpressionSwell), a matrix without a basis
/// of eigenvectors is [`NotDiagonalizable`](Self::NotDiagonalizable).
/// Up to 0.48 these were `ComputationFailed` with a reason the callers
/// searched for `"budget"`, `"expression swell"` or `"not
/// diagonalizable"`; the messages are unchanged.
///
/// ```
/// use symplex::errors::{ErrorKind, SymplexError};
/// use symplex::prelude::*;
/// use symplex::matrix::Matrix;
///
/// let ctx = Context::new();
/// let m = Matrix::from_i64(&ctx, &[&[1, 1], &[0, 1]]).unwrap();
/// let err = m.diagonalize().unwrap_err();
/// assert!(matches!(err, SymplexError::NotDiagonalizable { .. }));
/// assert_eq!(err.kind(), ErrorKind::NotDiagonalizable);
/// assert!(err.is_proved());
/// assert!(err.to_string().contains("matrix is not diagonalizable"));
/// let copy = err.clone();
/// assert_eq!(copy.to_string(), err.to_string());
/// ```
#[derive(Clone, Debug, thiserror::Error)]
#[must_use]
#[non_exhaustive]
pub enum SymplexError {
    /// Contradictory assumptions were specified for a symbol.
    #[error("contradictory assumptions for '{symbol}': cannot be both {a} and {b}")]
    ContradictoryAssumptions {
        /// The symbol with conflicting assumptions.
        symbol: String,
        /// The first conflicting property.
        a: String,
        /// The second conflicting property.
        b: String,
    },

    /// Numerical evaluation could not achieve the requested precision.
    #[error("precision exhausted: requested {requested} digits, achieved {achieved}")]
    PrecisionExhausted {
        /// Number of digits requested.
        requested: u32,
        /// Number of digits achieved before giving up.
        achieved: u32,
    },

    /// Numerical evaluation failed because the expression contains a free
    /// (unbound) symbol.
    #[error("expression contains free symbol '{name}'")]
    FreeSymbol {
        /// The name of the unbound symbol.
        name: String,
    },

    /// Numerical evaluation failed because a node type cannot be evaluated
    /// to a finite number.
    #[error("cannot evaluate: {reason}")]
    Unevaluable {
        /// Human-readable description of why evaluation failed.
        reason: String,
    },

    /// Numerical evaluation met a value that is infinite: `∞`, `−∞`,
    /// `zoo`, or a function at a pole or singularity of exact arguments
    /// (`elliptic_pi(π, 1)`, `Ci(0)`, `polylog(1, 1)`), in the expression
    /// or inside it (`1/elliptic_pi(π, 1)`).  Up to 0.57 these were
    /// [`Unevaluable`](Self::Unevaluable) like a value that could not be
    /// computed, and `solve(x − elliptic_pi(π, 1), x)` claimed the root
    /// `elliptic_pi(π, 1) = −∞`; the message is unchanged.  A singular
    /// point met only by an argument that rounded onto it is no such claim.
    ///
    /// ```
    /// use symplex::errors::SymplexError;
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let pole = ctx.parse("elliptic_pi(pi, 1)").unwrap();
    /// assert!(matches!(pole.eval_decimal(15), Err(SymplexError::Infinite { .. })));
    /// let near = ctx.parse("elliptic_k(1 - 10^-60)").unwrap();
    /// assert!(near.eval_decimal(15).is_ok());
    /// ```
    #[error("cannot evaluate: {reason}")]
    Infinite {
        /// Which value is infinite.
        reason: String,
    },

    /// A symbolic computation could not produce a result.
    ///
    /// The `operation` field names the operation that failed (e.g., "limit",
    /// "solve", "series"). The `reason` field provides a human-readable
    /// explanation.
    #[error("{operation} could not be computed: {reason}")]
    ComputationFailed {
        /// The name of the operation that failed.
        operation: &'static str,
        /// Human-readable description of why the computation failed.
        reason: String,
    },

    /// A feature or operation is not yet implemented.
    #[error("not implemented: {0}")]
    NotImplemented(String),

    /// An integral, sum, product, or limit was shown to diverge.
    #[error("{operation} diverges: {reason}")]
    Divergent {
        /// The operation (e.g. "integrate", "summation").
        operation: &'static str,
        /// Why / how it diverges (e.g. "integrand has a non-integrable pole at x = 0").
        reason: String,
    },

    /// An equation or system is inconsistent — it has no solution at all.
    ///
    /// Distinct from `Ok(vec![])`, which some solvers use for "no roots in
    /// the requested domain"; this variant means the problem itself is
    /// contradictory (e.g. `x + y = 1, x + y = 2`).
    #[error("{operation}: no solution ({reason})")]
    NoSolution {
        /// The operation that detected the inconsistency.
        operation: &'static str,
        /// Human-readable explanation.
        reason: String,
    },

    /// An equation or system is satisfied by infinitely many values and
    /// the solver cannot (or was not asked to) return a parametric family.
    ///
    /// For example `solve` on the identity `0 = 0`, or an underdetermined
    /// linear system when a unique solution was requested.
    #[error("{operation}: infinitely many solutions ({reason})")]
    InfiniteSolutions {
        /// The operation.
        operation: &'static str,
        /// Human-readable explanation.
        reason: String,
    },

    /// A caller-supplied argument was invalid (wrong length, not a symbol,
    /// out of the function's domain, ...).
    #[error("{operation}: invalid argument: {reason}")]
    InvalidArgument {
        /// The operation that rejected its input.
        operation: &'static str,
        /// What was wrong with it.
        reason: String,
    },

    /// A deterministic work budget ran out before the computation ended
    /// (see [`BudgetKind`]).  The same input gives the same outcome on any
    /// machine and in any context.
    #[error("{operation} could not be computed: {}", kind.reason())]
    BudgetExhausted {
        /// The operation that stopped.
        operation: &'static str,
        /// Which budget ran out.
        kind: BudgetKind,
    },

    /// Intermediate expressions outgrew the expression budget (`nodes`
    /// tree nodes, [`EXPRESSION_BUDGET`](crate::config::EXPRESSION_BUDGET)
    /// for the matrix operations).
    #[error(
        "{operation} could not be computed: expression swell: intermediate result exceeds the \
         budget of {nodes} expression nodes; simplify the input or substitute numeric values \
         first"
    )]
    ExpressionSwell {
        /// The operation that stopped.
        operation: &'static str,
        /// The budget that was exceeded, in expression-tree nodes.
        nodes: usize,
    },

    /// The matrix has no basis of eigenvectors (a Jordan block of size
    /// greater than one), so it is not diagonalizable.
    #[error("{operation} could not be computed: matrix is not diagonalizable: {reason}")]
    NotDiagonalizable {
        /// The operation that needed a diagonalization.
        operation: &'static str,
        /// How the eigenvectors fell short.
        reason: String,
    },

    /// The data are degenerate for the model or statistic asked for: the
    /// estimate or statistic does not exist for them (it is infinite or
    /// undefined), and [`Degeneracy`] says why, so that a pipeline can
    /// react — drop an aliased regressor, switch to a penalised fit, skip a
    /// constant group — without reading the message.  Since 0.57 the
    /// regression, ANOVA, survival and Cox fits report these cases with
    /// this variant (up to 0.56 they were `InvalidArgument` or
    /// `ComputationFailed`; the reasons are unchanged).
    ///
    /// ```
    /// use symplex::errors::{Degeneracy, SymplexError};
    /// use symplex::stats::regression::{logit, LogitOpts};
    ///
    /// // Every x > 0 is a success: the likelihood has no finite maximiser.
    /// let y = [false, false, false, true, true, true];
    /// let x: Vec<Vec<f64>> = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0].iter().map(|&v| vec![v]).collect();
    /// let err = logit(&y, &x, true, &LogitOpts::default()).unwrap_err();
    /// assert!(matches!(err, SymplexError::DegenerateData { kind: Degeneracy::Separation, .. }));
    /// ```
    #[error("{operation}: degenerate data ({}): {reason}", kind.describe())]
    DegenerateData {
        /// The operation that met the data.
        operation: &'static str,
        /// How the data are degenerate.
        kind: Degeneracy,
        /// What exactly was found (which column, group or coefficient).
        reason: String,
    },

    /// An error that no other variant can hold: one of a kind without a
    /// variant of its own ([`ErrorKind::Singular`], [`ErrorKind::SizeLimit`],
    /// …), or one that carries its cause
    /// ([`in_operation`](Self::in_operation),
    /// [`with_source`](Self::with_source)).  Read it with
    /// [`kind`](Self::kind) and the accessors.
    #[error(transparent)]
    Opaque(OpaqueError),
}

/// The content of [`SymplexError::Opaque`]: private, read through the
/// methods of [`SymplexError`].
#[derive(Clone, Debug)]
pub struct OpaqueError {
    repr: Box<Repr>,
}

#[derive(Clone, Debug)]
enum Repr {
    /// A kind without a variant, or one whose data the caller did not give.
    Plain {
        kind: ErrorKind,
        operation: &'static str,
        reason: String,
    },
    SizeLimit {
        operation: &'static str,
        limit: LimitExceeded,
    },
    Syntax {
        position: usize,
        message: String,
    },
    /// `error`, which prints and reads as itself, because of `source`.
    /// `error` is never a `Caused` (`SymplexError::caused`), so no reading
    /// recurses more than once.
    Caused {
        error: SymplexError,
        source: Cause,
    },
}

#[derive(Clone, Debug)]
struct Cause(Arc<dyn StdError + Send + Sync>);

// A trait object is neither, and would take both from `SymplexError`, whose
// other content has them.  The cause is only read (`source()`), so a panic
// elsewhere cannot leave it half-changed by this crate.
impl UnwindSafe for Cause {}
impl RefUnwindSafe for Cause {}

impl fmt::Display for OpaqueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &*self.repr {
            Repr::Plain {
                operation, reason, ..
            } => write!(f, "{operation} could not be computed: {reason}"),
            Repr::SizeLimit { operation, limit } => {
                let (what, max) = (limit.kind.noun(), limit.max);
                write!(f, "{operation}: size limit exceeded: {what} ")?;
                match limit.requested {
                    Some(n) => write!(f, "{n}, the maximum is {max}"),
                    None => write!(f, "above the maximum of {max}"),
                }
            }
            Repr::Syntax { position, message } => {
                write!(f, "parse error at position {position}: {message}")
            }
            Repr::Caused { error, .. } => fmt::Display::fmt(error, f),
        }
    }
}

impl StdError for OpaqueError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match &*self.repr {
            Repr::Caused { source, .. } => Some(&*source.0),
            _ => None,
        }
    }
}

/// What kind of failure a [`SymplexError`] is: what a caller branches on.
///
/// The names ([`as_str`](Self::as_str)) are stable.  Every kind belongs to
/// one [`ErrorClass`], which says what the failure claims about the
/// mathematics.
///
/// ```
/// use symplex::errors::{ErrorClass, ErrorKind};
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let err = x.eval_f64().unwrap_err();
/// assert_eq!(err.kind(), ErrorKind::FreeSymbol);
/// assert_eq!(err.class(), ErrorClass::Input);
/// assert_eq!(err.symbol(), Some("x"));
/// assert_eq!("size_limit".parse::<ErrorKind>().unwrap(), ErrorKind::SizeLimit);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Proved: an integral, sum, product or limit diverges
    /// ([`SymplexError::Divergent`]).
    Divergent,
    /// Proved: the value is infinite ([`SymplexError::Infinite`]).
    Infinite,
    /// Proved: the equation or system has no solution
    /// ([`SymplexError::NoSolution`]).
    NoSolution,
    /// Proved: infinitely many solutions where one was asked for
    /// ([`SymplexError::InfiniteSolutions`]).
    InfiniteSolutions,
    /// Proved: the matrix is singular (no variant).
    Singular,
    /// Proved: the matrix has no basis of eigenvectors
    /// ([`SymplexError::NotDiagonalizable`]).
    NotDiagonalizable,
    /// Proved: the object asked for does not exist (no variant).
    DoesNotExist,
    /// Proved: the statistic or estimate does not exist for these data
    /// ([`SymplexError::DegenerateData`]).
    DegenerateData,
    /// Proved: the antiderivative is not elementary (no variant).
    NonElementary,
    /// Unknown: no answer was found, and nothing is claimed
    /// ([`SymplexError::ComputationFailed`] and
    /// [`SymplexError::Unevaluable`]).
    Undetermined,
    /// Unknown: the library has no method for this input
    /// ([`SymplexError::NotImplemented`]).
    Unsupported,
    /// Unknown: an iteration did not converge (no variant).
    NotConverged,
    /// Limit: a documented size limit was reached (no variant; see
    /// [`SymplexError::limit`]).
    SizeLimit,
    /// Limit: the digits asked for were not reached
    /// ([`SymplexError::PrecisionExhausted`]).
    PrecisionExhausted,
    /// Limit: a value is too small for its number format (no variant).
    Underflow,
    /// Limit: a value is too large for its number format (no variant).
    Overflow,
    /// Limit: a deterministic work budget ran out
    /// ([`SymplexError::BudgetExhausted`] and
    /// [`SymplexError::ExpressionSwell`]).
    BudgetExhausted,
    /// Limit: the deadline of the caller's budget passed (no variant).
    DeadlineExceeded,
    /// Limit: the caller cancelled the computation (no variant).
    Cancelled,
    /// Input: an argument is not valid
    /// ([`SymplexError::InvalidArgument`]).
    InvalidArgument,
    /// Input: a number was asked for, and the expression has a free symbol
    /// ([`SymplexError::FreeSymbol`]).
    FreeSymbol,
    /// Input: the text does not parse (no variant; see
    /// [`SymplexError::position`]).
    Syntax,
    /// Input: the assumptions about a symbol contradict each other
    /// ([`SymplexError::ContradictoryAssumptions`]).
    ContradictoryAssumptions,
    /// Internal: a bug in symplex (no variant).
    Internal,
}

/// What a failure claims ([`ErrorKind::class`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorClass {
    /// The thing asked for does not exist: a mathematical statement about
    /// the input.
    Proved,
    /// Nothing is claimed: no answer was found.
    Unknown,
    /// A documented limit of size, precision, range, work or time was
    /// reached; nothing is claimed about the mathematics.
    Limit,
    /// The call is malformed.
    Input,
    /// A bug in symplex.
    Internal,
}

impl ErrorKind {
    /// Every kind, for [`FromStr`].
    const ALL: [ErrorKind; 24] = [
        ErrorKind::Divergent,
        ErrorKind::Infinite,
        ErrorKind::NoSolution,
        ErrorKind::InfiniteSolutions,
        ErrorKind::Singular,
        ErrorKind::NotDiagonalizable,
        ErrorKind::DoesNotExist,
        ErrorKind::DegenerateData,
        ErrorKind::NonElementary,
        ErrorKind::Undetermined,
        ErrorKind::Unsupported,
        ErrorKind::NotConverged,
        ErrorKind::SizeLimit,
        ErrorKind::PrecisionExhausted,
        ErrorKind::Underflow,
        ErrorKind::Overflow,
        ErrorKind::BudgetExhausted,
        ErrorKind::DeadlineExceeded,
        ErrorKind::Cancelled,
        ErrorKind::InvalidArgument,
        ErrorKind::FreeSymbol,
        ErrorKind::Syntax,
        ErrorKind::ContradictoryAssumptions,
        ErrorKind::Internal,
    ];

    /// The class of the kind.
    #[must_use]
    pub const fn class(self) -> ErrorClass {
        match self {
            ErrorKind::Divergent
            | ErrorKind::Infinite
            | ErrorKind::NoSolution
            | ErrorKind::InfiniteSolutions
            | ErrorKind::Singular
            | ErrorKind::NotDiagonalizable
            | ErrorKind::DoesNotExist
            | ErrorKind::DegenerateData
            | ErrorKind::NonElementary => ErrorClass::Proved,
            ErrorKind::Undetermined | ErrorKind::Unsupported | ErrorKind::NotConverged => {
                ErrorClass::Unknown
            }
            ErrorKind::SizeLimit
            | ErrorKind::PrecisionExhausted
            | ErrorKind::Underflow
            | ErrorKind::Overflow
            | ErrorKind::BudgetExhausted
            | ErrorKind::DeadlineExceeded
            | ErrorKind::Cancelled => ErrorClass::Limit,
            ErrorKind::InvalidArgument
            | ErrorKind::FreeSymbol
            | ErrorKind::Syntax
            | ErrorKind::ContradictoryAssumptions => ErrorClass::Input,
            ErrorKind::Internal => ErrorClass::Internal,
        }
    }

    /// The stable name of the kind, `"size_limit"`: for logs, metrics and
    /// messages between programs.  [`FromStr`] reads it back.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ErrorKind::Divergent => "divergent",
            ErrorKind::Infinite => "infinite",
            ErrorKind::NoSolution => "no_solution",
            ErrorKind::InfiniteSolutions => "infinite_solutions",
            ErrorKind::Singular => "singular",
            ErrorKind::NotDiagonalizable => "not_diagonalizable",
            ErrorKind::DoesNotExist => "does_not_exist",
            ErrorKind::DegenerateData => "degenerate_data",
            ErrorKind::NonElementary => "non_elementary",
            ErrorKind::Undetermined => "undetermined",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::NotConverged => "not_converged",
            ErrorKind::SizeLimit => "size_limit",
            ErrorKind::PrecisionExhausted => "precision_exhausted",
            ErrorKind::Underflow => "underflow",
            ErrorKind::Overflow => "overflow",
            ErrorKind::BudgetExhausted => "budget_exhausted",
            ErrorKind::DeadlineExceeded => "deadline_exceeded",
            ErrorKind::Cancelled => "cancelled",
            ErrorKind::InvalidArgument => "invalid_argument",
            ErrorKind::FreeSymbol => "free_symbol",
            ErrorKind::Syntax => "syntax",
            ErrorKind::ContradictoryAssumptions => "contradictory_assumptions",
            ErrorKind::Internal => "internal",
        }
    }
}

/// The [name](ErrorKind::as_str) with spaces: `size limit`.
impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.as_str().replace('_', " "))
    }
}

/// Reads the name that [`ErrorKind::as_str`] writes.
impl FromStr for ErrorKind {
    type Err = SymplexError;

    fn from_str(s: &str) -> Result<Self> {
        ErrorKind::ALL
            .into_iter()
            .find(|k| k.as_str() == s)
            .ok_or_else(|| {
                SymplexError::invalid_argument(
                    "ErrorKind::from_str",
                    format!("no error kind is called {s:?}"),
                )
            })
    }
}

/// The limit that an error of kind [`ErrorKind::SizeLimit`] ran into
/// ([`SymplexError::limit`]).
///
/// ```
/// use symplex::errors::{LimitKind, SymplexError};
///
/// let err = SymplexError::size_limit("my_table", LimitKind::TableCells, 1_000, Some(4_096));
/// let limit = err.limit().unwrap();
/// assert_eq!(limit.kind(), LimitKind::TableCells);
/// assert_eq!((limit.max(), limit.requested()), (1_000, Some(4_096)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[must_use]
pub struct LimitExceeded {
    kind: LimitKind,
    max: u64,
    requested: Option<u64>,
}

impl LimitExceeded {
    /// What the limit counts.
    #[must_use]
    pub const fn kind(&self) -> LimitKind {
        self.kind
    }

    /// The largest value that is accepted.
    #[must_use]
    pub const fn max(&self) -> u64 {
        self.max
    }

    /// What was asked for; `None` when it is not known or does not fit a
    /// `u64`.
    #[must_use]
    pub const fn requested(&self) -> Option<u64> {
        self.requested
    }
}

/// What a size limit counts ([`LimitExceeded::kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LimitKind {
    /// The elements of a list.
    ListLength,
    /// The samples drawn or evaluated.
    Samples,
    /// The entries of a matrix.
    MatrixEntries,
    /// The cells of a table.
    TableCells,
    /// The degree of a polynomial.
    Degree,
    /// The terms of a series.
    SeriesTerms,
    /// The terms of a sum or polynomial.
    Terms,
    /// The order of a derivative.
    DerivativeOrder,
    /// The order of a moment.
    MomentOrder,
    /// The variables of a problem.
    Variables,
    /// The symbols of a context or expression.
    Symbols,
    /// The bits of an exact value.
    ValueBits,
    /// The index into a sequence (`fibonacci(n)`).
    SequenceIndex,
    /// The decimal digits of a result.
    Digits,
    /// An exponent.
    Exponent,
    /// The nesting depth of an input.
    NestingDepth,
    /// The nodes of an expression.
    ExpressionNodes,
}

impl LimitKind {
    /// The word of the message.
    const fn noun(self) -> &'static str {
        match self {
            LimitKind::ListLength => "list length",
            LimitKind::Samples => "samples",
            LimitKind::MatrixEntries => "matrix entries",
            LimitKind::TableCells => "table cells",
            LimitKind::Degree => "degree",
            LimitKind::SeriesTerms => "series terms",
            LimitKind::Terms => "terms",
            LimitKind::DerivativeOrder => "derivative order",
            LimitKind::MomentOrder => "moment order",
            LimitKind::Variables => "variables",
            LimitKind::Symbols => "symbols",
            LimitKind::ValueBits => "bits of a value",
            LimitKind::SequenceIndex => "sequence index",
            LimitKind::Digits => "digits",
            LimitKind::Exponent => "exponent",
            LimitKind::NestingDepth => "nesting depth",
            LimitKind::ExpressionNodes => "expression nodes",
        }
    }
}

/// How data are degenerate for a model ([`SymplexError::DegenerateData`]).
///
/// Exact methods (least squares and ANOVA over ℚ, Kaplan–Meier, the
/// log-rank test) decide these exactly.  The `f64` maximum-likelihood
/// fits (logistic and Cox regression) decide [`Collinear`](Self::Collinear)
/// numerically, to the threshold each documents, and
/// [`Separation`](Self::Separation) by the signature of a diverging
/// Newton iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Degeneracy {
    /// The design is rank deficient: a regressor (covariate) is a linear
    /// combination of the others — a duplicated or constant column next to
    /// an intercept, a full set of dummies, a covariate constant within
    /// every risk set — so its coefficient is not identified.
    Collinear,
    /// The likelihood has no finite maximiser, so some coefficient is
    /// infinite: complete or quasi-complete separation of the outcomes in a
    /// logistic model, a monotone partial likelihood in a Cox model.
    Separation,
    /// The response takes a single value: there is no variation to model
    /// (a constant `y` in least squares, a single outcome class).
    ConstantResponse,
    /// A variance the statistic divides by is zero — a perfect fit, groups
    /// without within-group variation, a constant variable — so the
    /// statistic is undefined.
    ZeroVariance,
    /// No events were observed (every subject censored): a survival
    /// comparison or hazard model has no information.
    NoEvents,
}

impl Degeneracy {
    /// A short description, used in the error message.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Degeneracy::Collinear => "collinear design",
            Degeneracy::Separation => "separation",
            Degeneracy::ConstantResponse => "constant response",
            Degeneracy::ZeroVariance => "zero variance",
            Degeneracy::NoEvents => "no events",
        }
    }
}

/// Reading an error.
impl SymplexError {
    /// What kind of failure this is.
    ///
    /// ```
    /// use symplex::errors::ErrorKind;
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// match (1 / &x).try_integrate_definite(&x, &ctx.int(0), &ctx.int(1)) {
    ///     Ok(v) => println!("{v}"),
    ///     Err(e) if e.kind() == ErrorKind::Divergent => println!("infinite area"),
    ///     Err(e) if e.is_refusal() => println!("no answer: {e}"),
    ///     Err(e) => println!("{e}"),
    /// }
    /// ```
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        match self {
            SymplexError::ContradictoryAssumptions { .. } => ErrorKind::ContradictoryAssumptions,
            SymplexError::PrecisionExhausted { .. } => ErrorKind::PrecisionExhausted,
            SymplexError::FreeSymbol { .. } => ErrorKind::FreeSymbol,
            SymplexError::Infinite { .. } => ErrorKind::Infinite,
            SymplexError::Unevaluable { .. } | SymplexError::ComputationFailed { .. } => {
                ErrorKind::Undetermined
            }
            SymplexError::NotImplemented(_) => ErrorKind::Unsupported,
            SymplexError::Divergent { .. } => ErrorKind::Divergent,
            SymplexError::NoSolution { .. } => ErrorKind::NoSolution,
            SymplexError::InfiniteSolutions { .. } => ErrorKind::InfiniteSolutions,
            SymplexError::InvalidArgument { .. } => ErrorKind::InvalidArgument,
            SymplexError::BudgetExhausted { .. } | SymplexError::ExpressionSwell { .. } => {
                ErrorKind::BudgetExhausted
            }
            SymplexError::NotDiagonalizable { .. } => ErrorKind::NotDiagonalizable,
            SymplexError::DegenerateData { .. } => ErrorKind::DegenerateData,
            SymplexError::Opaque(e) => match &*e.repr {
                Repr::Plain { kind, .. } => *kind,
                Repr::SizeLimit { .. } => ErrorKind::SizeLimit,
                Repr::Syntax { .. } => ErrorKind::Syntax,
                Repr::Caused { error, .. } => error.kind(),
            },
        }
    }

    /// The class of the [`kind`](Self::kind).
    #[must_use]
    pub fn class(&self) -> ErrorClass {
        self.kind().class()
    }

    /// Whether the error states a mathematical fact about the input: the
    /// thing asked for does not exist ([`ErrorClass::Proved`]).
    #[must_use]
    pub fn is_proved(&self) -> bool {
        self.class() == ErrorClass::Proved
    }

    /// Whether the library gave up without a claim about the mathematics:
    /// no method, or a limit ([`ErrorClass::Unknown`] or
    /// [`ErrorClass::Limit`]).
    #[must_use]
    pub fn is_refusal(&self) -> bool {
        matches!(self.class(), ErrorClass::Unknown | ErrorClass::Limit)
    }

    /// The error itself, without the cause that
    /// [`with_source`](Self::with_source) or
    /// [`in_operation`](Self::in_operation) attached.
    fn uncaused(&self) -> &SymplexError {
        match self {
            SymplexError::Opaque(e) => match &*e.repr {
                Repr::Caused { error, .. } => error,
                _ => self,
            },
            _ => self,
        }
    }

    /// The size limit that was exceeded, for an error of kind
    /// [`ErrorKind::SizeLimit`].
    #[must_use]
    pub fn limit(&self) -> Option<LimitExceeded> {
        match self.uncaused() {
            SymplexError::Opaque(e) => match &*e.repr {
                Repr::SizeLimit { limit, .. } => Some(*limit),
                _ => None,
            },
            _ => None,
        }
    }

    /// The [`Degeneracy`] of a [`DegenerateData`](Self::DegenerateData)
    /// error, `None` for every other kind.
    #[must_use]
    pub fn degeneracy(&self) -> Option<Degeneracy> {
        match self.uncaused() {
            SymplexError::DegenerateData { kind, .. } => Some(*kind),
            _ => None,
        }
    }

    /// Which budget ran out, for a
    /// [`BudgetExhausted`](Self::BudgetExhausted) error.
    /// [`ExpressionSwell`](Self::ExpressionSwell), also of kind
    /// [`ErrorKind::BudgetExhausted`], has no [`BudgetKind`]: `None`.
    #[must_use]
    pub fn budget(&self) -> Option<BudgetKind> {
        match self.uncaused() {
            SymplexError::BudgetExhausted { kind, .. } => Some(*kind),
            _ => None,
        }
    }

    /// The name of the symbol that a [`FreeSymbol`](Self::FreeSymbol) or
    /// [`ContradictoryAssumptions`](Self::ContradictoryAssumptions) error
    /// is about.
    #[must_use]
    pub fn symbol(&self) -> Option<&str> {
        match self.uncaused() {
            SymplexError::FreeSymbol { name } => Some(name),
            SymplexError::ContradictoryAssumptions { symbol, .. } => Some(symbol),
            _ => None,
        }
    }

    /// The digits that were asked for, for a
    /// [`PrecisionExhausted`](Self::PrecisionExhausted) error.
    #[must_use]
    pub fn digits_requested(&self) -> Option<u32> {
        match self.uncaused() {
            SymplexError::PrecisionExhausted { requested, .. } => Some(*requested),
            _ => None,
        }
    }

    /// The digits that were reached, for a
    /// [`PrecisionExhausted`](Self::PrecisionExhausted) error.
    #[must_use]
    pub fn digits_achieved(&self) -> Option<u32> {
        match self.uncaused() {
            SymplexError::PrecisionExhausted { achieved, .. } => Some(*achieved),
            _ => None,
        }
    }

    /// The byte offset in the input at which parsing stopped, for an error
    /// of kind [`ErrorKind::Syntax`].
    #[must_use]
    pub fn position(&self) -> Option<usize> {
        match self.uncaused() {
            SymplexError::Opaque(e) => match &*e.repr {
                Repr::Syntax { position, .. } => Some(*position),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Building an error: for an implementation of a library trait
/// ([`Family`](crate::stats::Family)) or a closure handed to the library.
impl SymplexError {
    /// An error of any kind: `reason` says why `operation` failed.
    ///
    /// The data that some kinds carry (a [`limit`](Self::limit), a
    /// [`degeneracy`](Self::degeneracy), a [`symbol`](Self::symbol), …) are
    /// absent; [`size_limit`](Self::size_limit),
    /// [`degenerate`](Self::degenerate) and
    /// [`free_symbol`](Self::free_symbol) take them.
    ///
    /// ```
    /// use symplex::errors::{ErrorKind, SymplexError};
    ///
    /// let err = SymplexError::new(ErrorKind::Singular, "my_inverse", "the determinant is 0");
    /// assert_eq!(err.kind(), ErrorKind::Singular);
    /// assert_eq!(err.to_string(), "my_inverse could not be computed: the determinant is 0");
    /// ```
    pub fn new(kind: ErrorKind, operation: &'static str, reason: impl Into<String>) -> Self {
        let reason = said(reason);
        match kind {
            ErrorKind::Undetermined => Self::undetermined(operation, reason),
            ErrorKind::InvalidArgument => Self::invalid_argument(operation, reason),
            ErrorKind::Divergent => Self::divergent(operation, reason),
            ErrorKind::NoSolution => Self::no_solution(operation, reason),
            ErrorKind::InfiniteSolutions => Self::infinite_solutions(operation, reason),
            ErrorKind::NotDiagonalizable => Self::not_diagonalizable(operation, reason),
            // These two variants have no field for the operation.
            ErrorKind::Infinite => Self::infinite(format!("{operation}: {reason}")),
            ErrorKind::Unsupported => Self::unsupported(format!("{operation}: {reason}")),
            _ => Self::opaque(Repr::Plain {
                kind,
                operation,
                reason,
            }),
        }
    }

    /// [`InvalidArgument`](Self::InvalidArgument) for `operation`: a
    /// caller-supplied value that fails validation (a shape, a parameter
    /// out of range, a symbol that is not one of the variables).
    pub fn invalid_argument(operation: &'static str, reason: impl Into<String>) -> Self {
        SymplexError::InvalidArgument {
            operation,
            reason: said(reason),
        }
    }

    /// An error of kind [`ErrorKind::Undetermined`]: `operation` found no
    /// answer, and nothing is claimed.
    pub fn undetermined(operation: &'static str, reason: impl Into<String>) -> Self {
        Self::computation_failed(operation, reason)
    }

    /// [`ComputationFailed`](Self::ComputationFailed) for `operation`: the
    /// algorithm could not complete on valid input (a budget ran out, a
    /// series did not converge, an internal invariant did not hold).  New
    /// code names the kind instead: [`undetermined`](Self::undetermined),
    /// or [`new`](Self::new) with [`ErrorKind::NotConverged`],
    /// [`ErrorKind::Internal`], ….
    pub fn computation_failed(operation: &'static str, reason: impl Into<String>) -> Self {
        SymplexError::ComputationFailed {
            operation,
            reason: said(reason),
        }
    }

    /// An error of kind [`ErrorKind::Unsupported`]: the library has no
    /// method for `what`.
    pub fn unsupported(what: impl Into<String>) -> Self {
        SymplexError::NotImplemented(said(what))
    }

    /// [`DegenerateData`](Self::DegenerateData) for `operation`: the data
    /// admit no estimate or statistic of the kind asked for.
    pub fn degenerate(
        operation: &'static str,
        kind: Degeneracy,
        reason: impl Into<String>,
    ) -> Self {
        SymplexError::DegenerateData {
            operation,
            kind,
            reason: said(reason),
        }
    }

    /// An error of kind [`ErrorKind::SizeLimit`]: `operation` accepts at
    /// most `max` of what `kind` counts.  `requested` is `None` when it is
    /// not known or does not fit a `u64`.
    pub fn size_limit(
        operation: &'static str,
        kind: LimitKind,
        max: u64,
        requested: Option<u64>,
    ) -> Self {
        Self::opaque(Repr::SizeLimit {
            operation,
            limit: LimitExceeded {
                kind,
                max,
                requested,
            },
        })
    }

    /// [`FreeSymbol`](Self::FreeSymbol): a number was asked for, and the
    /// expression contains the symbol `name`.
    pub fn free_symbol(name: impl Into<String>) -> Self {
        SymplexError::FreeSymbol { name: name.into() }
    }

    /// The same error, of the same kind and with the same data, reported by
    /// the outer `operation`; the original is its
    /// [`source`](std::error::Error::source).  A message that does not name
    /// an operation stays as it is.  The result is read with
    /// [`kind`](Self::kind), not by its variant.
    ///
    /// ```
    /// use std::error::Error;
    /// use symplex::errors::{ErrorKind, SymplexError};
    ///
    /// let inner = SymplexError::invalid_argument("det", "the matrix is not square");
    /// let outer = inner.in_operation("my_inverse");
    /// assert_eq!(outer.kind(), ErrorKind::InvalidArgument);
    /// assert_eq!(outer.to_string(), "my_inverse: invalid argument: the matrix is not square");
    /// assert_eq!(
    ///     outer.source().unwrap().to_string(),
    ///     "det: invalid argument: the matrix is not square"
    /// );
    /// ```
    pub fn in_operation(self, operation: &'static str) -> Self {
        let mut renamed = self.uncaused().clone();
        match &mut renamed {
            SymplexError::ComputationFailed { operation: o, .. }
            | SymplexError::Divergent { operation: o, .. }
            | SymplexError::NoSolution { operation: o, .. }
            | SymplexError::InfiniteSolutions { operation: o, .. }
            | SymplexError::InvalidArgument { operation: o, .. }
            | SymplexError::BudgetExhausted { operation: o, .. }
            | SymplexError::ExpressionSwell { operation: o, .. }
            | SymplexError::NotDiagonalizable { operation: o, .. }
            | SymplexError::DegenerateData { operation: o, .. } => *o = operation,
            SymplexError::Opaque(e) => match &mut *e.repr {
                Repr::Plain { operation: o, .. } | Repr::SizeLimit { operation: o, .. } => {
                    *o = operation;
                }
                Repr::Syntax { .. } | Repr::Caused { .. } => {}
            },
            SymplexError::ContradictoryAssumptions { .. }
            | SymplexError::PrecisionExhausted { .. }
            | SymplexError::FreeSymbol { .. }
            | SymplexError::Unevaluable { .. }
            | SymplexError::Infinite { .. }
            | SymplexError::NotImplemented(_) => {}
        }
        Self::caused(renamed, Cause(Arc::new(self)))
    }

    /// The same error with `source` as its cause
    /// ([`Error::source`](std::error::Error::source)); a cause it had
    /// before is replaced.  The result is read with [`kind`](Self::kind),
    /// not by its variant.
    pub fn with_source(self, source: impl StdError + Send + Sync + 'static) -> Self {
        Self::caused(self.uncaused().clone(), Cause(Arc::new(source)))
    }

    /// `error` (not a `Caused`) because of `source`.
    fn caused(error: SymplexError, source: Cause) -> Self {
        Self::opaque(Repr::Caused { error, source })
    }

    fn opaque(repr: Repr) -> Self {
        SymplexError::Opaque(OpaqueError {
            repr: Box::new(repr),
        })
    }
}

/// The constructors of the crate's own code, one per remaining variant.
impl SymplexError {
    /// [`Unevaluable`](Self::Unevaluable), of kind
    /// [`ErrorKind::Undetermined`].
    pub(crate) fn unevaluable(reason: impl Into<String>) -> Self {
        SymplexError::Unevaluable {
            reason: said(reason),
        }
    }

    /// [`Infinite`](Self::Infinite).
    pub(crate) fn infinite(reason: impl Into<String>) -> Self {
        SymplexError::Infinite {
            reason: said(reason),
        }
    }

    /// [`Divergent`](Self::Divergent).
    pub(crate) fn divergent(operation: &'static str, reason: impl Into<String>) -> Self {
        SymplexError::Divergent {
            operation,
            reason: said(reason),
        }
    }

    /// [`NoSolution`](Self::NoSolution).
    pub(crate) fn no_solution(operation: &'static str, reason: impl Into<String>) -> Self {
        SymplexError::NoSolution {
            operation,
            reason: said(reason),
        }
    }

    /// [`InfiniteSolutions`](Self::InfiniteSolutions).
    pub(crate) fn infinite_solutions(operation: &'static str, reason: impl Into<String>) -> Self {
        SymplexError::InfiniteSolutions {
            operation,
            reason: said(reason),
        }
    }

    /// [`NotDiagonalizable`](Self::NotDiagonalizable).
    pub(crate) fn not_diagonalizable(operation: &'static str, reason: impl Into<String>) -> Self {
        SymplexError::NotDiagonalizable {
            operation,
            reason: said(reason),
        }
    }

    /// [`PrecisionExhausted`](Self::PrecisionExhausted).
    pub(crate) fn precision_exhausted(requested: u32, achieved: u32) -> Self {
        SymplexError::PrecisionExhausted {
            requested,
            achieved,
        }
    }

    /// [`BudgetExhausted`](Self::BudgetExhausted).
    pub(crate) fn budget_exhausted(operation: &'static str, kind: BudgetKind) -> Self {
        SymplexError::BudgetExhausted { operation, kind }
    }

    /// [`ExpressionSwell`](Self::ExpressionSwell), of kind
    /// [`ErrorKind::BudgetExhausted`].
    pub(crate) fn expression_swell(operation: &'static str, nodes: usize) -> Self {
        SymplexError::ExpressionSwell { operation, nodes }
    }

    /// [`ContradictoryAssumptions`](Self::ContradictoryAssumptions).
    pub(crate) fn contradictory_assumptions(
        symbol: impl Into<String>,
        a: impl Into<String>,
        b: impl Into<String>,
    ) -> Self {
        SymplexError::ContradictoryAssumptions {
            symbol: symbol.into(),
            a: a.into(),
            b: b.into(),
        }
    }

    /// An error of kind [`ErrorKind::Syntax`]: `message` about the byte
    /// `position` of the input.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the parser still returns its own `ParseError`")
    )]
    pub(crate) fn syntax(position: usize, message: impl Into<String>) -> Self {
        Self::opaque(Repr::Syntax {
            position,
            message: message.into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The crate-private constructors build exactly the variant they name.
    /// Oracle: the literal, compared through `Debug`, which prints every
    /// field.
    #[test]
    fn private_constructors_build_their_variant() {
        let same = |built: SymplexError, literal: SymplexError| {
            assert_eq!(format!("{built:?}"), format!("{literal:?}"));
            assert_eq!(built.to_string(), literal.to_string());
        };
        let r = || "why".to_string();
        let operation = "op";
        same(
            SymplexError::unevaluable("why"),
            SymplexError::Unevaluable { reason: r() },
        );
        same(
            SymplexError::infinite("why"),
            SymplexError::Infinite { reason: r() },
        );
        same(
            SymplexError::divergent(operation, "why"),
            SymplexError::Divergent {
                operation,
                reason: r(),
            },
        );
        same(
            SymplexError::no_solution(operation, "why"),
            SymplexError::NoSolution {
                operation,
                reason: r(),
            },
        );
        same(
            SymplexError::infinite_solutions(operation, "why"),
            SymplexError::InfiniteSolutions {
                operation,
                reason: r(),
            },
        );
        same(
            SymplexError::not_diagonalizable(operation, "why"),
            SymplexError::NotDiagonalizable {
                operation,
                reason: r(),
            },
        );
        same(
            SymplexError::precision_exhausted(30, 12),
            SymplexError::PrecisionExhausted {
                requested: 30,
                achieved: 12,
            },
        );
        same(
            SymplexError::budget_exhausted(operation, BudgetKind::Work),
            SymplexError::BudgetExhausted {
                operation,
                kind: BudgetKind::Work,
            },
        );
        same(
            SymplexError::expression_swell(operation, 7),
            SymplexError::ExpressionSwell {
                operation,
                nodes: 7,
            },
        );
        same(
            SymplexError::contradictory_assumptions("x", "real", "imaginary"),
            SymplexError::ContradictoryAssumptions {
                symbol: "x".into(),
                a: "real".into(),
                b: "imaginary".into(),
            },
        );
    }

    #[test]
    fn a_syntax_error_has_a_position() {
        let e = SymplexError::syntax(4, "unexpected `)`");
        assert_eq!(e.kind(), ErrorKind::Syntax);
        assert_eq!(e.position(), Some(4));
        assert_eq!(e.to_string(), "parse error at position 4: unexpected `)`");
        assert_eq!(e.in_operation("f").position(), Some(4));
    }

    /// `ALL` misses no kind: the match has no wildcard, so a new kind stops
    /// this test from compiling until it is counted here.
    #[test]
    fn all_lists_every_kind_once() {
        for (i, k) in ErrorKind::ALL.into_iter().enumerate() {
            assert_eq!(k as usize, i, "{k:?}");
        }
        let last = |k: ErrorKind| match k {
            ErrorKind::Divergent
            | ErrorKind::Infinite
            | ErrorKind::NoSolution
            | ErrorKind::InfiniteSolutions
            | ErrorKind::Singular
            | ErrorKind::NotDiagonalizable
            | ErrorKind::DoesNotExist
            | ErrorKind::DegenerateData
            | ErrorKind::NonElementary
            | ErrorKind::Undetermined
            | ErrorKind::Unsupported
            | ErrorKind::NotConverged
            | ErrorKind::SizeLimit
            | ErrorKind::PrecisionExhausted
            | ErrorKind::Underflow
            | ErrorKind::Overflow
            | ErrorKind::BudgetExhausted
            | ErrorKind::DeadlineExceeded
            | ErrorKind::Cancelled
            | ErrorKind::InvalidArgument
            | ErrorKind::FreeSymbol
            | ErrorKind::Syntax
            | ErrorKind::ContradictoryAssumptions => false,
            ErrorKind::Internal => true,
        };
        assert!(ErrorKind::ALL.last().is_some_and(|&k| last(k)));
    }
}
