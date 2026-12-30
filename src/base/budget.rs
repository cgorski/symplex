//! Limits on one call: an absolute deadline, a relative time limit, a cap
//! on the number of steps, an allowance of work and a token that cancels it.
//!
//! [`Budget`] is the one spelling of "how long may this run" for every
//! budgeted algorithm — the exact simplex ([`linprog`](crate::linprog)),
//! the certificate provers (`PolyhedronOpts`, `SosOpts`) and whatever
//! follows.  It is *declarative*: a relative `time_limit` is turned into
//! an absolute deadline when the call **starts** ([`Budget::start`]), so
//! an option set built once gives every call a fresh allowance, while an
//! absolute `deadline` is shared by every call under it.
//!
//! The two helpers [`deadline_from`] and [`deadline_passed`] are the rule
//! behind that — the earlier of the absolute deadline and now + limit, and
//! "has it passed" with `None` never passing.
//!
//! # The budget in force on a thread
//!
//! [`Budget::run`] puts a budget in force for a block, and a context's
//! default ([`Context::set_budget`](crate::context::Context::set_budget))
//! for one call.  A thread has a stack of budgets in force (`Meter`) and
//! one counter: `Arena::intern` calls `tick` once per node it is asked
//! for (in the arena of a context: once a budget has been in force there),
//! and all but a few of these calls only count down to the next
//! *checkpoint*, where the meter compares the work with the caps and, if one
//! is set, reads the token and the clock.  A limit found spent
//! there is *sticky*: it stays the hit of its budget and of every budget
//! inside.
//!
//! An engine asks `Arena::work_exhausted` or `stop` and takes the refusal
//! it already has; nothing is ever interrupted from outside, so no lock, no
//! memo and no half-built state is left behind.  **A result that a stop cut
//! short is never remembered**: a memo that outlives the call must not be
//! written once `cut_short` is true, or the engine that fills it must not see
//! the stop (`Arena::heed_stop`, `aside`).
//!
//! Numeric code stops only inside `numeric`, the body of a numeric call of
//! the user, which drops its result after a stop.  Within it the evaluator
//! stops when the call itself asked for the value (`evaluating`), not when
//! symbolic code did (`symbolic`): a zero test reads an error as "no
//! evidence of a zero".
//!
//! # Deterministic work budgets
//!
//! A deadline is the caller's choice; the limits the engines set
//! themselves must not depend on the machine or on what the context
//! already holds, or the same input gives different answers.  They count
//! **work**, in units named by a [`BudgetKind`]:
//!
//! * `Work { spent, cap, kind }` is a budget charged explicitly (a
//!   quadrature charges one unit per integrand evaluation);
//! * `WorkScope` (RAII, crate-internal) bounds the nodes an engine builds
//!   while it lives, counted as **interns attempted** in the arena — every
//!   construction, whether hash-consing finds the node already present or
//!   not.  Scopes of one kind nest (the inner one is the tighter of its own
//!   cap and what the enclosing one has left); kinds do not interact.
//!
//! Up to 0.48 the series and integration limits measured the *growth* of
//! the arena, which depends on what hash-consing finds already present: in
//! a context that had done the computation before, nothing was new, the
//! limit never bit, and `series(sign(asin(asin(x))), x, 1, 3)` repeated
//! seven times in one context took 0.70, 1.88, 4.01 … 15.47 s.  The
//! quadrature stopped after 20 s of wall-clock time, so its answer depended
//! on the speed of the machine.  When a budget surfaces as an error it is
//! [`SymplexError::BudgetExhausted`] with its kind.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::base::arena::Arena;
use crate::base::errors::SymplexError;

/// How much a call may do: an absolute deadline, a relative time limit, a
/// cap on the number of steps (pivots, iterations), an allowance of
/// [`work`](Self::work) and a [`CancelToken`] that stops it from outside.
/// Each defaults to "none".
///
/// A budget is given in one of three ways:
///
/// * [`run`](Self::run) puts it in force for a block of code;
/// * [`Context::set_budget`](crate::context::Context::set_budget) makes it
///   the default of every call on a context;
/// * the exact linear programs and the certificate provers take one as an
///   option ([`LpProblem::with_budget`](crate::linprog::LpProblem::with_budget)).
///   They read its deadline, time limit and step cap, not its work or its
///   token.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::{Budget, BudgetHit};
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let f = x.powi(2) * x.sin();
///
/// // Enough work: the answer, and no limit was hit.
/// let done = Budget::work(1_000_000).run(|| f.integrate(&x));
/// assert_eq!(done.hit(), None);
/// let answer = done.into_result()?;
///
/// // Too little: the call returns the unevaluated integral, and says why.
/// let cut = Budget::work(10).run(|| f.integrate(&x));
/// assert_eq!(cut.hit(), Some(BudgetHit::Work));
/// assert!(cut.into_value().has_unevaluated());
///
/// // Nothing of the short attempt is remembered.
/// assert_eq!(f.integrate(&x), answer);
/// # Ok::<(), SymplexError>(())
/// ```
///
/// # What a unit of work is
///
/// One expression node asked for: a sum, a product, a function value, a
/// number is built, or found because it exists already.  Numeric code, which
/// builds none, counts what takes about as long (of the order of a
/// microsecond), from the sizes it works on: the nodes it evaluates and their
/// bits, the terms of a series, the points of a quadrature, the steps of a
/// root search.  The count depends
/// neither on the machine nor on the time: in a new context, a budget of work
/// alone gives the same outcome everywhere.  A context that has computed
/// before can need less, because it remembers what it found out about
/// constants ("this is 0").  The count of a call may change between versions
/// of the library.
///
/// # Which calls stop
///
/// A budget in force can only stop a call at a *checkpoint*.  In this
/// release:
///
/// * **Numeric calls stop**: `eval_f64`, `eval_decimal`, `eval_complex64`,
///   `integrate_numeric` and its forms, the quantiles and samplers of
///   distributions, and the root finders and minimizers of
///   [`optimize`](crate::optimize).  They return
///   [`SymplexError::BudgetExhausted`] with [`BudgetKind::Work`]
///   ([`SymplexError::ComputationFailed`] for a deadline or a cancellation),
///   never a value with fewer digits.  Once the budget of a block is spent,
///   every further one is refused at once.
/// * **Symbolic integration stops**, and with it the
///   operations that integrate (the solver of differential equations, for
///   example): they give the refusal they give for an integral without a
///   closed form.
/// * **Every other operation is counted, but runs to its end**; its result is
///   complete.  That includes the numeric values it decides by: a zero test
///   (`is_zero`, `simplify`, the rank of a matrix) is not cut short, because
///   "not decided in time" would read as "not zero".
/// * **Exact arithmetic is counted in part** (the gcds of long integers,
///   products of dense polynomials) and stops nothing itself; compiled
///   functions, exact matrices and linear programs are not counted.  A
///   deadline or a token is not looked at while one runs.
///
/// So a budget does not yet bound every call.  What it reports is right in
/// either case: a limit that has run out by the end of the block is reported
/// by [`Budgeted::hit`], whether or not it stopped anything.  More engines
/// will stop in later releases, without a change to this interface.
///
/// # The step cap and the deadline of a linear program
///
/// The deadline is checked at every step (for the simplex: before the
/// entering column is chosen), the step cap before the step is performed,
/// and both are shared by the `i64 → i128 → 256-bit → BigInt` attempts of
/// one solve: steps begun by an attempt that overflowed its cell type
/// still count, and the deadline is absolute.  When it runs out,
/// [`LpProblem::solve`](crate::linprog::LpProblem::solve) returns
/// [`LpStatus::BudgetExhausted`](crate::linprog::LpStatus::BudgetExhausted).
///
/// **Absolute vs relative.**  [`deadline`](Self::deadline) is an instant;
/// [`time_limit`](Self::time_limit) is measured from the moment the
/// budgeted call starts ([`start`](Self::start) resolves it; when both are
/// set the earlier applies).  [`within`](Self::within) is the eager form:
/// it fixes the deadline *now*.
///
/// `#[non_exhaustive]`: build it with the constructors and `with_*`
/// builders.
///
/// ```
/// use std::time::Duration;
/// use symplex::linprog::{Budget, LpProblem, LpStatus, qi};
///
/// // min x + y  s.t.  x + 2y ≥ 1,  3x + y ≥ 1  needs two pivots: one is not enough.
/// let p = LpProblem::minimize(vec![qi(1), qi(1)])
///     .ge(vec![qi(1), qi(2)], qi(1))
///     .ge(vec![qi(3), qi(1)], qi(1));
/// let sol = p.clone().with_budget(Budget::max_pivots(1)).solve().unwrap();
/// assert_eq!(sol.status, LpStatus::BudgetExhausted);
/// assert!(sol.x.is_empty() && sol.objective.is_none());
/// // A generous budget changes nothing.
/// let sol = p.with_budget(Budget::within(Duration::from_secs(60)).with_max_pivots(1000)).solve().unwrap();
/// assert_eq!(sol.status, LpStatus::Optimal);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Budget {
    /// Stop once this instant has passed.
    pub deadline: Option<Instant>,
    /// Time allowed, measured from the start of the budgeted call.  When
    /// both this and `deadline` are set the earlier one applies.
    pub time_limit: Option<Duration>,
    /// Stop before performing this many steps — simplex pivots, across
    /// both phases and all cell-type attempts (and, for a prover, across
    /// every LP of the call).
    pub max_pivots: Option<usize>,
    /// Units of work allowed ([`Budget::work`]).
    pub(crate) work: Option<u64>,
    /// The token that stops the calls under this budget.
    pub(crate) cancel: Option<CancelToken>,
}

impl Budget {
    /// No limit at all.
    pub const fn unlimited() -> Self {
        Budget {
            deadline: None,
            time_limit: None,
            max_pivots: None,
            work: None,
            cancel: None,
        }
    }

    /// A budget with only an absolute deadline.
    pub const fn deadline(at: Instant) -> Self {
        Budget {
            deadline: Some(at),
            time_limit: None,
            max_pivots: None,
            work: None,
            cancel: None,
        }
    }

    /// A budget with only a pivot (step) cap.
    pub const fn max_pivots(n: usize) -> Self {
        Budget {
            deadline: None,
            time_limit: None,
            max_pivots: Some(n),
            work: None,
            cancel: None,
        }
    }

    /// A budget whose deadline is `duration` from **now** (eager: the clock
    /// starts here, not when the call starts).  A duration too large to
    /// represent as an instant means no deadline.  For a per-call
    /// allowance use [`time_limit`](Self::time_limit).
    pub fn within(duration: Duration) -> Self {
        Budget {
            deadline: Instant::now().checked_add(duration),
            time_limit: None,
            max_pivots: None,
            work: None,
            cancel: None,
        }
    }

    /// A budget with only a relative time limit, resolved when the call
    /// starts.
    pub const fn time_limit(duration: Duration) -> Self {
        Budget {
            deadline: None,
            time_limit: Some(duration),
            max_pivots: None,
            work: None,
            cancel: None,
        }
    }

    /// A budget with only an allowance of `units` of work: about that many
    /// expression nodes asked for (see [the type](Self#what-a-unit-of-work-is)).
    /// Deterministic: it never reads the clock.
    ///
    /// For scale, in this release: `(x + 1).powi(2).expand()` takes 11 units,
    /// the integral of `x²·sin x` 155, that of `1/(x⁴ + 1)` 1,400; a million
    /// units are of the order of a second.
    pub const fn work(units: u64) -> Self {
        Budget {
            deadline: None,
            time_limit: None,
            max_pivots: None,
            work: Some(units),
            cancel: None,
        }
    }

    /// Set (or replace) the absolute deadline.
    #[must_use]
    pub fn with_deadline(mut self, at: Instant) -> Self {
        self.deadline = Some(at);
        self
    }

    /// Set (or replace) the relative time limit.
    #[must_use]
    pub fn with_time_limit(mut self, limit: Duration) -> Self {
        self.time_limit = Some(limit);
        self
    }

    /// Set (or replace) the pivot cap.
    #[must_use]
    pub fn with_max_pivots(mut self, n: usize) -> Self {
        self.max_pivots = Some(n);
        self
    }

    /// Set (or replace) the step cap — the same field as
    /// [`with_max_pivots`](Self::with_max_pivots), named for algorithms
    /// whose step is not a pivot.
    #[must_use]
    pub fn with_max_steps(self, n: usize) -> Self {
        self.with_max_pivots(n)
    }

    /// Set (or replace) the allowance of [`work`](Self::work).
    #[must_use]
    pub fn with_work(mut self, units: u64) -> Self {
        self.work = Some(units);
        self
    }

    /// Set (or replace) the token that stops the calls under this budget:
    /// they stop at the next checkpoint after [`CancelToken::cancel`].
    #[must_use]
    pub fn with_cancel(mut self, token: &CancelToken) -> Self {
        self.cancel = Some(token.clone());
        self
    }

    /// The allowance of [`work`](Self::work), if there is one.
    pub const fn work_value(&self) -> Option<u64> {
        self.work
    }

    /// Is every limit absent (and no token set)?
    pub const fn is_unlimited(&self) -> bool {
        self.deadline.is_none()
            && self.time_limit.is_none()
            && self.max_pivots.is_none()
            && self.work.is_none()
            && self.cancel.is_none()
    }

    /// Runs `f` with this budget in force for every call of symplex that
    /// `f` makes on this thread, on any context, and says whether a limit
    /// ran out.
    ///
    /// * The allowance is the block's: the time limit starts now, and the
    ///   calls inside share the work.
    /// * It takes the place of the default of a context
    ///   ([`Context::set_budget`](crate::context::Context::set_budget)), in
    ///   both directions: `Budget::unlimited().run(…)` lifts the default for
    ///   a call you trust.
    /// * Blocks nest: what runs in an inner block counts for the outer one
    ///   too, and once the outer budget is spent the inner calls stop.  An
    ///   inner limit that runs out does not touch the outer block.
    /// * `f` always runs, even if the token is cancelled or the deadline has
    ///   passed already; the calls in it then stop at their first
    ///   checkpoint.
    /// * A thread started by `f` is not under the budget.  Give it a `run` of
    ///   its own, with the same [`CancelToken`].
    /// * `max_pivots` is not looked at: only the linear programs count
    ///   steps, and they take their own budget.
    ///
    /// If `f` panics the budget goes out of force and the panic continues.
    ///
    /// Which calls stop in this release is said
    /// [above](Self#which-calls-stop).
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::{Budget, BudgetHit, CancelToken};
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let token = CancelToken::new();
    /// let budget = Budget::unlimited().with_cancel(&token);
    ///
    /// assert_eq!(budget.run(|| x.sin().integrate(&x)).hit(), None);
    /// token.cancel(); // from any thread
    /// let stopped = budget.run(|| x.sin().integrate(&x));
    /// assert_eq!(stopped.hit(), Some(BudgetHit::Cancelled));
    /// ```
    pub fn run<T>(&self, f: impl FnOnce() -> T) -> Budgeted<T> {
        let scope = CallScope::open(self);
        let value = f();
        Budgeted {
            value,
            hit: scope.finish(),
        }
    }

    /// The deadline of a call starting now: the earlier of `deadline` and
    /// now + `time_limit` (see [`deadline_from`]).
    pub fn deadline_from_now(&self) -> Option<Instant> {
        deadline_from(self.deadline, self.time_limit)
    }

    /// The budget of a call starting now: the relative time limit is
    /// folded into the absolute deadline (the earlier of the two) and
    /// cleared, so the result can be checked with
    /// [`deadline_passed`](Self::deadline_passed) alone.
    #[must_use]
    pub fn start(&self) -> Self {
        Budget {
            deadline: self.deadline_from_now(),
            time_limit: None,
            ..self.clone()
        }
    }

    /// Has the absolute deadline passed?  Only `deadline` is consulted —
    /// call [`start`](Self::start) first to account for a `time_limit`.
    pub fn deadline_passed(&self) -> bool {
        deadline_passed(self.deadline)
    }

    /// Which limit has run out after `spent` steps, if any: a cancelled
    /// token is reported before the deadline, the deadline before the step
    /// cap.  The work is not known here; [`run`](Self::run) counts it.
    pub fn exhausted(&self, spent: usize) -> Option<BudgetHit> {
        if self.cancel.as_ref().is_some_and(CancelToken::is_cancelled) {
            return Some(BudgetHit::Cancelled);
        }
        if self.deadline_passed() {
            return Some(BudgetHit::Deadline);
        }
        if self.max_pivots.is_some_and(|cap| spent >= cap) {
            return Some(BudgetHit::MaxPivots);
        }
        None
    }
}

/// Stops the calls that run under a [`Budget`] holding it
/// ([`Budget::with_cancel`]), from any thread.
///
/// A clone is the same token: keep one and give the other to the budget.
/// Cancelling is final — a token does not become fresh again, so use a new
/// one for the next computation.  It takes no lock and never waits for the
/// computation, which returns at its next checkpoint (see
/// [which calls stop](Budget#which-calls-stop)).
///
/// Two tokens are equal if cancelling one cancels the other.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::{Budget, BudgetHit, CancelToken};
///
/// let token = CancelToken::new();
/// let worker = {
///     let budget = Budget::unlimited().with_cancel(&token);
///     std::thread::spawn(move || {
///         let ctx = Context::new();
///         let x = ctx.symbol("x");
///         // Works until it is told to stop.
///         budget.run(|| while !x.sin().integrate(&x).has_unevaluated() {}).hit()
///     })
/// };
/// token.cancel();
/// assert_eq!(worker.join().unwrap(), Some(BudgetHit::Cancelled));
/// ```
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    /// A token that is not cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the calls under every budget that holds this token, now and
    /// later.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Has [`cancel`](Self::cancel) been called on this token or a clone?
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

impl PartialEq for CancelToken {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.cancelled, &other.cancelled)
    }
}

impl Eq for CancelToken {}

/// What [`Budget::run`] returns: the value of the block, and the limit that
/// ran out, if one did.
///
/// With a limit hit, the value is what the calls returned all the same.
/// Each of them kept its own contract: an unevaluated form, an `Err`, or a
/// complete result if the call did not stop.  It is never a wrong or a
/// half-finished value, but it may be less than an unlimited run gives.
#[derive(Clone, Debug)]
#[must_use = "the value may be cut short by the budget: ask `hit()` or use `into_result()`"]
pub struct Budgeted<T> {
    value: T,
    hit: Option<BudgetHit>,
}

impl<T> Budgeted<T> {
    /// The limit that had run out when the block ended — the first one, if
    /// several had — or `None` if everything ran within the budget.
    pub const fn hit(&self) -> Option<BudgetHit> {
        self.hit
    }

    /// The value of the block, whether or not a limit was hit.
    pub fn into_value(self) -> T {
        self.value
    }

    /// The value of the block, or an error if a limit was hit.
    ///
    /// # Errors
    ///
    /// [`SymplexError::BudgetExhausted`] of kind [`BudgetKind::Work`] when
    /// the work was spent; [`SymplexError::ComputationFailed`] when the
    /// deadline passed or the token was cancelled ([`hit`](Self::hit) tells
    /// the two apart).
    pub fn into_result(self) -> Result<T, SymplexError> {
        match self.hit {
            None => Ok(self.value),
            Some(hit) => Err(hit.refusal("Budget::run")),
        }
    }
}

/// Which limit of a [`Budget`] ran out.
///
/// `#[non_exhaustive]`: match with a `_` arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BudgetHit {
    /// The deadline (or time limit) passed.
    Deadline,
    /// The pivot / step cap was reached.
    MaxPivots,
    /// The allowance of [`work`](Budget::work) was spent.
    Work,
    /// The [`CancelToken`] was cancelled.
    Cancelled,
}

impl BudgetHit {
    /// The error of `operation`, stopped by this limit of the caller's
    /// budget.
    pub(crate) fn refusal(self, operation: &'static str) -> SymplexError {
        let reason = match self {
            BudgetHit::Work => {
                return SymplexError::BudgetExhausted {
                    operation,
                    kind: BudgetKind::Work,
                };
            }
            BudgetHit::Deadline => "the deadline of the caller's budget passed",
            BudgetHit::MaxPivots => "the step cap of the caller's budget was reached",
            BudgetHit::Cancelled => "it was cancelled",
        };
        SymplexError::computation_failed(operation, reason)
    }
}

impl fmt::Display for BudgetHit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BudgetHit::Deadline => "deadline",
            BudgetHit::MaxPivots => "max_pivots",
            BudgetHit::Work => "work",
            BudgetHit::Cancelled => "cancelled",
        })
    }
}

/// What a deterministic work budget counts, and so which one ran out
/// ([`SymplexError::BudgetExhausted`]).
/// Every kind is measured in work done — nodes built, evaluations made —
/// never in time, so the outcome does not depend on the machine or on the
/// history of the context.
///
/// `#[non_exhaustive]`: match with a `_` arm.
///
/// ```
/// use symplex::BudgetKind;
///
/// assert_eq!(BudgetKind::QuadratureEvaluations.to_string(), "quadrature evaluations");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BudgetKind {
    /// Expression nodes built (interns attempted) by one expansion of the
    /// series engine's last resort for limits.
    SeriesExpansion,
    /// Expression nodes built (interns attempted) by one top-level
    /// `integrate`.
    Integration,
    /// Integrand evaluations of one numerical quadrature.
    QuadratureEvaluations,
    /// Steps of one top-level limit by the Gruntz algorithm: one per
    /// recursive step (`mrv`, `limitinf`, `compare`, …), more for a series
    /// expansion, in proportion to the size of what it expands.
    LimitSteps,
    /// Calls of the integrator's dispatch in one top-level `integrate`
    /// (every sub-integral a strategy asks for is one).
    IntegrationSteps,
    /// Work of one parametric rational integration: its field operations
    /// in `ℚ(parameters)`, and the cost bounds of the multivariate gcds
    /// that normalise them.
    ParametricRational,
    /// Work of one Gröbner basis computation (Buchberger's algorithm):
    /// the term operations of its polynomial divisions, weighted by the
    /// size of the coefficients, and the critical pairs it examines.
    GroebnerBasis,
    /// The work allowed by the caller ([`Budget::work`]): expression nodes
    /// asked for.  Every other kind is a limit the library sets itself.
    Work,
}

impl BudgetKind {
    /// Why the computation stopped, as the error message says it (the
    /// quadrature's text is the one it had before the variant existed).
    pub(crate) const fn reason(self) -> &'static str {
        match self {
            BudgetKind::SeriesExpansion => "the series expansion exceeded its work budget",
            BudgetKind::Integration => "the integration exceeded its work budget",
            BudgetKind::QuadratureEvaluations => {
                "quadrature of the definite integral did not converge: the evaluation budget was \
                 exhausted"
            }
            BudgetKind::LimitSteps => {
                "work budget exhausted (expression too complex for the limit engine)"
            }
            BudgetKind::IntegrationSteps => "the integration exceeded its step budget",
            BudgetKind::ParametricRational => {
                "the parametric rational integration exceeded its work budget"
            }
            BudgetKind::GroebnerBasis => "the Gröbner basis computation exceeded its work budget",
            BudgetKind::Work => "the work allowed by the caller's budget was spent",
        }
    }
}

impl fmt::Display for BudgetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BudgetKind::SeriesExpansion => "series expansion",
            BudgetKind::Integration => "integration",
            BudgetKind::QuadratureEvaluations => "quadrature evaluations",
            BudgetKind::LimitSteps => "limit steps",
            BudgetKind::IntegrationSteps => "integration steps",
            BudgetKind::ParametricRational => "parametric rational integration",
            BudgetKind::GroebnerBasis => "Gröbner basis",
            BudgetKind::Work => "work",
        })
    }
}

/// A deterministic budget charged explicitly: `spent` of `cap` units of
/// `kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Work {
    spent: u64,
    cap: u64,
    kind: BudgetKind,
}

impl Work {
    /// Nothing spent of `cap` units of `kind`.
    pub(crate) const fn new(kind: BudgetKind, cap: u64) -> Self {
        Work {
            spent: 0,
            cap,
            kind,
        }
    }

    /// The units spent so far.
    pub(crate) const fn spent(&self) -> u64 {
        self.spent
    }

    /// The units the budget started with.
    pub(crate) const fn cap(&self) -> u64 {
        self.cap
    }

    /// The units left.
    pub(crate) const fn left(&self) -> u64 {
        self.cap.saturating_sub(self.spent)
    }

    /// Charge `units` for `operation`: the [`BudgetExhausted`]
    /// error, with nothing charged, when fewer are left.
    ///
    /// [`BudgetExhausted`]: crate::errors::SymplexError::BudgetExhausted
    pub(crate) fn charge(
        &mut self,
        units: u64,
        operation: &'static str,
    ) -> Result<(), SymplexError> {
        if units > self.left() {
            return Err(SymplexError::BudgetExhausted {
                operation,
                kind: self.kind,
            });
        }
        self.spent += units;
        Ok(())
    }
}

/// A bound on the nodes built in `arena` while the scope lives, counted
/// as interns attempted (see the [module docs](self)): the tighter of
/// `cap` and what an enclosing scope of the same kind has left.  The
/// scope holds the arena and dereferences to it; dropping it — also when
/// a panic unwinds — closes it.
pub(crate) struct WorkScope<'a> {
    arena: &'a mut Arena,
}

impl<'a> WorkScope<'a> {
    /// Open a scope of `kind` allowing `cap` more interns in `arena`.
    pub(crate) fn enter(arena: &'a mut Arena, kind: BudgetKind, cap: u64) -> Self {
        arena.open_work_scope(kind, cap);
        WorkScope { arena }
    }
}

impl std::ops::Deref for WorkScope<'_> {
    type Target = Arena;
    fn deref(&self) -> &Arena {
        self.arena
    }
}

impl std::ops::DerefMut for WorkScope<'_> {
    fn deref_mut(&mut self) -> &mut Arena {
        self.arena
    }
}

impl Drop for WorkScope<'_> {
    fn drop(&mut self) {
        self.arena.close_work_scope();
    }
}

/// Units between two looks at the clock and the token.  A unit costs
/// between 0.1 and a few µs, so a limit is seen within some milliseconds of
/// work that builds nodes, and the clock read (some 25 ns) does not show.
const CHECK_EVERY: u64 = 1024;

/// A budget in force on a thread.
struct InForce {
    /// The count of the thread beyond which the work is spent (`u64::MAX`:
    /// no cap).
    work_end: u64,
    deadline: Option<Instant>,
    cancel: Option<CancelToken>,
    /// The limit found spent at a checkpoint, here or further out; sticky.
    hit: Option<BudgetHit>,
}

/// The budgets in force on a thread, outermost first, and its count of work.
struct Meter {
    /// Units counted up to the last [`settle`](Self::settle).
    spent: u64,
    /// What [`FUSE`] held then.
    armed: u64,
    budgets: Vec<InForce>,
}

thread_local! {
    /// Units that pass before the next checkpoint.  Without a budget in
    /// force it starts at `u64::MAX`, which no computation counts down.
    static FUSE: Cell<u64> = const { Cell::new(u64::MAX) };
    /// Is a budget in force?
    static IN_FORCE: Cell<bool> = const { Cell::new(false) };
    /// The hit of the innermost budget in force.
    static STOP: Cell<Option<BudgetHit>> = const { Cell::new(None) };
    static METER: RefCell<Meter> = const {
        RefCell::new(Meter { spent: 0, armed: u64::MAX, budgets: Vec::new() })
    };
}

/// Is a budget in force on this thread?
#[inline]
pub(crate) fn in_force() -> bool {
    IN_FORCE.with(Cell::get)
}

/// Counts one unit of work on this thread.
#[inline]
pub(crate) fn tick() {
    charge(1);
}

/// Counts `units` of work on this thread: a loop that builds no nodes
/// charges about one unit per microsecond, from the sizes it works on
/// (terms, bits), never from a clock.
#[inline]
pub(crate) fn charge(units: u64) {
    FUSE.with(|fuse| match fuse.get().checked_sub(units) {
        Some(left) => fuse.set(left),
        None => checkpoint(units),
    });
}

/// The fuse has burnt down: count the units that found it so, and look.
#[cold]
#[inline(never)]
fn checkpoint(units: u64) {
    let looked = Meter::with(|m| {
        m.settle();
        m.spent = m.spent.saturating_add(units);
        m.look();
        m.arm();
    });
    if looked.is_none() {
        // The thread is ending and its meter is gone.
        FUSE.with(|fuse| fuse.set(u64::MAX));
    }
}

/// The limit of the caller's budget that has run out on this thread: an
/// engine that sees one takes its refusal, and remembers nothing.
pub(crate) fn stop() -> Option<BudgetHit> {
    STOP.with(Cell::get)
}

/// What a stop may do to the numeric code that runs now (see
/// [`numeric`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standing {
    /// Nothing: no numeric call of the user is around it.  An evaluation runs
    /// to its end; a numeric call that begins here can be stopped.
    Free,
    /// Nothing, and a numeric call that begins here runs to its end too:
    /// library code decides something by its value ([`aside`]).
    Aside,
    /// A numeric call of the user is around it and will drop its result
    /// after a stop.  The loops of the call itself stop ([`check_call`]); an
    /// evaluation asked for by symbolic code (a zero test, a sign) does not,
    /// because its reader takes an error for an answer.
    Gated,
    /// The evaluator works for that call: it stops ([`check`]).
    Evaluating,
}

impl Standing {
    /// Is a numeric call around it that drops its result after a stop?
    const fn in_call(self) -> bool {
        matches!(self, Standing::Gated | Standing::Evaluating)
    }
}

thread_local! {
    static STANDING: Cell<Standing> = const { Cell::new(Standing::Free) };
}

/// Restores the standing it replaced, also when a panic unwinds.
struct StandingGuard(Standing);

impl StandingGuard {
    #[inline]
    fn set(standing: Standing) -> Self {
        StandingGuard(STANDING.with(|s| s.replace(standing)))
    }
}

impl Drop for StandingGuard {
    #[inline]
    fn drop(&mut self) {
        STANDING.with(|s| s.set(self.0));
    }
}

/// Runs `f`, the body of a numeric call of the user (`eval_f64`,
/// `quantile_f64`, …) with an error to refuse by: the one way a stop reaches
/// numeric code.  A result found when a limit of the budget had run out by
/// the end is dropped for the refusal, whatever it is — so no step inside
/// needs to know whether an error it turned into a verdict, a `NaN` or
/// another route was a stop.
///
/// Library code that asks for a number to *decide* something puts the call
/// [`aside`]: a stop is then no answer it could misread.
pub(crate) fn numeric<T>(
    operation: &'static str,
    f: impl FnOnce() -> Result<T, SymplexError>,
) -> Result<T, SymplexError> {
    if !in_force() || STANDING.with(Cell::get) == Standing::Aside {
        return f();
    }
    if let Some(hit) = stop() {
        return Err(hit.refusal(operation));
    }
    let result = {
        let _gated = StandingGuard::set(Standing::Gated);
        f()
    };
    match stop() {
        Some(hit) => Err(hit.refusal(operation)),
        None => result,
    }
}

/// Runs the evaluator (`f`) so that it stops, if a numeric call of the user
/// asked for the value ([`numeric`]).
#[inline]
pub(crate) fn evaluating<T>(f: impl FnOnce() -> T) -> T {
    let _evaluating = (STANDING.with(Cell::get) == Standing::Gated)
        .then(|| StandingGuard::set(Standing::Evaluating));
    f()
}

/// Runs symbolic code (`f`) that the evaluator calls: its zero and sign
/// tests evaluate to their end.  Below an evaluation that a stop ends, a
/// search in a private arena may end too (`Arena::stopped_by_caller`), and
/// what comes of it is dropped with the rest.  Below any other evaluation
/// (one that a zero test asked for, inside a numeric call or not) nothing is
/// cut short: its reader decides by it.
#[inline]
pub(crate) fn symbolic<T>(f: impl FnOnce() -> T) -> T {
    let _standing = StandingGuard::set(match STANDING.with(Cell::get) {
        Standing::Evaluating => Standing::Gated,
        Standing::Gated | Standing::Free | Standing::Aside => Standing::Aside,
    });
    f()
}

/// Runs `f` to its end whatever is around it: a number that library code
/// decides something by, an answer kept beyond the call.
#[inline]
pub(crate) fn aside<T>(f: impl FnOnce() -> T) -> T {
    let _aside = StandingGuard::set(Standing::Aside);
    f()
}

/// Runs `f`, a numeric call by whose value library code decides something, in
/// code that numeric and symbolic calls share: inside a numeric call of the
/// user it stops like any other (the call drops what was decided), and
/// otherwise it runs to its end, as [`aside`].
#[inline]
pub(crate) fn deciding<T>(f: impl FnOnce() -> T) -> T {
    let _aside =
        (STANDING.with(Cell::get) == Standing::Free).then(|| StandingGuard::set(Standing::Aside));
    f()
}

/// Runs a function of the user's that a numeric call evaluates: what it does
/// with an error is not known here, so it stands as if called alone.
#[inline]
pub(crate) fn of_user<T>(f: impl FnOnce() -> T) -> T {
    let _free = StandingGuard::set(Standing::Free);
    f()
}

/// Charges `units` and refuses `operation` when a limit has run out and the
/// evaluator works for a numeric call of the user; anywhere else it only
/// counts.
#[inline]
pub(crate) fn check(units: u64, operation: &'static str) -> Result<(), SymplexError> {
    charge(units);
    refuse_if(operation, |standing| standing == Standing::Evaluating)
}

/// [`check`] for the loops of a numeric call itself (a search for a quantile
/// or a root), which ask the evaluator for one value after another.
#[inline]
pub(crate) fn check_call(units: u64, operation: &'static str) -> Result<(), SymplexError> {
    charge(units);
    refuse_if(operation, Standing::in_call)
}

#[inline]
fn refuse_if(
    operation: &'static str,
    stops: impl FnOnce(Standing) -> bool,
) -> Result<(), SymplexError> {
    match stop() {
        Some(hit) if stops(STANDING.with(Cell::get)) => Err(hit.refusal(operation)),
        _ => Ok(()),
    }
}

/// Has a stop reached the numeric call around this code?  What was computed
/// since may be cut short: it is not remembered beyond the call.
#[inline]
pub(crate) fn cut_short() -> bool {
    stop().is_some() && STANDING.with(Cell::get).in_call()
}

impl Meter {
    /// Runs `f` on this thread's meter; `None` when the thread is ending and
    /// the meter has been dropped.  No caller's code runs inside, so the
    /// borrow never fails.
    fn with<R>(f: impl FnOnce(&mut Meter) -> R) -> Option<R> {
        METER
            .try_with(|m| m.try_borrow_mut().ok().map(|mut m| f(&mut m)))
            .ok()
            .flatten()
    }

    /// Adds the units counted since the last time.
    fn settle(&mut self) {
        let left = FUSE.with(Cell::get);
        self.spent = self.spent.saturating_add(self.armed.saturating_sub(left));
        self.armed = left;
    }

    /// Compares every budget with its limits.
    fn look(&mut self) {
        let mut now = None;
        let mut hit = None;
        for b in &mut self.budgets {
            if b.hit.is_none() {
                b.hit = if hit.is_some() {
                    hit
                } else if b.cancel.as_ref().is_some_and(CancelToken::is_cancelled) {
                    Some(BudgetHit::Cancelled)
                } else if b
                    .deadline
                    .is_some_and(|d| *now.get_or_insert_with(Instant::now) >= d)
                {
                    Some(BudgetHit::Deadline)
                } else if self.spent > b.work_end {
                    Some(BudgetHit::Work)
                } else {
                    None
                };
            }
            hit = b.hit;
        }
        STOP.with(|s| s.set(hit));
    }

    /// Sets the fuse to the next checkpoint that can find something new.
    fn arm(&mut self) {
        let mut units = u64::MAX;
        for b in self.budgets.iter().filter(|b| b.hit.is_none()) {
            units = units.min(b.work_end.saturating_sub(self.spent));
            if b.cancel.is_some() || b.deadline.is_some() {
                units = units.min(CHECK_EVERY - 1);
            }
        }
        self.armed = units;
        FUSE.with(|fuse| fuse.set(units));
    }
}

/// Keeps a budget in force on this thread until it is dropped, also when a
/// panic unwinds.
pub(crate) struct CallScope {
    /// The budgets further out.
    depth: usize,
    /// The meter is the thread's: not `Send`.
    _thread: PhantomData<*const ()>,
}

impl CallScope {
    /// Puts `budget` in force; its time limit starts now.
    fn open(budget: &Budget) -> Self {
        let deadline = budget.deadline_from_now();
        let depth = Meter::with(|m| {
            m.settle();
            let depth = m.budgets.len();
            m.budgets.push(InForce {
                work_end: budget
                    .work
                    .map_or(u64::MAX, |units| m.spent.saturating_add(units)),
                deadline,
                cancel: budget.cancel.clone(),
                hit: None,
            });
            IN_FORCE.with(|f| f.set(true));
            m.look();
            m.arm();
            depth
        });
        CallScope {
            depth: depth.unwrap_or(usize::MAX),
            _thread: PhantomData,
        }
    }

    /// Starts a call under the default budget of its context, if it has one
    /// and the thread has no budget in force: a call inside another, or
    /// inside [`Budget::run`], draws from the budget it finds.
    #[inline]
    pub(crate) fn enter(default: Option<&Budget>) -> Option<Self> {
        default.filter(|_| !in_force()).map(Self::open)
    }

    /// Ends the scope: the limit that has run out by now, if any.
    fn finish(self) -> Option<BudgetHit> {
        Meter::with(|m| {
            m.settle();
            m.look();
            m.budgets.get(self.depth).and_then(|b| b.hit)
        })
        .flatten()
    }
}

impl Drop for CallScope {
    fn drop(&mut self) {
        Meter::with(|m| {
            m.settle();
            m.budgets.truncate(self.depth);
            IN_FORCE.with(|f| f.set(!m.budgets.is_empty()));
            STOP.with(|s| s.set(m.budgets.last().and_then(|b| b.hit)));
            m.arm();
        });
    }
}

/// The deadline of a call starting now under an absolute `deadline`
/// and/or a relative `time_limit`: the earlier of the two (a limit too
/// large to represent as an instant is no limit).  The one rule every
/// budgeted option set follows.
pub fn deadline_from(deadline: Option<Instant>, time_limit: Option<Duration>) -> Option<Instant> {
    let from_limit = time_limit.and_then(|t| Instant::now().checked_add(t));
    match (deadline, from_limit) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Has `deadline` passed?  (`None` never passes.)
pub fn deadline_passed(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builders_and_defaults() {
        assert!(Budget::default().is_unlimited());
        assert_eq!(Budget::default(), Budget::unlimited());
        let b = Budget::max_pivots(3).with_time_limit(Duration::from_secs(1));
        assert_eq!(b.max_pivots, Some(3));
        assert_eq!(b.time_limit, Some(Duration::from_secs(1)));
        assert!(b.deadline.is_none() && !b.is_unlimited());
        assert_eq!(Budget::max_pivots(3), Budget::default().with_max_steps(3));
    }

    #[test]
    fn deadlines() {
        let past = Instant::now() - Duration::from_secs(1);
        assert!(Budget::deadline(past).deadline_passed());
        assert_eq!(
            Budget::deadline(past).exhausted(0),
            Some(BudgetHit::Deadline)
        );
        assert!(!Budget::default().deadline_passed());
        assert!(Budget::within(Duration::ZERO).deadline_passed());
        // A relative limit is not a deadline until the call starts.
        let b = Budget::time_limit(Duration::ZERO);
        assert!(!b.deadline_passed());
        let started = b.start();
        assert!(started.time_limit.is_none() && started.deadline_passed());
        // The earlier of the two wins.
        let far = Instant::now() + Duration::from_secs(3600);
        let d = deadline_from(Some(far), Some(Duration::ZERO)).expect("some deadline");
        assert!(d < far);
        assert_eq!(deadline_from(Some(far), None), Some(far));
        assert!(deadline_from(None, None).is_none());
        assert!(!deadline_passed(None));
        // An unrepresentable limit is no limit.
        assert!(deadline_from(None, Some(Duration::MAX)).is_none());
    }

    #[test]
    fn work_charges_until_the_cap() {
        let mut w = Work::new(BudgetKind::QuadratureEvaluations, 3);
        assert_eq!((w.spent(), w.left(), w.cap()), (0, 3, 3));
        assert!(w.charge(2, "evalf").is_ok());
        // Not enough left: nothing is charged.
        let err = w.charge(2, "evalf").unwrap_err();
        assert!(matches!(
            err,
            SymplexError::BudgetExhausted {
                operation: "evalf",
                kind: BudgetKind::QuadratureEvaluations
            }
        ));
        assert_eq!(w.left(), 1);
        assert!(w.charge(1, "evalf").is_ok());
        assert!(w.charge(1, "evalf").is_err());
    }

    /// A scope counts interns attempted — found nodes too — so a warm
    /// arena spends exactly what a fresh one does; scopes of one kind nest
    /// with the tighter end, other kinds are independent.
    #[test]
    fn work_scopes_count_interns_and_nest() {
        let mut arena = Arena::new();
        let x = arena.symbol("x");
        let two = arena.int(2);
        let warm = arena.pow(x, two);
        assert!(!arena.work_exhausted(BudgetKind::SeriesExpansion));
        {
            let mut outer = WorkScope::enter(&mut arena, BudgetKind::SeriesExpansion, 3);
            let mut steps = 0;
            while !outer.work_exhausted(BudgetKind::SeriesExpansion) {
                // Already present: hash-consing finds it, the scope still pays.
                assert_eq!(outer.pow(x, two), warm);
                steps += 1;
            }
            assert!((1..=4).contains(&steps), "{steps}");
            {
                let mut inner = WorkScope::enter(&mut outer, BudgetKind::Integration, 100);
                assert!(inner.work_exhausted(BudgetKind::SeriesExpansion));
                assert!(!inner.work_exhausted(BudgetKind::Integration));
                let mut same = WorkScope::enter(&mut inner, BudgetKind::SeriesExpansion, 100);
                // The enclosing scope of the kind has nothing left.
                assert!(same.work_exhausted(BudgetKind::SeriesExpansion));
                same.pow(x, two);
            }
            assert!(!outer.work_exhausted(BudgetKind::Integration));
        }
        assert!(!arena.work_exhausted(BudgetKind::SeriesExpansion));
    }

    /// A private arena counts on the thread's meter but does not stop: what
    /// is sought there is remembered beyond the call.  The arena of a
    /// context stops, and only for an integration.
    #[test]
    fn only_the_arena_of_a_context_heeds_a_stop() {
        let mut private = Arena::new();
        let mut shared = Arena::new();
        shared.enter_context();
        let run = Budget::work(1).run(|| {
            private.symbol("x");
            assert_eq!(stop(), None);
            private.symbol("x");
            assert_eq!(stop(), Some(BudgetHit::Work));
            [
                private.work_exhausted(BudgetKind::Integration),
                shared.work_exhausted(BudgetKind::Integration),
                shared.work_exhausted(BudgetKind::SeriesExpansion),
            ]
        });
        assert_eq!(run.hit(), Some(BudgetHit::Work));
        assert_eq!(run.into_value(), [false, true, false]);
        assert!(!shared.work_exhausted(BudgetKind::Integration));
    }

    /// A token is seen within `CHECK_EVERY` units, and a thread without a
    /// budget has no stop and no checkpoint ahead.
    #[test]
    fn a_token_is_seen_at_the_next_checkpoint() {
        let mut arena = Arena::new();
        let token = CancelToken::new();
        let budget = Budget::unlimited().with_cancel(&token);
        let units = budget
            .run(|| {
                arena.symbol("x");
                token.cancel();
                let mut units = 0;
                while stop().is_none() {
                    arena.symbol("x");
                    units += 1;
                }
                units
            })
            .into_value();
        assert!((1..=CHECK_EVERY).contains(&units), "{units}");
        assert!(stop().is_none() && !in_force());
        let left = FUSE.with(Cell::get);
        assert!(left > u64::MAX / 2, "{left}");
    }

    /// Which code a stop ends: the evaluator only for a numeric call, the
    /// loops of the call itself, never what library code decides by; and the
    /// call drops its result whatever became of the refusal inside.
    #[test]
    fn a_stop_reaches_numeric_code_inside_a_numeric_call_only() {
        let asked = || {
            (
                check(0, "t").is_err(),
                check_call(0, "t").is_err(),
                cut_short(),
            )
        };
        let refused = |r: Result<i32, SymplexError>| {
            matches!(
                r,
                Err(SymplexError::BudgetExhausted {
                    kind: BudgetKind::Work,
                    operation: "call",
                })
            )
        };
        assert_eq!(asked(), (false, false, false));
        assert_eq!(
            numeric("call", || Ok(asked())).ok(),
            Some((false, false, false))
        );
        let run = Budget::work(10).run(|| {
            assert_eq!(numeric("call", || Ok(1)).ok(), Some(1));
            // The stop comes inside the call, which hides it.
            let hidden = numeric("call", || {
                charge(11);
                assert_eq!(asked(), (false, true, true), "the call");
                assert_eq!(evaluating(asked), (true, true, true), "its evaluation");
                assert_eq!(
                    evaluating(|| symbolic(asked)),
                    (false, true, true),
                    "symbolic code below the evaluator"
                );
                assert_eq!(
                    symbolic(asked),
                    (false, false, false),
                    "symbolic code below the evaluation of a zero test"
                );
                assert_eq!(aside(asked), (false, false, false), "a decision");
                assert_eq!(aside(|| evaluating(asked)), (false, false, false));
                assert_eq!(aside(|| numeric("inner", || Ok(3))).ok(), Some(3));
                assert_eq!(deciding(|| evaluating(asked)), (true, true, true));
                assert_eq!(of_user(asked), (false, false, false), "the user's function");
                assert_eq!(asked(), (false, true, true), "each guard restores");
                Ok(2)
            });
            assert!(refused(hidden));
            // Afterwards: no call begins, and nothing else is stopped.
            assert!(refused(numeric("call", || Ok(4))));
            assert_eq!(asked(), (false, false, false));
            assert_eq!(evaluating(asked), (false, false, false));
            assert_eq!(deciding(|| numeric("call", || Ok(5))).ok(), Some(5));
        });
        assert_eq!(run.hit(), Some(BudgetHit::Work));
        assert_eq!(numeric("call", || Ok(6)).ok(), Some(6));
    }

    /// A charge of many units is seen at once, and the standing is restored
    /// when a panic unwinds.
    #[test]
    fn charges_and_panics() {
        let run = Budget::work(5).run(|| {
            charge(5);
            assert_eq!(stop(), None);
            charge(u64::MAX);
            assert_eq!(stop(), Some(BudgetHit::Work));
        });
        assert_eq!(run.hit(), Some(BudgetHit::Work));
        let panicked = Budget::work(5).run(|| {
            std::panic::catch_unwind(|| numeric::<()>("call", || panic!("inside"))).is_err()
        });
        assert!(panicked.into_value());
        assert_eq!(STANDING.with(Cell::get), Standing::Free);
    }

    #[test]
    fn step_cap() {
        let b = Budget::max_pivots(2);
        assert_eq!(b.exhausted(0), None);
        assert_eq!(b.exhausted(1), None);
        assert_eq!(b.exhausted(2), Some(BudgetHit::MaxPivots));
        assert_eq!(BudgetHit::MaxPivots.to_string(), "max_pivots");
        assert_eq!(BudgetHit::Deadline.to_string(), "deadline");
    }
}
