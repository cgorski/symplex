//! The [`Context`] is the user-facing entry point for symplex.
//!
//! It owns an expression arena and an assumption cache, wrapped in a
//! single [`RwLock`] for thread-safe access. Expressions ([`Ex`](crate::api::expr::Ex))
//! store a reference-counted handle to this inner state, so operators
//! and queries work without any special scoping.
//!
//! # Locking architecture
//!
//! ```text
//! Arc<ContextLock>  (an RwLock<ContextInner>, and the default budget)
//!   ├── arena: Arena                       (protected by outer RwLock)
//!   └── assumptions: Mutex<AssumptionCache> (interior lock for cache)
//! ```
//!
//! - **Display / structural checks:** acquire outer `read()` — concurrent.
//! - **Expression construction:** acquire outer `write()` — exclusive.
//! - **Assumption queries:** acquire outer `read()` + inner `assumptions.lock()`
//!   — concurrent arena reads, serialized cache writes.
//!
//! Lock ordering is inherent in the nesting: outer first, inner second, so
//! the library's own code cannot deadlock on these two locks.  The outer
//! lock is not re-entrant: a closure given to
//! [`Context::with_arena_mut`] that uses an `Ex` or a `Context` of the
//! same context deadlocks (see the warning there).

use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::base::arena::Arena;
use crate::base::assumptions::{Assumption, AssumptionCache, Props};
use crate::base::budget::{Budget, CallScope, in_force};
use crate::base::config::EvalConfig;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;
use crate::base::node::{CtxId, ExprId};
use crate::base::symbol::{Declaration, Measure};

/// Global counter for unique context IDs.
static NEXT_CTX_ID: AtomicU32 = AtomicU32::new(0);

/// The operation an error of a declaration names.
const DECLARATION: &str = "symbol declaration";

/// The shared inner state of a [`Context`].
///
/// Protected by a single [`RwLock`].  The [`AssumptionCache`] has its own
/// interior [`Mutex`] so that assumption queries (which mutate the cache)
/// can proceed under a shared read lock on the arena.
pub(crate) struct ContextInner {
    /// The expression arena — nodes, numbers, sort keys, symbols.
    pub(crate) arena: Arena,
    /// Cached assumption computations.  Interior `Mutex` because
    /// queries need `&mut` access for caching, but only need `&Arena`
    /// (shared read) for the actual computation.
    pub(crate) assumptions: Mutex<AssumptionCache>,
}

impl ContextInner {
    /// The facts declared on the symbol `name`; none for a name that is new.
    fn declared_facts(&self, name: &str) -> crate::base::assumptions::Assumptions {
        self.arena
            .symbols
            .get(name)
            .map(|sid| self.arena.symbol_assumptions(sid))
            .unwrap_or_default()
    }

    /// The dimension the symbol `name` was declared with, if it was.
    pub(crate) fn declared_dimension(&self, name: &str) -> Option<DimValue> {
        let symbols = &self.arena.symbols;
        symbols.get(name).and_then(|sid| symbols.dimension(sid))
    }

    /// [`declare_measured`](Self::declare_measured) with a dimension of no
    /// named kind.
    pub(crate) fn declare_with_dimension(
        &mut self,
        name: &str,
        facts: &[Assumption],
        dimension: Option<DimValue>,
    ) -> Result<ExprId, SymplexError> {
        self.declare_measured(name, facts, dimension.map(Measure::from))
    }

    /// Declare the symbol `name` with `facts` and, if given, what it
    /// measures: a physical dimension, and its kind if that has a name.  The
    /// rule for all is that a second declaration only adds: a symbol without
    /// a dimension, or without a kind, takes one (what was built with it
    /// stays true), the same again changes nothing, and a declaration without
    /// one leaves what is known alone.
    ///
    /// # Errors
    ///
    /// [`SymplexError::ContradictoryAssumptions`] if the facts contradict each
    /// other or those known, [`SymplexError::InvalidArgument`] for another
    /// dimension than the known one, another named kind of the same dimension
    /// ([`Measure::conflict`]) or an empty name.  Nothing is declared then,
    /// neither facts nor dimension nor kind.
    pub(crate) fn declare_measured(
        &mut self,
        name: &str,
        facts: &[Assumption],
        measure: Option<Measure>,
    ) -> Result<ExprId, SymplexError> {
        if name.is_empty() {
            return Err(SymplexError::invalid_argument(
                DECLARATION,
                "symbol name cannot be empty",
            ));
        }
        let joined = self.check_declaration(name, facts, measure.as_ref())?;
        let id = self.declare(name, joined);
        self.add_measure(name, measure.as_ref());
        Ok(id)
    }

    /// [`declare_measured`](Self::declare_measured) for symbols of
    /// different names, all or none: each is checked before the first is
    /// stored.
    pub(crate) fn declare_all(&mut self, declarations: &[Declaration]) -> Result<(), SymplexError> {
        let joined = declarations
            .iter()
            .map(|d| self.check_declaration(&d.name, &d.facts, d.measure.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut stored = Vec::with_capacity(joined.len());
        for (d, facts) in declarations.iter().zip(joined) {
            stored.push((self.declare_in_arena(&d.name, facts), facts));
            self.add_measure(&d.name, d.measure.as_ref());
        }
        self.assumptions.lock().set_all_symbol_assumptions(stored);
        Ok(())
    }

    /// What the symbol `name` knows once `facts` are declared on it, if they
    /// and `measure` can be.
    fn check_declaration(
        &self,
        name: &str,
        facts: &[Assumption],
        measure: Option<&Measure>,
    ) -> Result<crate::base::assumptions::Assumptions, SymplexError> {
        let symbols = &self.arena.symbols;
        if let Some(new) = measure
            && let Some(known) = symbols.get(name).and_then(|sid| symbols.measure(sid))
            && let Some(conflict) = known.conflict(new)
        {
            return Err(SymplexError::invalid_argument(
                DECLARATION,
                format!("`{name}` is already declared as {conflict}"),
            ));
        }
        crate::base::assumptions::Assumptions::declare(name, self.declared_facts(name), facts)
    }

    /// Store a dimension and a kind that
    /// [`check_declaration`](Self::check_declaration) accepted.
    fn add_measure(&mut self, name: &str, measure: Option<&Measure>) {
        if let Some(measure) = measure {
            let symbol = self.arena.symbols.intern(name);
            self.arena.symbols.add_measure(symbol, measure);
        }
    }

    /// The expression of a JSON document: its declarations, all or none, and
    /// then its tree, whose canonical form may depend on them.
    fn build_document(
        &mut self,
        document: &crate::output::tree::Document,
    ) -> Result<ExprId, SymplexError> {
        self.declare_all(document.declarations.as_slice())?;
        Ok(crate::output::tree::tree_to_expr(
            &mut self.arena,
            &document.tree,
        ))
    }

    /// Store `facts` as the declaration of the symbol `name`: on the symbol
    /// table, and on the expression in the assumption cache.  `facts` is
    /// consistent and contains what [`declared_facts`](Self::declared_facts)
    /// says: a declaration only adds.
    pub(crate) fn declare(
        &mut self,
        name: &str,
        facts: crate::base::assumptions::Assumptions,
    ) -> ExprId {
        let id = self.declare_in_arena(name, facts);
        self.assumptions.lock().set_symbol_assumptions(id, facts);
        id
    }

    /// The part of [`declare`](Self::declare) in the arena; the caller tells
    /// the assumption cache.
    fn declare_in_arena(
        &mut self,
        name: &str,
        facts: crate::base::assumptions::Assumptions,
    ) -> ExprId {
        let symbol = self.arena.symbols.intern(name);
        let id = self
            .arena
            .intern(crate::base::node::ExprNode::Symbol(symbol));
        self.arena.set_symbol_assumptions(symbol, facts);
        id
    }
}

/// The lock around the state of a context, and the budget of the calls on it.
///
/// Taking the lock starts a call: the default budget comes into force on the
/// thread, unless one is in force already, and goes with the guard.
pub(crate) struct ContextLock(RwLock<Budgeting>);

/// What a [`ContextLock`] protects.
pub(crate) struct Budgeting {
    inner: ContextInner,
    /// The default budget of a call; `None` for no limit.
    budget: Option<Box<Budget>>,
}

/// A guard of a [`ContextLock`], and the budget it put in force.
pub(crate) struct ContextGuard<G> {
    state: G,
    _call: Option<CallScope>,
}

impl ContextLock {
    fn new(inner: ContextInner) -> Self {
        ContextLock(RwLock::new(Budgeting {
            inner,
            budget: None,
        }))
    }

    /// Acquire the shared lock.
    #[inline]
    pub(crate) fn read(&self) -> ContextGuard<RwLockReadGuard<'_, Budgeting>> {
        let state = self.0.read();
        let _call = CallScope::enter(state.budget.as_deref());
        ContextGuard { state, _call }
    }

    /// Acquire the exclusive lock.
    #[inline]
    pub(crate) fn write(&self) -> ContextGuard<RwLockWriteGuard<'_, Budgeting>> {
        let mut state = self.0.write();
        let _call = if state.budget.is_some() || in_force() {
            state.begin_metered()
        } else {
            None
        };
        ContextGuard { state, _call }
    }

    /// Starts a call that takes the lock more than once: until the scope is
    /// dropped its steps draw from one allowance of the default budget.
    pub(crate) fn enter(&self) -> Option<CallScope> {
        CallScope::enter(self.0.read().budget.as_deref())
    }
}

impl Budgeting {
    /// A call that may build nodes begins under a budget.
    #[cold]
    fn begin_metered(&mut self) -> Option<CallScope> {
        self.inner.arena.meter();
        CallScope::enter(self.budget.as_deref())
    }
}

impl<G: Deref<Target = Budgeting>> Deref for ContextGuard<G> {
    type Target = ContextInner;
    #[inline]
    fn deref(&self) -> &ContextInner {
        &self.state.inner
    }
}

impl<G: DerefMut<Target = Budgeting>> DerefMut for ContextGuard<G> {
    #[inline]
    fn deref_mut(&mut self) -> &mut ContextInner {
        &mut self.state.inner
    }
}

/// The user-facing entry point for symplex.
///
/// A `Context` owns an expression arena and an assumption cache.
/// It is cheaply cloneable — clones share the same underlying state.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let expr = &x + 1;
/// assert_eq!(format!("{expr}"), "x + 1");
/// ```
#[derive(Clone)]
pub struct Context {
    pub(crate) id: CtxId,
    pub(crate) inner: Arc<ContextLock>,
}

impl Context {
    /// Creates a new context with default configuration.
    pub fn new() -> Self {
        Self::with_config(EvalConfig::default())
    }

    /// Creates a new context with custom evaluation configuration.
    pub fn with_config(config: EvalConfig) -> Self {
        let id = CtxId(NEXT_CTX_ID.fetch_add(1, Ordering::Relaxed));
        let mut arena = Arena::with_config(config);
        arena.enter_context();
        Context {
            id,
            inner: Arc::new(ContextLock::new(ContextInner {
                arena,
                assumptions: Mutex::new(AssumptionCache::new()),
            })),
        }
    }

    /// Sets the budget of every later call on this context and its
    /// expressions.  [`Budget::unlimited`] takes it away.
    ///
    /// Each call gets the whole allowance: a
    /// [`time_limit`](Budget::time_limit) starts anew, the
    /// [`work`](Budget::work) is counted from zero.  (A
    /// [`deadline`](Budget::deadline) is one instant for all, and a
    /// cancelled [`CancelToken`](crate::CancelToken) stops every call.)
    /// Inside [`Budget::run`] the budget of the block holds instead.
    ///
    /// A call whose budget runs out gives the refusal it is documented to
    /// give: a plain form such as [`integrate`](crate::prelude::Expr::integrate)
    /// the unevaluated expression, its `try_` form an error.  Nothing of the
    /// short attempt is remembered.
    ///
    /// Two limits of this release: only numeric calls and symbolic
    /// integration stop (see [which calls stop](Budget#which-calls-stop));
    /// and a symbolic operation made of several steps on the context — the
    /// determinant of a symbolic matrix, for example — gets the allowance
    /// for each step, not for the whole.  [`Budget::run`] bounds the whole.
    ///
    /// The budget belongs to the context: every clone of it has the same
    /// one.  The call waits for a computation that is running on the context.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::{Budget, BudgetKind};
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let f = x.powi(2) * x.sin();
    ///
    /// ctx.set_budget(Budget::work(10));
    /// assert!(f.integrate(&x).has_unevaluated());
    /// assert!(matches!(
    ///     f.try_integrate(&x),
    ///     Err(SymplexError::BudgetExhausted { kind: BudgetKind::Work, .. })
    /// ));
    ///
    /// ctx.set_budget(Budget::unlimited());
    /// assert!(f.try_integrate(&x).is_ok());
    /// ```
    pub fn set_budget(&self, budget: Budget) {
        self.inner.0.write().budget = (!budget.is_unlimited()).then(|| Box::new(budget));
    }

    /// The budget of a call on this context ([`set_budget`](Self::set_budget)).
    pub fn budget(&self) -> Budget {
        self.inner
            .0
            .read()
            .budget
            .as_deref()
            .cloned()
            .unwrap_or_default()
    }

    /// Frees the numeric constants (`π`, `e`, `ln 2`, `ln 10`) that numeric
    /// evaluation keeps for the calling thread.
    ///
    /// `eval_f64`, `eval_decimal` and the other numeric evaluations keep
    /// these constants per thread, at the highest precision an evaluation
    /// on the thread has needed, so that the next evaluation does not
    /// compute them again: `π` to a million digits takes seconds the first
    /// time and a copy afterwards.  The memory is proportional to that
    /// precision — a few kilobytes at the default
    /// [`EvalConfig::max_evalf_precision`], 4 MB for each value kept after
    /// an evaluation to ten million digits — and is released when the
    /// thread ends, or by this call.  A program that evaluates once at a
    /// very high precision and then keeps running can call it afterwards.
    ///
    /// Results never depend on the cache: the constants are correctly
    /// rounded to the precision an evaluation asks for, whether they were
    /// kept or are computed anew.
    ///
    /// The cache belongs to the thread, not to a context, so this is an
    /// associated function: it affects every context used on the calling
    /// thread and no other thread.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// let ctx = Context::new();
    /// let first = ctx.pi().eval_decimal(50).unwrap();
    /// Context::clear_numeric_cache();
    /// assert_eq!(ctx.pi().eval_decimal(50).unwrap(), first);
    /// ```
    pub fn clear_numeric_cache() {
        crate::base::bigfloat::clear_consts();
    }

    /// Helper — wrap an [`ExprId`] into a user-facing [`Ex`](crate::api::expr::Ex) handle.
    #[inline]
    pub(crate) fn make_ex(&self, id: ExprId) -> crate::api::expr::Ex {
        crate::api::expr::Ex::from_raw_parts(self.id, Arc::clone(&self.inner), id)
    }

    /// Helper — wrap an [`ExprId`] into a user-facing [`SetEx`](crate::api::expr::SetEx) handle.
    #[inline]
    fn make_set_ex(&self, id: ExprId) -> crate::api::expr::SetEx {
        crate::api::expr::SetEx::from_raw_parts(self.id, Arc::clone(&self.inner), id)
    }

    /// The Boolean constant `True` (SymPy `S.true`) — the catch-all
    /// condition of a [`piecewise`](crate::api::expr::Ex::piecewise) and
    /// the neutral element of `and`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let abs = Ex::piecewise(&[(&(-&x), &x.lt(&ctx.int(0))), (&x, &ctx.bool_true())]);
    /// assert_eq!(abs.subs(&x, &ctx.int(-3)).eval(), ctx.int(3));
    /// ```
    pub fn bool_true(&self) -> crate::api::expr::BoolEx {
        let id = self.inner.read().arena.bool_true();
        crate::api::expr::BoolEx::from_raw_parts(self.id, Arc::clone(&self.inner), id)
    }

    /// The Boolean constant `False` (SymPy `S.false`).
    pub fn bool_false(&self) -> crate::api::expr::BoolEx {
        let id = self.inner.read().arena.bool_false();
        crate::api::expr::BoolEx::from_raw_parts(self.id, Arc::clone(&self.inner), id)
    }

    // ── Atom construction ──────────────────────────────────────────────

    /// Creates a symbolic variable.
    ///
    /// Any name will do.  One that a text uses for something else, a
    /// constant (`i`, `e`, `E`, `I`, `pi`) or a function (`exp`), prints in
    /// quotes, `'i'^2 + 1`, and is typed so for [`parse`](Self::parse).
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty; [`try_symbol`](Self::try_symbol) returns
    /// an error instead (for names that come from user input).
    pub fn symbol(&self, name: &str) -> crate::api::expr::Ex {
        assert!(!name.is_empty(), "symbol name cannot be empty");
        let id = self.inner.write().arena.symbol(name);
        self.make_ex(id)
    }

    /// [`symbol`](Self::symbol) for a name that may be empty.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`]
    /// if `name` is empty.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// let ctx = Context::new();
    /// assert_eq!(ctx.try_symbol("x").unwrap(), ctx.symbol("x"));
    /// assert!(ctx.try_symbol("").is_err());
    /// ```
    pub fn try_symbol(
        &self,
        name: &str,
    ) -> Result<crate::api::expr::Ex, crate::base::errors::SymplexError> {
        if name.is_empty() {
            return Err(crate::base::errors::SymplexError::invalid_argument(
                "Context::symbol",
                "symbol name cannot be empty",
            ));
        }
        let id = self.inner.write().arena.symbol(name);
        Ok(self.make_ex(id))
    }

    /// Create a symbolic variable (alias for [`symbol`](Context::symbol)).
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty, as [`symbol`](Self::symbol) does;
    /// [`try_symbol`](Self::try_symbol) returns an error instead.
    pub fn var(&self, name: &str) -> crate::api::expr::Ex {
        self.symbol(name)
    }

    /// Parse a mathematical expression string in this context.
    ///
    /// All symbols created during parsing belong to this context,
    /// so the result can be freely combined with other expressions
    /// from the same context.  The text of any expression reads back as that
    /// expression, also in another context (an undefined function has to be
    /// known there): a symbol whose name is a constant's prints in quotes.
    /// The grammar is that of the [`parse`](crate::parse) module.
    ///
    /// # Errors
    ///
    /// An error of kind [`Syntax`](crate::base::errors::ErrorKind::Syntax), with
    /// its [`position`](crate::base::errors::SymplexError::position) in `input`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let expr = ctx.parse("x^2 + 1").unwrap();
    /// assert_eq!(expr.to_string(), "x^2 + 1");
    /// assert_eq!(ctx.parse("3 + 4i").unwrap(), 3 + 4 * ctx.i_unit());
    ///
    /// let i = ctx.symbol("i"); // a summation index, say
    /// assert_eq!((&i + 1).to_string(), "'i' + 1");
    /// assert_eq!(ctx.parse("'i' + 1").unwrap(), &i + 1);
    ///
    /// let e = ctx.parse("2 sin x").unwrap_err();
    /// assert_eq!(e.position(), Some(7));
    /// ```
    pub fn parse(
        &self,
        input: &str,
    ) -> Result<crate::api::expr::Ex, crate::base::errors::SymplexError> {
        crate::output::parse::parse(self, input).map_err(Into::into)
    }

    /// Create a symbol with mathematical assumptions.
    ///
    /// A name that is already declared in this context keeps what it has:
    /// the result carries the facts declared before **and** the new ones.
    /// A second declaration can therefore only add facts.  Declaring fewer
    /// facts than before (`Real` on a symbol that is an `Integer`), or
    /// none, leaves the symbol as it was; it does **not** take facts away.
    /// Every expression built before stays true for every value the symbol
    /// may still take.  For a symbol with other facts use another name or
    /// another [`Context`].
    ///
    /// A symbol declared with a sign is finite unless its finiteness was
    /// declared with it, so `Infinite` after `Positive` is a contradiction,
    /// while `[Positive, Infinite]` in one declaration is not.
    ///
    /// # Errors
    ///
    /// - [`SymplexError::InvalidArgument`]
    ///   if `name` is empty;
    /// - [`SymplexError::ContradictoryAssumptions`]
    ///   if the assumptions contradict each other or those declared before
    ///   once their consequences are drawn (`Positive` with `Negative`,
    ///   `Integer` with `Irrational`, `Positive` with `Zero`, …).
    ///
    /// When an error is returned nothing is declared, and a symbol declared
    /// before keeps its facts.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let t = ctx.symbol_with("t", &[Assumption::Positive, Assumption::Real]).unwrap();
    /// assert_eq!(ctx.query(&t, Props::POSITIVE), Some(true));
    /// assert_eq!(ctx.query(&t, Props::REAL), Some(true));
    /// // Inferred by forward-chaining:
    /// assert_eq!(ctx.query(&t, Props::COMPLEX), Some(true));
    ///
    /// // Again, with another fact: `t` is now a positive integer.
    /// let again = ctx.symbol_with("t", &[Assumption::Integer]).unwrap();
    /// assert_eq!(again, t);
    /// assert_eq!((t.is_positive(), t.is_integer()), (Some(true), Some(true)));
    /// // With fewer facts: nothing is taken away.
    /// ctx.symbol_with("t", &[Assumption::Real]).unwrap();
    /// assert_eq!((t.is_positive(), t.is_integer()), (Some(true), Some(true)));
    /// // With a fact that contradicts them: an error, and `t` is as before.
    /// assert!(ctx.symbol_with("t", &[Assumption::Negative]).is_err());
    /// assert_eq!(t.is_positive(), Some(true));
    ///
    /// let err = ctx.symbol_with("u", &[Assumption::Positive, Assumption::Negative]).unwrap_err();
    /// assert_eq!(err.to_string(), "contradictory assumptions for 'u': cannot be both positive and negative");
    /// assert!(matches!(ctx.symbol_with("", &[Assumption::Real]), Err(SymplexError::InvalidArgument { .. })));
    /// ```
    pub fn symbol_with(
        &self,
        name: &str,
        assumptions: &[Assumption],
    ) -> Result<crate::api::expr::Ex, crate::base::errors::SymplexError> {
        if name.is_empty() {
            return Err(crate::base::errors::SymplexError::invalid_argument(
                "Context::symbol_with",
                "symbol name cannot be empty",
            ));
        }
        // The old facts are read, joined and stored under one lock.
        let id = self
            .inner
            .write()
            .declare_with_dimension(name, assumptions, None)?;
        Ok(self.make_ex(id))
    }

    /// A symbol for the crate's own use that carries exactly `assumptions`
    /// and occurs in none of `avoid`: the first of the names `name(0)`,
    /// `name(1)`, … that is new to the context or carries nothing beyond
    /// `assumptions` (what it lacks is added).  A name on which a user has
    /// declared another fact, or a dimension, is passed over: a bound
    /// variable that is even or negative besides would give a wrong sum, and
    /// facts are never taken away.  The set must be consistent.
    pub(crate) fn stand_in(
        &self,
        name: impl Fn(u32) -> String,
        assumptions: &[Assumption],
        avoid: &[&crate::api::expr::Ex],
    ) -> crate::api::expr::Ex {
        let mut wanted = assumptions
            .iter()
            .fold(crate::base::assumptions::Assumptions::default(), |a, &x| {
                a.with(x)
            });
        wanted.normalize_declared();
        let avoid: Vec<ExprId> = avoid.iter().map(|e| self.own_id(e)).collect();
        // One lock from the question to the declaration.
        let mut inner = self.inner.write();
        let mut n = 0u32;
        loop {
            let candidate = name(n);
            n += 1;
            if !wanted.implies(&inner.declared_facts(&candidate))
                || inner.declared_dimension(&candidate).is_some()
            {
                continue;
            }
            let symbol = inner.arena.symbol(&candidate);
            if avoid
                .iter()
                .any(|&e| crate::base::walk::contains(&inner.arena, e, symbol))
            {
                continue;
            }
            let symbol = inner.declare(&candidate, wanted);
            drop(inner);
            return self.make_ex(symbol);
        }
    }

    /// Query a mathematical property of an expression.
    ///
    /// Returns `Some(true)` if the property is provably true,
    /// `Some(false)` if provably false, or `None` if unknown.  The same
    /// question as [`Ex::query`](crate::api::expr::Expr::query) and the
    /// same answer, by the same code: the structural rules, then for a
    /// constant the decisions by its value, in the same two readings
    /// (realness and signs where the expression is defined, finiteness at
    /// every point, poles included).  Up to 0.60.0 this was the structural
    /// answer alone: `cos(pi/16)` was positive by `Ex::query` and unknown
    /// here.
    ///
    /// # Panics
    ///
    /// Panics if `ex` belongs to a different context (the standard
    /// cross-context guard).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let one = ctx.int(1);
    /// assert_eq!(ctx.query(&one, Props::POSITIVE), Some(true));
    /// assert_eq!(ctx.query(&one, Props::INTEGER), Some(true));
    /// let c = ctx.parse("cos(pi/16)").unwrap();
    /// assert_eq!(ctx.query(&c, Props::POSITIVE), Some(true));
    /// assert_eq!(ctx.query(&c, Props::POSITIVE), c.query(Props::POSITIVE));
    /// ```
    pub fn query(&self, ex: &crate::api::expr::Ex, prop: Props) -> Option<bool> {
        // The cross-context guard; the answer is `Ex::query`'s.
        let _ = self.own_id(ex);
        ex.query(prop)
    }

    /// Creates an integer expression.
    pub fn int(&self, n: i64) -> crate::api::expr::Ex {
        let id = self.inner.write().arena.int(n);
        self.make_ex(id)
    }

    /// The additive identity (0) in this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let z = ctx.zero();
    /// assert_eq!(format!("{z}"), "0");
    /// assert!(z.is_zero_structural());
    /// ```
    #[must_use]
    pub fn zero(&self) -> crate::api::expr::Ex {
        self.int(0)
    }

    /// The multiplicative identity (1) in this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let o = ctx.one();
    /// assert_eq!(format!("{o}"), "1");
    /// assert!(o.is_one_structural());
    /// ```
    #[must_use]
    pub fn one(&self) -> crate::api::expr::Ex {
        self.int(1)
    }

    /// Creates a rational expression `p/q`, reduced to lowest terms.
    ///
    /// A zero denominator never panics: `p/0` with `p ≠ 0` is `zoo`
    /// (complex infinity) and `0/0` is `nan` — the same values that
    /// `ctx.int(p) / ctx.int(0)` produces.
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// assert_eq!(format!("{}", ctx.rational(6, -4)), "-3/2");
    /// assert_eq!(ctx.rational(1, 0), ctx.complex_infinity());
    /// assert_eq!(ctx.rational(-7, 0), ctx.complex_infinity());
    /// assert_eq!(ctx.rational(0, 0), ctx.nan());
    /// assert_eq!(ctx.rational(1, 0), ctx.int(1) / ctx.int(0));
    /// ```
    pub fn rational(&self, p: i64, q: i64) -> crate::api::expr::Ex {
        let id = self.inner.write().arena.rational(p, q);
        self.make_ex(id)
    }

    // ── Constants ──────────────────────────────────────────────────────

    /// The constant π.
    pub fn pi(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.pi;
        self.make_ex(id)
    }

    /// Euler's number *e*.
    pub fn e(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.e_const;
        self.make_ex(id)
    }

    /// The imaginary unit *i*.
    pub fn i_unit(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.i_unit;
        self.make_ex(id)
    }

    /// The Euler–Mascheroni constant γ ≈ 0.5772156649…
    ///
    /// Evaluates to arbitrary precision (Brent–McMillan).  Its
    /// (ir)rationality is unproven, so `is_rational()` returns `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let g = ctx.euler_gamma();
    /// assert_eq!(format!("{g}"), "EulerGamma");
    /// assert!(g.eval_decimal(30).unwrap().starts_with("0.57721566490153286060651209008"));
    /// assert_eq!(g.is_positive(), Some(true));
    /// assert_eq!(g.is_rational(), None);
    /// ```
    pub fn euler_gamma(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.euler_gamma;
        self.make_ex(id)
    }

    /// Catalan's constant G = Σ (−1)ⁿ/(2n+1)² ≈ 0.9159655942…
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let g = ctx.catalan();
    /// assert_eq!(format!("{g}"), "Catalan");
    /// assert!(g.eval_decimal(30).unwrap().starts_with("0.91596559417721901505460351493"));
    /// ```
    pub fn catalan(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.catalan;
        self.make_ex(id)
    }

    /// The golden ratio φ = (1 + √5)/2 ≈ 1.6180339887…
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let phi = ctx.golden_ratio();
    /// assert_eq!(format!("{phi}"), "GoldenRatio");
    /// assert!(phi.eval_decimal(30).unwrap().starts_with("1.61803398874989484820458683437"));
    /// assert_eq!(phi.is_rational(), Some(false));
    /// ```
    pub fn golden_ratio(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.golden_ratio;
        self.make_ex(id)
    }

    /// Create a named physical constant with a known exact value.
    ///
    /// The constant displays as `name` but evaluates numerically to `value`.
    ///
    /// # Panics
    ///
    /// Panics if `value` belongs to a different context.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let c = ctx.physical_constant("c", ctx.int(299_792_458));
    /// assert_eq!(format!("{c}"), "c");
    /// ```
    pub fn physical_constant(
        &self,
        name: &str,
        value: crate::api::expr::Ex,
    ) -> crate::api::expr::Ex {
        let val_id = self.own_id(&value);
        let id = self.inner.write().arena.physical_constant(name, val_id);
        self.make_ex(id)
    }

    /// Positive infinity.
    pub fn infinity(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.infinity;
        self.make_ex(id)
    }

    /// Negative infinity (-∞).
    pub fn neg_infinity(&self) -> crate::api::expr::Ex {
        let inner = self.inner.read();
        let id = inner.arena.neg_infinity;
        drop(inner);
        self.make_ex(id)
    }

    /// Complex infinity (`zoo`) — infinite magnitude, undefined direction.
    ///
    /// This is the value of `1/0`, `ζ(1)`, `Γ(0)`, …
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let zoo = ctx.complex_infinity();
    /// assert_eq!(format!("{zoo}"), "zoo");
    /// assert_eq!(ctx.int(1).zeta(), zoo);
    /// ```
    pub fn complex_infinity(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.complex_infinity;
        self.make_ex(id)
    }

    /// Not-a-number.
    pub fn nan(&self) -> crate::api::expr::Ex {
        let id = self.inner.read().arena.nan;
        self.make_ex(id)
    }

    // ── Set construction ───────────────────────────────────────────────

    /// The empty set ∅.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let e = ctx.empty_set();
    /// assert_eq!(format!("{e}"), "EmptySet");
    /// ```
    pub fn empty_set(&self) -> crate::api::expr::SetEx {
        let id = self.inner.read().arena.empty_set;
        self.make_set_ex(id)
    }

    /// The universal set (all values).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let u = ctx.universal_set();
    /// assert_eq!(format!("{u}"), "UniversalSet");
    /// ```
    pub fn universal_set(&self) -> crate::api::expr::SetEx {
        let id = self.inner.read().arena.universal_set;
        self.make_set_ex(id)
    }

    /// The real number line: `(-∞, ∞)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let r = ctx.reals();
    /// let s = format!("{r}");
    /// assert!(s.contains("-oo") && s.contains("oo"), "reals: {s}");
    /// ```
    pub fn reals(&self) -> crate::api::expr::SetEx {
        let mut inner = self.inner.write();
        let neg_inf = inner.arena.neg_infinity;
        let inf = inner.arena.infinity;
        let id = inner
            .arena
            .interval(neg_inf, inf, crate::base::interval::IntervalKind::Open);
        drop(inner);
        self.make_set_ex(id)
    }

    /// Create an interval between two endpoints, included or excluded
    /// according to `kind` (`[a, b]`, `(a, b)`, `(a, b]` or `[a, b)`).
    ///
    /// An [`Interval<Ex>`](crate::Interval) converts with
    /// [`Interval::to_set`](crate::Interval::to_set).
    ///
    /// # Panics
    ///
    /// Panics if an endpoint belongs to a different context.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// // Closed interval [0, 1]
    /// let i = ctx.interval(&ctx.int(0), &ctx.int(1), IntervalKind::Closed);
    /// let s = format!("{i}");
    /// assert!(s.contains("[") && s.contains("]"), "closed interval: {s}");
    ///
    /// // Open interval (0, 1)
    /// let i = ctx.interval(&ctx.int(0), &ctx.int(1), IntervalKind::Open);
    /// let s = format!("{i}");
    /// assert!(s.contains("(") && s.contains(")"), "open interval: {s}");
    ///
    /// // Half-open (0, 1]
    /// let i = ctx.interval(&ctx.int(0), &ctx.int(1), IntervalKind::LeftOpen);
    /// assert_eq!(format!("{i}"), "(0, 1]");
    /// ```
    pub fn interval(
        &self,
        start: &crate::api::expr::Ex,
        end: &crate::api::expr::Ex,
        kind: crate::base::interval::IntervalKind,
    ) -> crate::api::expr::SetEx {
        let (start, end) = (self.own_id(start), self.own_id(end));
        let id = self.inner.write().arena.interval(start, end, kind);
        self.make_set_ex(id)
    }

    /// Create a finite set `{elements[0], elements[1], …}`.
    ///
    /// Elements are sorted and deduplicated.
    ///
    /// # Panics
    ///
    /// Panics if an element belongs to a different context.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let s = ctx.finite_set(&[ctx.int(3), ctx.int(1), ctx.int(2)]);
    /// let display = format!("{s}");
    /// assert!(display.contains("{") && display.contains("}"), "finite set: {display}");
    /// ```
    pub fn finite_set(&self, elements: &[crate::api::expr::Ex]) -> crate::api::expr::SetEx {
        let ids: Vec<ExprId> = elements.iter().map(|e| self.own_id(e)).collect();
        let id = self.inner.write().arena.finite_set(&ids);
        self.make_set_ex(id)
    }

    // ── Arena access ───────────────────────────────────────────────────

    /// Provides mutable access to the expression arena.
    ///
    /// The closure receives `&mut Arena` and can call any arena method
    /// (e.g., `arena.add()`, `arena.sin()`, `arena.symbol()`).
    ///
    /// This is primarily used by the [`rule!`](crate::rule) macro to
    /// build pattern expressions directly in the arena.  Most users
    /// should prefer the higher-level `Ex` methods instead.
    ///
    /// # Panics
    ///
    /// **Deadlock warning:** The write lock on the context is held for the
    /// entire duration of the closure. If the closure captures and uses a
    /// `Context` or `Ex` handle from the **same** context (calling methods
    /// like `.sin()`, `.expand()`, `format!()`, or any operation that
    /// acquires the lock), the thread will deadlock.
    ///
    /// **Safe:** Only call `Arena` methods inside the closure.
    ///
    /// **Unsafe (deadlocks):** Do NOT call `Context` methods, `Ex` methods,
    /// or `format!("{}", some_ex)` inside the closure.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let result = ctx.with_arena_mut(|arena| {
    ///     let x = arena.symbol("x");
    ///     let two = arena.int(2);
    ///     arena.pow(x, two)
    /// });
    /// ```
    pub fn with_arena_mut<R>(&self, f: impl FnOnce(&mut crate::base::arena::Arena) -> R) -> R {
        let mut guard = self.inner.write();
        // The closure may open a `Budget::run` of its own under this lock.
        guard.arena.meter();
        f(&mut guard.arena)
    }

    // ── Deserialization ────────────────────────────────────────────────

    /// Declare in this context what was declared about the symbols of an
    /// expression elsewhere (see
    /// [`Expr::declarations`](crate::api::expr::Expr::declarations)), as by
    /// [`symbol_with`](Self::symbol_with): a symbol that is declared already
    /// keeps what it has and gets the new facts besides.
    ///
    /// Everything computed in this context afterwards uses them, so take
    /// declarations you do not trust into a context of their own.
    ///
    /// # Errors
    ///
    /// [`SymplexError::ContradictoryAssumptions`] if a fact contradicts what
    /// this context knows about the symbol, and
    /// [`SymplexError::InvalidArgument`] if the symbol has another physical
    /// dimension here, or is another kind of quantity (a torque, not an
    /// energy).  Nothing is declared then.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol_with("x", &[Assumption::Positive])?;
    /// let formula = x.ln();
    ///
    /// let other = Context::new();
    /// other.declare(&formula.declarations())?;
    /// let copy = other.from_tree(&formula.to_tree()?);
    /// assert_eq!(copy.is_real(), Some(true));
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn declare(
        &self,
        declarations: &crate::output::tree::Declarations,
    ) -> Result<(), SymplexError> {
        self.inner.write().declare_all(declarations.as_slice())
    }

    /// What is declared about the symbols of `exprs`, expressions of this
    /// context.
    pub(crate) fn declarations_of<'a>(
        &self,
        exprs: impl IntoIterator<Item = &'a crate::api::expr::Ex>,
    ) -> crate::output::tree::Declarations {
        let roots: Vec<ExprId> = exprs.into_iter().map(|e| e.raw_id()).collect();
        crate::output::tree::declarations_in(&self.inner.read().arena, roots)
    }

    /// Convert a serialized [`ExprTree`](crate::output::tree::ExprTree) back into
    /// an expression handle in this context.
    ///
    /// The resulting expression is fully canonicalized.
    ///
    /// The tree has the names of its symbols and not what was declared about
    /// them; [`declare`](Self::declare) that first.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let expr = &x.powi(2) + 1;
    /// let tree = expr.to_tree().unwrap();
    /// let back = ctx.from_tree(&tree);
    /// assert_eq!(format!("{back}"), format!("{expr}"));
    /// ```
    pub fn from_tree(&self, tree: &crate::output::tree::ExprTree) -> crate::api::expr::Ex {
        let mut inner = self.inner.write();
        let id = crate::output::tree::tree_to_expr(&mut inner.arena, tree);
        drop(inner);
        self.make_ex(id)
    }

    /// Parse a JSON string into an expression in this context.
    ///
    /// This is a convenience shorthand for deserializing an
    /// [`ExprTree`](crate::output::tree::ExprTree) from JSON and converting it.
    ///
    /// The result is an `Ex` whatever the sort of the root (a set or a
    /// relation too); [`from_json_any`](Self::from_json_any) returns it
    /// with its sort.
    ///
    /// What the document declares about its symbols (see
    /// [`to_json`](crate::api::expr::Expr::to_json)) is declared in this
    /// context, as by [`symbol_with`](Self::symbol_with): a symbol that is
    /// declared already keeps what it has and gets the new facts besides.
    /// Everything computed in this context afterwards uses them, so read a
    /// document you do not trust into a context of its own.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the JSON is malformed or doesn't represent a
    /// valid `ExprTree` (including a number whose numerator or denominator
    /// is not a decimal integer, or whose denominator is 0), and if a
    /// declaration contradicts what this context knows about the symbol.
    /// Nothing is declared then.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let json = r#"{"type":"Symbol","name":"x"}"#;
    /// let expr = ctx.from_json(json).unwrap();
    /// assert_eq!(format!("{expr}"), "x");
    ///
    /// let json = r#"{"type":"Symbol","name":"n","declarations":[{"name":"n","facts":["integer"]}]}"#;
    /// assert_eq!(ctx.from_json(json).unwrap().is_integer(), Some(true));
    /// let not_integer = json.replace("integer", "irrational");
    /// assert!(ctx.from_json(&not_integer).is_err());
    /// ```
    pub fn from_json(&self, json: &str) -> Result<crate::api::expr::Ex, serde_json::Error> {
        let document = crate::output::tree::read_document(json)?;
        let id = self
            .inner
            .write()
            .build_document(&document)
            .map_err(<serde_json::Error as serde::de::Error>::custom)?;
        Ok(self.make_ex(id))
    }

    /// Parse a JSON [`ExprTree`](crate::output::tree::ExprTree) into an
    /// expression of the sort its root has: a set (`Interval`,
    /// `FiniteSet`, a union, …, `ConditionSet`) is an
    /// [`AnyExpr::Set`](crate::api::expr::AnyExpr::Set), a relation, `And`,
    /// `Or`, `Not`, `True` or `False` an
    /// [`AnyExpr::Bool`](crate::api::expr::AnyExpr::Bool), anything else an
    /// [`AnyExpr::Num`](crate::api::expr::AnyExpr::Num).  Sets are rebuilt
    /// canonically (`{1, 1}` reads as `{1}`).
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`]
    /// if the JSON is malformed or doesn't represent a valid `ExprTree`
    /// (as [`from_json`](Self::from_json)); this or
    /// [`SymplexError::ContradictoryAssumptions`]
    /// if a declaration of the document contradicts what this context knows
    /// about the symbol.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let json = r#"{"type":"FiniteSet","elements":[
    ///     {"type":"Num","numer":"1","denom":"1"},
    ///     {"type":"Num","numer":"1","denom":"1"}]}"#;
    /// let AnyExpr::Set(s) = ctx.from_json_any(json)? else {
    ///     panic!("a set");
    /// };
    /// assert_eq!(s, ctx.finite_set(&[ctx.int(1)]));
    /// assert!(matches!(ctx.from_json_any(r#"{"type":"Pi"}"#)?, AnyExpr::Num(_)));
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn from_json_any(
        &self,
        json: &str,
    ) -> Result<crate::api::expr::AnyExpr, crate::base::errors::SymplexError> {
        use crate::api::expr::{AnyExpr, BoolEx, Ex, SetEx};
        use crate::base::node::ExprNode;
        let document = crate::output::tree::read_document(json).map_err(|e| {
            crate::base::errors::SymplexError::invalid_argument("from_json_any", e.to_string())
        })?;
        let mut inner = self.inner.write();
        let id = inner.build_document(&document)?;
        let node = inner.arena.node(id);
        let set = node.is_set_node() || matches!(node, ExprNode::ConditionSet(..));
        let boolean = matches!(
            node,
            ExprNode::BoolTrue
                | ExprNode::BoolFalse
                | ExprNode::Gt(..)
                | ExprNode::Ge(..)
                | ExprNode::Eq_(..)
                | ExprNode::Ne(..)
                | ExprNode::And(_)
                | ExprNode::Or(_)
                | ExprNode::Not(_)
        );
        drop(inner);
        let (ctx, arena) = (self.id, &self.inner);
        Ok(if set {
            AnyExpr::Set(SetEx::from_raw_parts(ctx, Arc::clone(arena), id))
        } else if boolean {
            AnyExpr::Bool(BoolEx::from_raw_parts(ctx, Arc::clone(arena), id))
        } else {
            AnyExpr::Num(Ex::from_raw_parts(ctx, Arc::clone(arena), id))
        })
    }

    // ── Linear system solving ──────────────────────────────────────────

    /// Solve a system of linear equations (convenience wrapper over
    /// [`linsolve`](crate::api::expr_solve_ext::linsolve)).
    ///
    /// Each equation in `equations` is an expression that equals zero (or an
    /// [`Equation`](crate::api::eq::Equation)); `variables` are the symbols to
    /// solve for.  Coefficients may be symbolic.  The result distinguishes a
    /// unique solution, a parametric family (free variables), and an
    /// inconsistent system — see
    /// [`LinearSolution`](crate::api::expr_solve_ext::LinearSolution).
    ///
    /// # Errors
    ///
    /// Returns [`SymplexError::InvalidArgument`] if the equations are not
    /// linear in `variables` or the input is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    /// // x + y = 3, x - y = 1  →  x = 2, y = 1
    /// let eq1 = &x + &y - 3;
    /// let eq2 = &x - &y - 1;
    /// match ctx.solve_system(&[eq1, eq2], &[x, y]).unwrap() {
    ///     LinearSolution::Unique(pairs) => {
    ///         assert_eq!(format!("{}", pairs[0].1), "2");
    ///         assert_eq!(format!("{}", pairs[1].1), "1");
    ///     }
    ///     other => panic!("expected a unique solution, got {other:?}"),
    /// }
    /// ```
    pub fn solve_system<E: crate::api::expr_solve_ext::ZeroForm>(
        &self,
        equations: &[E],
        variables: &[crate::api::expr::Ex],
    ) -> Result<crate::api::expr_solve_ext::LinearSolution, crate::base::errors::SymplexError> {
        crate::api::expr_solve_ext::linsolve(equations, variables)
    }

    // ── Arena compaction (generational GC) ─────────────────────────────

    /// Create a new, compacted context containing only the expression
    /// trees reachable from `roots`.
    ///
    /// Returns the new context and the corresponding root expressions
    /// (in the same order as `roots`).  The old context remains valid —
    /// existing expression handles continue to work.  The new one has the
    /// same [`budget`](Self::budget).
    ///
    /// # Panics
    ///
    /// Panics if a root belongs to a different context.
    ///
    /// # Use Case
    ///
    /// After a heavy computation that creates thousands of intermediate
    /// nodes, compact the handful of results into a fresh arena:
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// // ... heavy computation creating many intermediates ...
    /// let result = &x + 1;
    /// let (new_ctx, new_exprs) = ctx.compact(&[result]);
    /// // old ctx can be dropped — only the reachable nodes survive
    /// assert_eq!(format!("{}", new_exprs[0]), "x + 1");
    /// ```
    pub fn compact(&self, roots: &[crate::api::expr::Ex]) -> (Context, Vec<crate::api::expr::Ex>) {
        let new_ctx = Context::new();
        new_ctx.set_budget(self.budget());

        if roots.is_empty() {
            tracing::debug!("compact: 0 roots — returning empty context");
            return (new_ctx, Vec::new());
        }

        let root_ids: Vec<ExprId> = roots.iter().map(|r| self.own_id(r)).collect();
        let src_inner = self.inner.read();
        let mut dst_inner = new_ctx.inner.write();

        let mut map = rustc_hash::FxHashMap::default();
        let mut new_roots = Vec::with_capacity(roots.len());

        for root in root_ids {
            let new_id = crate::base::compact::transfer_subtree(
                &src_inner.arena,
                &mut dst_inner.arena,
                root,
                &mut map,
            );
            new_roots.push(crate::api::expr::Ex::from_raw_parts(
                new_ctx.id,
                Arc::clone(&new_ctx.inner),
                new_id,
            ));
        }

        tracing::debug!(
            src_nodes = src_inner.arena.node_count(),
            dst_nodes = dst_inner.arena.node_count(),
            roots = roots.len(),
            transferred = map.len(),
            "compact: arena compaction complete",
        );

        drop(dst_inner);
        drop(src_inner);

        (new_ctx, new_roots)
    }

    // ── Arena info ─────────────────────────────────────────────────────

    /// Number of interned expression nodes.
    pub fn node_count(&self) -> usize {
        self.inner.read().arena.node_count()
    }

    /// Compute the fraction of arena nodes reachable from the given root expressions.
    ///
    /// Returns a value between 0.0 and 1.0. A value of 0.3 means 70% of
    /// arena nodes are unreachable (dead) and would be freed by `compact()`.
    ///
    /// # Panics
    ///
    /// Panics if a root belongs to a different context.
    pub fn liveness_ratio(&self, roots: &[crate::api::expr::Ex]) -> f64 {
        let root_ids: Vec<ExprId> = roots.iter().map(|r| self.own_id(r)).collect();
        let inner = self.inner.read();
        crate::base::compact::liveness_ratio(&inner.arena, &root_ids)
    }

    /// Heuristic: should the arena be compacted?
    ///
    /// Returns `true` when the arena has grown large (>100K nodes),
    /// has doubled since the last compact, and less than 50% of nodes
    /// are reachable from the given roots.
    ///
    /// # Panics
    ///
    /// Panics if a root belongs to a different context.
    pub fn should_compact(&self, roots: &[crate::api::expr::Ex]) -> bool {
        let root_ids: Vec<ExprId> = roots.iter().map(|r| self.own_id(r)).collect();
        let inner = self.inner.read();
        crate::base::compact::should_compact(&inner.arena, &root_ids)
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("id", &self.id)
            .field("node_count", &self.inner.read().arena.node_count())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::api::expr::Ex;
    use crate::base::rng::SplitMix64;

    const LENGTH: DimValue = DimValue([2, 0, 0, 0, 0, 0, 0]);
    const TIME: DimValue = DimValue([0, 0, 2, 0, 0, 0, 0]);
    const TEMPERATURE: DimValue = DimValue([0, 0, 0, 0, 2, 0, 0]);
    /// The square root of a length: an odd number of half steps.
    const ROOT_LENGTH: DimValue = DimValue([1, 0, 0, 0, 0, 0, 0]);

    fn declare(
        ctx: &Context,
        name: &str,
        facts: &[Assumption],
        dimension: Option<DimValue>,
    ) -> Result<Ex, SymplexError> {
        let id = ctx
            .inner
            .write()
            .declare_with_dimension(name, facts, dimension)?;
        Ok(ctx.make_ex(id))
    }

    fn dimension(ctx: &Context, name: &str) -> Option<DimValue> {
        ctx.inner.read().declared_dimension(name)
    }

    /// One name for a time and for a temperature was silently one symbol.
    #[test]
    fn another_dimension_is_an_error_that_says_what_the_symbol_is() {
        let ctx = Context::new();
        let t = declare(&ctx, "T", &[], Some(TIME)).unwrap();
        let err = declare(&ctx, "T", &[], Some(TEMPERATURE)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "symbol declaration: invalid argument: `T` is already declared as a time (s) in this \
             context; use another name"
        );
        assert_eq!(dimension(&ctx, "T"), Some(TIME));
        assert_eq!(declare(&ctx, "T", &[], Some(TIME)).unwrap(), t);
        assert!(declare(&ctx, "", &[], Some(TIME)).is_err());
    }

    /// The rule in both orders: a plain symbol takes a dimension, and a plain
    /// declaration leaves a known one alone, whichever door it comes through.
    #[test]
    fn a_dimension_is_added_and_never_taken_away() {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let built_before = x.powi(2) + 1;
        assert_eq!(dimension(&ctx, "x"), None);
        assert_eq!(declare(&ctx, "x", &[], Some(LENGTH)).unwrap(), x);
        assert_eq!(built_before, x.powi(2) + 1);

        ctx.symbol("x");
        ctx.symbol_with("x", &[Assumption::Real]).unwrap();
        x.clone().assume(Assumption::Positive).unwrap();
        ctx.parse("x + 1").unwrap();
        declare(&ctx, "x", &[], None).unwrap();
        assert_eq!(dimension(&ctx, "x"), Some(LENGTH));
        assert_eq!(x.is_positive(), Some(true));
    }

    /// Facts and dimension are one declaration: a conflict in either leaves
    /// the other undeclared.
    #[test]
    fn facts_and_dimension_are_declared_together_or_not_at_all() {
        let ctx = Context::new();
        let m = declare(&ctx, "m", &[Assumption::Positive], Some(LENGTH)).unwrap();
        assert_eq!(m.is_positive(), Some(true));

        assert!(declare(&ctx, "m", &[Assumption::Integer], Some(TIME)).is_err());
        assert_eq!(m.is_integer(), None);

        let n = ctx.symbol_with("n", &[Assumption::Positive]).unwrap();
        let err = declare(&ctx, "n", &[Assumption::Negative], Some(TIME)).unwrap_err();
        assert!(matches!(err, SymplexError::ContradictoryAssumptions { .. }));
        assert_eq!(dimension(&ctx, "n"), None);
        assert_eq!(n.is_positive(), Some(true));
    }

    /// `compact` and the JSON form carry the dimension of a symbol and that
    /// of the unknown function in `x(t)`, whose name is no symbol of the
    /// expression.
    #[test]
    fn copies_keep_the_dimension() {
        let ctx = Context::new();
        let t = declare(&ctx, "t", &[Assumption::Real], Some(TIME)).unwrap();
        let s = declare(&ctx, "s", &[], Some(ROOT_LENGTH)).unwrap();
        declare(&ctx, "x", &[], Some(LENGTH)).unwrap();
        declare(&ctx, "unused", &[], Some(LENGTH)).unwrap();
        let e = ctx.apply("x", &[&t]).unwrap() * &s;

        let (compacted, moved) = ctx.compact(std::slice::from_ref(&e));
        let read = Context::new();
        let back = read.from_json(&e.to_json().unwrap()).unwrap();
        assert_eq!(moved[0].to_string(), e.to_string());
        assert_eq!(back.to_string(), e.to_string());
        for copy in [&compacted, &read] {
            assert_eq!(dimension(copy, "t"), Some(TIME));
            assert_eq!(dimension(copy, "s"), Some(ROOT_LENGTH));
            assert_eq!(dimension(copy, "x"), Some(LENGTH));
            assert_eq!(dimension(copy, "unused"), None);
            assert_eq!(copy.symbol("t").is_real(), Some(true));
            assert!(declare(copy, "t", &[], Some(TEMPERATURE)).is_err());
        }
        // A clone is the same context.
        declare(&ctx.clone(), "u", &[], Some(TIME)).unwrap();
        assert_eq!(dimension(&ctx, "u"), Some(TIME));
    }

    /// The name of a physical constant is not a symbol that occurs: `c` the
    /// speed of light says nothing about a user's length `c`.
    #[test]
    fn a_physical_constant_carries_no_declaration() {
        let ctx = Context::new();
        declare(&ctx, "c", &[], Some(LENGTH)).unwrap();
        let light = ctx.physical_constant("c", ctx.int(299_792_458));
        assert!(!light.to_json().unwrap().contains("declarations"));
        let (compacted, _) = ctx.compact(&[light]);
        assert_eq!(dimension(&compacted, "c"), None);
    }

    /// The same name is a time in one context and a temperature in another.
    #[test]
    fn contexts_are_independent() {
        let (a, b) = (Context::new(), Context::new());
        declare(&a, "T", &[], Some(TIME)).unwrap();
        declare(&b, "T", &[], Some(TEMPERATURE)).unwrap();
        assert_eq!(dimension(&a, "T"), Some(TIME));
        assert_eq!(dimension(&b, "T"), Some(TEMPERATURE));
    }

    /// Eight threads declare the same 50 names, each thread with a dimension
    /// and a sign of its own: for every name one thread wins, with both.
    #[test]
    fn one_of_many_threads_wins() {
        let ctx = Context::new();
        let start = std::sync::Barrier::new(8);
        let won: Vec<Vec<bool>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8i8)
                .map(|k| {
                    let (ctx, start) = (&ctx, &start);
                    scope.spawn(move || {
                        start.wait();
                        (0..50)
                            .map(|i| {
                                let sign = [Assumption::Positive, Assumption::Negative];
                                let facts = &sign[usize::from(k % 2 == 1)..][..1];
                                let dimension = DimValue([k, 0, 0, 0, 0, 0, 0]);
                                declare(ctx, &format!("v{i}"), facts, Some(dimension)).is_ok()
                            })
                            .collect()
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        for i in 0..50 {
            let winners: Vec<usize> = won
                .iter()
                .enumerate()
                .filter(|(_, by_name)| by_name[i])
                .map(|(k, _)| k)
                .collect();
            let [winner] = winners[..] else {
                panic!("v{i}: {winners:?}");
            };
            let name = format!("v{i}");
            assert_eq!(dimension(&ctx, &name).unwrap().0[0] as usize, winner);
            assert_eq!(ctx.symbol(&name).is_positive(), Some(winner % 2 == 0));
        }
    }

    /// 1,000 random sequences of declarations, copies and round trips against
    /// a model: a map from the name to its dimension and to the sample numbers
    /// that every declared fact allows.
    ///
    /// Oracle: a declaration is refused exactly when no sample is left or the
    /// dimension differs; the samples have a number for every consistent set
    /// of these facts.
    #[test]
    fn random_declarations_agree_with_a_model() {
        type Holds = fn(f64) -> bool;
        const ROOT_2: f64 = std::f64::consts::SQRT_2;
        const SAMPLES: [f64; 9] = [-2.0, -ROOT_2, -1.0, -0.5, 0.0, 0.5, 1.0, ROOT_2, 2.0];
        let facts: [(Assumption, Props, Holds); 7] = [
            (Assumption::Real, Props::REAL, |_| true),
            (Assumption::Integer, Props::INTEGER, |v| v.fract() == 0.0),
            (Assumption::Even, Props::EVEN, |v| v % 2.0 == 0.0),
            (Assumption::Irrational, Props::IRRATIONAL, |v| {
                v.abs() == ROOT_2
            }),
            (Assumption::Positive, Props::POSITIVE, |v| v > 0.0),
            (Assumption::Negative, Props::NEGATIVE, |v| v < 0.0),
            (Assumption::NonNegative, Props::NONNEGATIVE, |v| v >= 0.0),
        ];
        let dimensions = [LENGTH, TIME, TEMPERATURE, ROOT_LENGTH, DimValue::default()];
        let names = ["a", "b", "T"];

        #[derive(Clone, Default)]
        struct Known {
            facts: Vec<usize>,
            dimension: Option<DimValue>,
        }
        let mut rng = SplitMix64::new(21);
        let (mut accepted, mut refused) = (0, 0);
        for sequence in 0..1_000 {
            let mut ctx = Context::new();
            let mut model: BTreeMap<&str, Known> = BTreeMap::new();
            for step in 0..8 {
                match rng.below(8) {
                    0 | 1 if !model.is_empty() => {
                        let symbols: Vec<Ex> = model.keys().map(|n| ctx.symbol(n)).collect();
                        let sum = ctx.sum(symbols);
                        if rng.below(2) == 0 {
                            ctx = ctx.compact(&[sum]).0;
                        } else {
                            let json = sum.to_json().unwrap();
                            // Read where it was written, it changes nothing.
                            assert_eq!(ctx.from_json(&json).unwrap(), sum);
                            ctx = Context::new();
                            ctx.from_json(&json).unwrap();
                        }
                    }
                    _ => {
                        let name = names[rng.below(names.len())];
                        let new: Vec<usize> = (0..rng.below(3)).map(|_| rng.below(7)).collect();
                        let dimension = (rng.below(2) == 0).then(|| dimensions[rng.below(5)]);
                        let old = model.get(name).cloned().unwrap_or_default();
                        let joined = Known {
                            facts: old.facts.iter().chain(&new).copied().collect(),
                            dimension: old.dimension.or(dimension),
                        };
                        let consistent = SAMPLES
                            .iter()
                            .any(|&v| joined.facts.iter().all(|&f| facts[f].2(v)))
                            && (dimension.is_none() || dimension == joined.dimension);
                        let new: Vec<Assumption> = new.iter().map(|&f| facts[f].0).collect();
                        let got = declare(&ctx, name, &new, dimension);
                        assert_eq!(got.is_ok(), consistent, "{sequence}.{step} {name} {new:?}");
                        if consistent {
                            accepted += 1;
                            model.insert(name, joined);
                        } else {
                            refused += 1;
                        }
                    }
                }
                for name in names {
                    let known = model.get(name).cloned().unwrap_or_default();
                    assert_eq!(dimension(&ctx, name), known.dimension, "{sequence}.{step}");
                    // The same facts at once in a new context: the same set.
                    let all: Vec<Assumption> = known.facts.iter().map(|&f| facts[f].0).collect();
                    let fresh = Context::new();
                    declare(&fresh, name, &all, None).unwrap();
                    assert_eq!(
                        ctx.inner.read().declared_facts(name),
                        fresh.inner.read().declared_facts(name),
                        "{sequence}.{step} {name}"
                    );
                    let symbol = fresh.symbol(name);
                    for &f in &known.facts {
                        assert_eq!(symbol.query(facts[f].1), Some(true));
                    }
                }
            }
        }
        assert!(accepted > 1_000 && refused > 1_000, "{accepted} {refused}");
    }
}
