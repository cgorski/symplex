//! The door of the solver: the unknown written `y` or `y(x)`, and the names
//! of the integration constants (part of [`ode`](super)).
//!
//! The engines read one form: the unknown is a symbol `y`, its derivatives
//! are `Derivative(y, x)`, `Derivative(Derivative(y, x), x)`, …, and the
//! constants of the answer are the symbols `C1`, `C2`, ….  The textbook form
//! `y(x)`, an application of the undefined function `y`, is rewritten into
//! that form once, here, and the answer is written back.  The symbol `y` and
//! the function `y` are one name in the symbol table, so what was declared
//! for `y` (positive, real, a dimension) holds in both forms.
//!
//! A parameter of the equation that is itself called `C1` is replaced by a
//! stand-in with the same assumptions while the engines work, and the
//! constants of the answer take the names the caller has left free, as in
//! SymPy: `y′ + C1·y = 0` has the solution `C2·e^{−C1·x}`.  Up to 0.63.0 it
//! was `C1·e^{−C1·x}`, one name for two things.

use std::collections::BTreeSet;

use rustc_hash::FxHashSet;

use super::*;
use crate::base::walk::{binder, has_free_symbol, post_order_ids, var_slot};

/// Why an equation is not an ordinary differential equation for its unknown,
/// with the expression that shows it.  `Ex::pose_ode` puts it into words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The variable is no symbol.
    Variable,
    /// The unknown is given with several arguments, `y(x, t)`.
    UnknownOfSeveral,
    /// The unknown is given with another argument than the variable.
    UnknownOfAnother,
    /// The equation has both the symbol `y` and `y(x)`.
    Mixed,
    /// The equation has the symbol, the unknown is given as `y(x)`.
    SymbolInEquation,
    /// The equation has `y(x)`, the unknown is given as the symbol.
    ApplicationInEquation,
    /// The equation has the unknown, or a derivative of it, at this argument.
    At(ExprId),
    /// The equation has this application with several arguments.
    OfSeveral(ExprId),
    /// This derivative of the unknown is not one by the variable.
    Derivative(ExprId),
    /// The unknown stands under the bound variable of this node.
    Inside(ExprId),
    /// A derivative of an expression in `y(x)` cannot be taken.
    NotTaken,
    /// This given expression contains the unknown.
    Given(ExprId),
}

/// How the caller writes the unknown.
#[derive(Clone, Copy)]
pub(crate) struct Unknown {
    /// The name `y`: of the symbol and of the function alike.
    name: SymbolId,
    /// The symbol `y`, which the engines solve for.
    pub(crate) symbol: ExprId,
    /// `y(x)`, when the unknown is written so.
    application: Option<ExprId>,
    /// The variable `x`.
    var: ExprId,
}

impl Unknown {
    /// The unknown `func` of an equation in `var`.  `Ok(None)` when `func` is
    /// neither a symbol nor an application of an undefined function: no
    /// engine takes it.
    ///
    /// # Errors
    ///
    /// The reason, when `func` is an application but not `f(var)`.
    pub(crate) fn read(
        arena: &mut Arena,
        func: ExprId,
        var: ExprId,
    ) -> Result<Option<Unknown>, Refused> {
        let (name, application) = match arena.node(func) {
            ExprNode::Symbol(name) => (*name, None),
            ExprNode::Apply(name, args) => {
                if !matches!(arena.node(var), ExprNode::Symbol(_)) {
                    return Err(Refused::Variable);
                }
                if args.len() > 1 {
                    return Err(Refused::UnknownOfSeveral);
                }
                if args.first() != Some(&var) {
                    return Err(Refused::UnknownOfAnother);
                }
                (*name, Some(func))
            }
            _ => return Ok(None),
        };
        let symbol = arena.intern(ExprNode::Symbol(name));
        Ok(Some(Unknown {
            name,
            symbol,
            application,
            var,
        }))
    }

    /// The equation `e` with the symbol for the unknown.  A formal derivative
    /// of an expression in `y(x)` (`(y(x)²)′`) is taken first: after the
    /// rewriting `y` would count as a constant in it.
    ///
    /// # Errors
    ///
    /// The reason, when `e` has the unknown in another form or in a place
    /// where no ordinary differential equation has it.
    pub(crate) fn equation_with_symbol(
        &self,
        arena: &mut Arena,
        e: ExprId,
    ) -> Result<ExprId, Refused> {
        let mut e = e;
        if self.survey(arena, e)? {
            e = self.take_derivatives(arena, e);
            if self.survey(arena, e)? {
                return Err(Refused::NotTaken);
            }
        }
        Ok(self.with_symbol(arena, e))
    }

    /// `e` with the symbol in the place of `y(x)`, wherever it is.
    fn with_symbol(&self, arena: &mut Arena, e: ExprId) -> ExprId {
        match self.application {
            Some(application) if crate::base::walk::contains(arena, e, application) => {
                crate::transforms::subs::subs(arena, e, application, self.symbol)
            }
            _ => e,
        }
    }

    /// A proposed solution with the symbol for the unknown (an implicit one
    /// contains it).  `y(0)` in it is a constant like any other.  `None` when
    /// the unknown is written `y(x)` and `solution` has the symbol `y`: that
    /// is a parameter which the engines could not tell from the unknown.
    pub(crate) fn solution_with_symbol(
        &self,
        arena: &mut Arena,
        solution: ExprId,
    ) -> Option<ExprId> {
        if self.application.is_some() && has_free_symbol(arena, solution, self.name) {
            return None;
        }
        Some(self.with_symbol(arena, solution))
    }

    /// Does `e`, a given value, depend on the unknown?  `y(0)` does not: it
    /// is a constant.  The plain form is not asked.
    fn is_in_given_value(&self, arena: &Arena, e: ExprId) -> bool {
        self.application.is_some_and(|application| {
            has_free_symbol(arena, e, self.name)
                || crate::base::walk::contains(arena, e, application)
        })
    }

    /// Is every occurrence of the unknown in the equation `e` one that an
    /// ordinary differential equation has?  `Ok(true)` when it is, but a
    /// formal derivative of an expression in `y(x)` has to be taken first.
    fn survey(&self, arena: &Arena, e: ExprId) -> Result<bool, Refused> {
        // Nodes with `y(x)` below them, and those that are `y(x)` or one of
        // its derivatives.
        let mut holds: FxHashSet<ExprId> = FxHashSet::default();
        let mut chain: FxHashSet<ExprId> = FxHashSet::default();
        let mut to_take = false;
        // `y(ξ)` where `ξ` may be the variable of a derivative at a point
        // further up: the reason then names the point.
        let mut elsewhere: Option<ExprId> = None;
        for id in post_order_ids(arena, e) {
            match arena.node(id) {
                ExprNode::Apply(name, args) if *name == self.name => {
                    if self.application == Some(id) {
                        holds.insert(id);
                        chain.insert(id);
                    } else if let [arg] = args[..]
                        && matches!(arena.node(arg), ExprNode::Symbol(_))
                        && arg != self.var
                    {
                        elsewhere = elsewhere.or(Some(id));
                    } else {
                        return Err(self.refused_application(arena, e, id));
                    }
                }
                ExprNode::Derivative(body, var) if holds.contains(body) || holds.contains(var) => {
                    if *var != self.var {
                        return Err(Refused::Derivative(id));
                    }
                    holds.insert(id);
                    if chain.contains(body) {
                        chain.insert(id);
                    } else {
                        to_take = true;
                    }
                }
                ExprNode::Subs(body, var, point)
                    if holds.contains(body)
                        || elsewhere.is_some_and(|y| {
                            matches!(arena.node(y), ExprNode::Apply(_, args) if args[..] == [*var])
                        }) =>
                {
                    return Err(Refused::At(*point));
                }
                node => {
                    let scope = binder(arena, id).or_else(|| var_slot(arena, id));
                    if let Some(b) = scope {
                        if b.scoped.iter().any(|c| holds.contains(c)) {
                            return Err(Refused::Inside(id));
                        }
                        if b.outer.iter().any(|c| holds.contains(c)) {
                            holds.insert(id);
                        }
                    } else {
                        let mut below = false;
                        node.for_each_child(|c| below |= holds.contains(&c));
                        if below {
                            holds.insert(id);
                        }
                    }
                }
            }
        }
        if let Some(id) = elsewhere {
            return Err(self.refused_application(arena, e, id));
        }
        if self.application.is_some() && has_free_symbol(arena, e, self.name) {
            return Err(if holds.is_empty() {
                Refused::SymbolInEquation
            } else {
                Refused::Mixed
            });
        }
        Ok(to_take)
    }

    /// The reason to refuse the application `id` of the unknown's name, which
    /// is not the unknown, in the equation `e`.
    fn refused_application(&self, arena: &Arena, e: ExprId, id: ExprId) -> Refused {
        match arena.node(id) {
            ExprNode::Apply(_, args) => match args[..] {
                // Only when the unknown is given as the symbol.
                [arg] if arg == self.var => {
                    if has_free_symbol(arena, e, self.name) {
                        Refused::Mixed
                    } else {
                        Refused::ApplicationInEquation
                    }
                }
                [arg] => Refused::At(arg),
                _ => Refused::OfSeveral(id),
            },
            _ => Refused::Inside(id),
        }
    }

    /// `e` with every formal derivative of an expression in `y(x)` taken by
    /// the rules of differentiation, for which `y(x)` depends on `x`.  Other
    /// formal derivatives stay: `Derivative(p, x)` of a symbol `p` would
    /// become 0.
    fn take_derivatives(&self, arena: &mut Arena, e: ExprId) -> ExprId {
        let Some(application) = self.application else {
            return e;
        };
        let mut cache: rustc_hash::FxHashMap<ExprId, ExprId> = rustc_hash::FxHashMap::default();
        for id in post_order_ids(arena, e) {
            let new = match *arena.node(id) {
                ExprNode::Derivative(body, var)
                    if var == self.var && crate::base::walk::contains(arena, body, application) =>
                {
                    let body = cache.get(&body).copied().unwrap_or(body);
                    crate::transforms::diff::diff(arena, body, var)
                }
                _ => crate::base::walk::rebuild_with_cache(arena, id, &cache),
            };
            cache.insert(id, new);
        }
        cache.get(&e).copied().unwrap_or(e)
    }
}

/// The number `k` of a symbol named like the integration constant `Ck`.
pub(super) fn constant_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix('C')?;
    if digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// An equation in the form the engines read, and the way back.
pub(crate) struct Posed {
    /// The equation, with the symbol for the unknown and stand-ins for the
    /// parameters named like integration constants.
    pub(crate) equation: ExprId,
    /// The unknown, a symbol.
    pub(crate) func: ExprId,
    /// The variable.
    pub(crate) var: ExprId,
    /// The given expressions (initial points and values, a particular
    /// solution), rewritten like the equation.
    pub(crate) given: Vec<ExprId>,
    /// `(a symbol of the engines, what the caller writes for it)`.
    back: Vec<(ExprId, ExprId)>,
    /// The numbers `k` for which the caller uses `Ck`.
    taken: BTreeSet<u64>,
}

impl Posed {
    /// The equation `equation = 0` for `func(var)` with the `given`
    /// expressions.
    ///
    /// # Errors
    ///
    /// The reason, when the unknown is not one the solver takes or stands in
    /// the equation in another form (see [`Unknown`]).
    pub(crate) fn new(
        arena: &mut Arena,
        equation: ExprId,
        func: ExprId,
        var: ExprId,
        given: &[ExprId],
    ) -> Result<Posed, Refused> {
        let mut posed = Posed {
            equation,
            func,
            var,
            given: given.to_vec(),
            back: Vec::new(),
            taken: BTreeSet::new(),
        };
        let Some(unknown) = Unknown::read(arena, func, var)? else {
            return Ok(posed);
        };
        posed.equation = unknown.equation_with_symbol(arena, equation)?;
        posed.func = unknown.symbol;
        if let Some(&value) = given.iter().find(|&&e| unknown.is_in_given_value(arena, e)) {
            return Err(Refused::Given(value));
        }
        if let Some(application) = unknown.application {
            posed.back.push((unknown.symbol, application));
        }
        posed.set_parameters_aside(arena);
        Ok(posed)
    }

    /// Stand-ins for the symbols of the problem that are named like
    /// integration constants.
    fn set_parameters_aside(&mut self, arena: &mut Arena) {
        let mut all = vec![self.equation, self.func, self.var];
        all.extend(&self.given);
        let mut stand_ins: Vec<(ExprId, ExprId)> = Vec::new();
        for &e in &all {
            for symbol in crate::base::walk::free_symbols(arena, e) {
                let ExprNode::Symbol(sid) = *arena.node(symbol) else {
                    continue;
                };
                if arena.is_internal_symbol(sid) {
                    continue;
                }
                let name = arena.symbols.name(sid).to_owned();
                let Some(k) = constant_number(&name) else {
                    continue;
                };
                if self.taken.insert(k) {
                    let assumptions = arena.symbol_assumptions(sid);
                    let stand_in = arena.fresh_internal_symbol(&name, assumptions, &all);
                    stand_ins.push((symbol, stand_in));
                }
            }
        }
        if stand_ins.is_empty() {
            return;
        }
        let put = |arena: &mut Arena, e: &mut ExprId| {
            *e = crate::transforms::subs::subs_map(arena, *e, &stand_ins);
        };
        put(arena, &mut self.equation);
        put(arena, &mut self.func);
        put(arena, &mut self.var);
        for e in &mut self.given {
            put(arena, e);
        }
        for (symbol, stand_in) in stand_ins {
            // An unknown `C1(x)` is written back as that, not as `C1`.
            match self.back.iter_mut().find(|(s, _)| *s == symbol) {
                Some(pair) => pair.0 = stand_in,
                None => self.back.push((stand_in, symbol)),
            }
        }
    }

    /// An answer of the engines as the caller writes it: `y(x)` for the
    /// symbol of the unknown (in an implicit solution), the parameters for
    /// their stand-ins, and the constants under names that are free.
    pub(crate) fn written(&self, arena: &mut Arena, e: ExprId) -> ExprId {
        if self.back.is_empty() && self.taken.is_empty() {
            return e;
        }
        let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
        for symbol in crate::base::walk::free_symbols(arena, e) {
            if let Some(&pair) = self.back.iter().find(|(s, _)| *s == symbol) {
                pairs.push(pair);
            } else if !self.taken.is_empty()
                && let ExprNode::Symbol(sid) = *arena.node(symbol)
                && !arena.is_internal_symbol(sid)
                && let Some(k) = constant_number(arena.symbols.name(sid))
            {
                let free = self.free_number(k);
                if free != k {
                    let constant = arena.symbol(&format!("C{free}"));
                    pairs.push((symbol, constant));
                }
            }
        }
        crate::transforms::subs::subs_map(arena, e, &pairs)
    }

    /// The `k`-th number whose constant the caller does not use.
    fn free_number(&self, k: u64) -> u64 {
        // Each number taken at or below the candidate moves it up by one;
        // `taken` is in ascending order.
        self.taken
            .iter()
            .fold(k, |n, &t| if t <= n { n.saturating_add(1) } else { n })
    }
}
