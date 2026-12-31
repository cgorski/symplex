//! Extended solving methods on [`Ex`]: general solutions, systems, recurrences, IVPs.
//!
//! This module hosts the 0.2 solving additions:
//!
//! - [`Ex::solve_general`] — full periodic solution families for trig
//!   equations, with a fresh integer parameter.
//! - [`linsolve`] / [`linsolve_matrix`] — symbolic linear systems
//!   (unique, parametric, or inconsistent) via reduced row-echelon form.
//! - [`solve_numeric_system`] — damped Newton iteration for square
//!   nonlinear systems with a symbolic Jacobian.
//! - [`Ex::solve_ode_ivp`] — initial-value problems on top of the
//!   general ODE solver.

use crate::api::context::Context;
use crate::api::eq::Equation;
use crate::api::expr::Ex;
use crate::base::assumptions::Assumption;
use crate::base::dense_f64;
use crate::base::errors::SymplexError;
use crate::base::node::ExprId;
use crate::base::truth::Truth;
use crate::domains::matrix::Matrix;
use crate::num::Rational;

// ═══════════════════════════════════════════════════════════════════════════
// Zero-form conversion
// ═══════════════════════════════════════════════════════════════════════════

/// Types that can be viewed as an equation `expr = 0`.
///
/// Implemented for [`Ex`] (the expression itself is the zero form) and
/// [`Equation`] (`lhs - rhs`), so solver entry points accept either.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::polysys::ZeroForm;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let eq = Equation::new(&x + 1, ctx.int(3));
/// assert_eq!(format!("{}", eq.to_zero_form()), "x - 2");
/// ```
pub trait ZeroForm {
    /// Return the expression that equals zero when the equation holds.
    fn to_zero_form(&self) -> Ex;
}

impl ZeroForm for Ex {
    fn to_zero_form(&self) -> Ex {
        self.clone()
    }
}

impl ZeroForm for Equation {
    fn to_zero_form(&self) -> Ex {
        self.to_expr()
    }
}

impl<T: ZeroForm> ZeroForm for &T {
    fn to_zero_form(&self) -> Ex {
        (*self).to_zero_form()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Linear systems
// ═══════════════════════════════════════════════════════════════════════════

/// Result of solving a linear system with [`linsolve`].
///
/// Values are always given in the order of the `vars` slice passed to the
/// solver.
#[derive(Debug, Clone)]
pub enum LinearSolution {
    /// Exactly one solution: `(variable, value)` pairs.
    Unique(Vec<(Ex, Ex)>),
    /// Infinitely many solutions.  `solution` gives every variable — pivot
    /// variables are expressed in terms of the `free` variables, and each
    /// free variable maps to itself.
    Parametric {
        /// `(variable, value)` pairs for every unknown.
        solution: Vec<(Ex, Ex)>,
        /// The free (parameter) variables, a subset of the unknowns.
        free: Vec<Ex>,
    },
    /// No solution: elimination produced a row `0 = c` with `c ≠ 0`.
    ///
    /// This is reported as a variant rather than an `Err` because it is a
    /// legitimate mathematical outcome; `Err` is reserved for malformed
    /// input (non-linear equations, empty input, shape mismatch).
    Inconsistent,
}

impl LinearSolution {
    /// `true` for [`LinearSolution::Unique`].
    #[must_use]
    #[allow(dead_code)] // public API; reachable once re-exported from lib.rs
    pub fn is_unique(&self) -> bool {
        matches!(self, LinearSolution::Unique(_))
    }

    /// `true` for [`LinearSolution::Inconsistent`].
    #[must_use]
    #[allow(dead_code)] // public API; reachable once re-exported from lib.rs
    pub fn is_inconsistent(&self) -> bool {
        matches!(self, LinearSolution::Inconsistent)
    }

    /// The `(variable, value)` pairs, or `None` if inconsistent.
    #[must_use]
    #[allow(dead_code)] // public API; reachable once re-exported from lib.rs
    pub fn pairs(&self) -> Option<&[(Ex, Ex)]> {
        match self {
            LinearSolution::Unique(p) => Some(p),
            LinearSolution::Parametric { solution, .. } => Some(solution),
            LinearSolution::Inconsistent => None,
        }
    }

    /// Look up the value of a particular variable.
    #[must_use]
    #[allow(dead_code)] // public API; reachable once re-exported from lib.rs
    pub fn get(&self, var: &Ex) -> Option<Ex> {
        self.pairs()?
            .iter()
            .find(|(v, _)| v == var)
            .map(|(_, val)| val.clone())
    }
}

/// Solve a system of linear equations symbolically.
///
/// Each element of `eqs` is either an [`Ex`] (meaning `expr = 0`) or an
/// [`Equation`].  Coefficients may be symbolic; the solver performs
/// reduced row-echelon elimination.  Coefficients that are rational
/// functions of the parameters over `ℚ` or over `ℚ(√2, √3, …, i)` are
/// eliminated exactly (fraction-free over `ℚ(…)[params]` when algebraic
/// numbers occur), so every zero test is exact.  The answer is the
/// **generic** solution, as SymPy's `linsolve`: a pivot that vanishes only
/// for special values of the parameters is taken as nonzero (`a·x = 1`
/// gives `x = 1/a`, not a case split on `a = 0`).  Coefficients with other
/// functions of the parameters fall back to elimination on expressions,
/// where a pivot not recognised as zero is also taken as nonzero.
///
/// Under-determined systems return [`LinearSolution::Parametric`],
/// over-determined but consistent systems return
/// [`LinearSolution::Unique`], and contradictory systems return
/// [`LinearSolution::Inconsistent`].
///
/// Like SymPy's `linsolve` this is the linear algebra of the system over
/// the field of the parameters: the declared assumptions of the unknowns
/// are not checked (`Inconsistent` means the equations contradict each
/// other).  [`solve_system_ex`](crate::polysys::solve_system_ex), like
/// SymPy's `solve`, keeps only the solutions in the declared domains.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if `eqs` or `vars` is empty, or an
/// equation is not linear in the unknowns.
/// [`SymplexError::ComputationFailed`] if elimination leaves an equation
/// `0 = c` whose `c` is neither proved zero nor proved nonzero, so that
/// whether the system is consistent is undecided (`c = Γ(1/3)·Γ(2/3) −
/// 2π/√3`, which is 0 by the reflection formula; up to 0.48 the system was
/// reported `Inconsistent`).
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::polysys::linsolve;
///
/// let ctx = Context::new();
/// let (x, y, a, b) = (ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("a"), ctx.symbol("b"));
/// // a*x + y = 1,  x - y = b
/// let sol = linsolve(&[&a * &x + &y - 1, &x - &y - &b], &[x.clone(), y.clone()]).unwrap();
/// let xv = sol.get(&x).unwrap();
/// // x = (1 + b) / (a + 1)
/// let residual = (&xv * (&a + 1) - (&b + 1)).simplify();
/// assert!(residual.is_zero_structural(), "x = {xv}");
///
/// // Under-determined: x + y = 1
/// let sol = linsolve(&[&x + &y - 1], &[x.clone(), y.clone()]).unwrap();
/// assert!(matches!(sol, symplex::polysys::LinearSolution::Parametric { .. }));
///
/// // Over-determined but consistent (three equations, two unknowns): `Unique`,
/// // not an error.  A contradictory third equation gives `Inconsistent`.
/// use symplex::polysys::LinearSolution;
/// let sol = linsolve(&[&x - 1, &y - 2, &x + &y - 3], &[x.clone(), y.clone()]).unwrap();
/// assert!(matches!(sol, LinearSolution::Unique(_)));
/// let sol = linsolve(&[&x - 1, &y - 2, &x + &y - 4], &[x.clone(), y.clone()]).unwrap();
/// assert!(matches!(sol, LinearSolution::Inconsistent));
/// ```
pub fn linsolve<E: ZeroForm>(eqs: &[E], vars: &[Ex]) -> Result<LinearSolution, SymplexError> {
    let zero_forms: Vec<Ex> = eqs.iter().map(ZeroForm::to_zero_form).collect();
    let result = crate::domains::linalg::linsolve_symbolic(&zero_forms, vars)?;
    Ok(wrap_linear_result(result, vars))
}

/// Convert the backend result into the public enum.
fn wrap_linear_result(
    result: crate::domains::linalg::SymbolicLinearResult,
    vars: &[Ex],
) -> LinearSolution {
    if result.inconsistent {
        return LinearSolution::Inconsistent;
    }
    let solution: Vec<(Ex, Ex)> = vars
        .iter()
        .cloned()
        .zip(result.values.iter().cloned())
        .collect();
    if result.free.is_empty() {
        LinearSolution::Unique(solution)
    } else {
        let free = result.free.iter().map(|&i| vars[i].clone()).collect();
        LinearSolution::Parametric { solution, free }
    }
}

/// Solve `A·x = b` for a coefficient matrix `a` (m×n) and right-hand side
/// `b` (m×1), with symbolic entries allowed.
///
/// The unknowns are named `x1, …, xn` in the context of `a`.  Unlike
/// [`Matrix::solve`], this handles rectangular, singular and inconsistent
/// systems, reporting free variables where appropriate.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if `b` is not a column vector with
/// as many rows as `a`; [`SymplexError::ComputationFailed`] when the
/// consistency of the system is undecided, as for [`linsolve`].
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::polysys::{linsolve_matrix, LinearSolution};
///
/// let ctx = Context::new();
/// let a = matrix![ctx, [1, 1], [1, -1]];
/// let b = Matrix::col_vector(vec![ctx.int(3), ctx.int(1)]).unwrap();
/// match linsolve_matrix(&a, &b).unwrap() {
///     LinearSolution::Unique(pairs) => {
///         assert_eq!(format!("{}", pairs[0].1), "2");
///         assert_eq!(format!("{}", pairs[1].1), "1");
///     }
///     other => panic!("expected unique solution, got {other:?}"),
/// }
/// ```
#[allow(dead_code)] // public API; reachable once re-exported from lib.rs
pub fn linsolve_matrix(a: &Matrix, b: &Matrix) -> Result<LinearSolution, SymplexError> {
    let m = a.nrows();
    let n = a.ncols();
    if b.ncols() != 1 || b.nrows() != m {
        return Err(SymplexError::invalid_argument(
            "linsolve_matrix",
            format!(
                "right-hand side must be {m}×1, got {}×{}",
                b.nrows(),
                b.ncols()
            ),
        ));
    }
    let ctx = a.get(0, 0).context();
    let unknowns: Vec<Ex> = (1..=n).map(|i| ctx.symbol(&format!("x{i}"))).collect();
    let rows: Vec<Vec<Ex>> = (0..m)
        .map(|i| (0..n).map(|j| a.get(i, j).clone()).collect())
        .collect();
    let rhs: Vec<Ex> = (0..m).map(|i| b.get(i, 0).clone()).collect();
    let result = crate::domains::linalg::rref_solve(rows, rhs, &unknowns)?;
    Ok(wrap_linear_result(result, &unknowns))
}

// ═══════════════════════════════════════════════════════════════════════════
// General (periodic) solutions
// ═══════════════════════════════════════════════════════════════════════════

/// Result of [`Ex::solve_general`]: solution families plus the integer
/// parameters they are expressed with.
#[derive(Debug, Clone)]
pub struct GeneralSolution {
    /// Solution expressions.  Families of periodic solutions mention the
    /// symbols in `parameters`; non-periodic solutions do not.
    pub solutions: Vec<Ex>,
    /// Fresh integer-assumed parameter symbols (`n`, `n1`, …) that appear
    /// in `solutions`, then (for a variable with a declared domain) the
    /// fresh nonnegative integer parameter (`k`, `k1`, …) of the families
    /// cut to rays by the domain.  Empty when no periodic family was
    /// produced.
    pub parameters: Vec<Ex>,
}

impl GeneralSolution {
    /// Substitute a concrete integer for every parameter, giving one
    /// representative of each family (a member of the solution set for
    /// `k ≥ 0` when a parameter is declared nonnegative).
    #[must_use]
    pub fn instance(&self, k: i64) -> Vec<Ex> {
        self.solutions
            .iter()
            .map(|s| {
                let mut e = s.clone();
                for p in &self.parameters {
                    e = e.subs_i64(p, k);
                }
                e.eval()
            })
            .collect()
    }
}

/// Create a symbol whose name is not yet used anywhere in the context.
///
/// Tries `base`, then `base1`, `base2`, … and attaches the given
/// assumptions.
pub(crate) fn fresh_symbol(ctx: &Context, base: &str, assumptions: &[Assumption]) -> Ex {
    // `assumptions` are the crate's own constant, consistent lists.
    let declared = assumptions
        .iter()
        .fold(crate::base::assumptions::Assumptions::default(), |a, &x| {
            a.with(x)
        });
    let mut inner = ctx.inner.write();
    let mut name = base.to_string();
    let mut k = 1usize;
    while inner.arena.symbols.get(&name).is_some() {
        name = format!("{base}{k}");
        k += 1;
    }
    let id = inner.declare(&name, declared);
    drop(inner);
    ctx.make_ex(id)
}

impl Ex {
    /// Solve `self = 0` for `var`, returning **general** solution families.
    ///
    /// Unlike [`solve`](Ex::solve), which returns only principal branches,
    /// this expresses periodic solutions with a fresh integer parameter
    /// (`n`, or `n1`, `n2`, … if `n` is already in use), exposed through
    /// [`GeneralSolution::parameters`]:
    ///
    /// - `sin(x) = c` → `asin(c) + 2πn`, `π − asin(c) + 2πn`
    /// - `cos(x) = c` → `±acos(c) + 2πn`
    /// - `tan(x) = c` → `atan(c) + πn`
    ///
    /// Linear arguments (`sin(a·x + b) = c`) and change-of-variable forms
    /// (`sin²x − sin x = 0`) are supported.  Non-periodic equations return
    /// the same solutions as `solve` with an empty parameter list.
    ///
    /// `var` ranges over its declared domain, ℂ for a plain symbol, as in
    /// [`solve`](Ex::solve) and [`solve_as_set`](Ex::solve_as_set), and the
    /// other symbols are taken as declared (a plain `a` may be complex):
    /// `eˣ = −1` gives the family `2nπi + iπ`, `eˣ = 1` the family
    /// `2nπi`, `sin x = 2` the families `asin 2 + 2nπ`, `π − asin 2 +
    /// 2nπ`; for an `x` declared real the first and the last have no
    /// solution and the second is `0`.  Equations whose complex solutions
    /// are not families of this kind are refused (`|x| = 1`, a circle;
    /// `x·eˣ = 1`, the branches `W_k(1)`): declare `x` real for the real
    /// solutions.  Up to 0.49 a plain `x` (and every plain parameter) was
    /// taken real here, unlike in `solve`: `eˣ = −1` had "no solution" and
    /// `eˣ = 1` gave `[0]` as if it were every solution.
    ///
    /// Every member of every family solves the equation.  When some members
    /// of a family are not solutions (poles), the family is split into
    /// sub-families of a multiple period if the equation is periodic
    /// (`sin 3x/sin x = 0`: `π/3, 2π/3, 4π/3, 5π/3 + 2nπ`), and refused
    /// otherwise (`sin(x)/x = 0`: the family `2nπ` would contain `0`;
    /// [`solve_as_set`](Ex::solve_as_set) gives `{n·π} \ {0}`).
    ///
    /// The solutions are those in the declared domain of `var`: a value that
    /// certainly violates one of its assumptions is left out, as in
    /// [`solve`](Ex::solve), and each family is cut to its members in the
    /// domain — all, none, one, or rays in a fresh nonnegative integer
    /// parameter `k` (for a positive `x`, `sin x = 0` gives `2kπ + 2π` and
    /// `2kπ + π`; for a nonzero `x`, `2nπ` without `0` is `2kπ + 2π` and
    /// `−2kπ − 2π`; for an integer `x`, `nπ` is `0`).  A family whose
    /// members in the domain are not decided is refused, and so is a
    /// constant member that is 0 to every precision without being decided,
    /// as by [`solve`](Ex::solve) (one that is exactly 0, `atan(1/2) +
    /// atan(1/3) − π/4`, is decided as 0; up to 0.45 both were kept).  Up
    /// to 0.42 the families ranged over all integers whatever the
    /// assumptions.
    ///
    /// The poles of a `tan` (or `tanh`) at which the expression is 0 are
    /// solutions, as the evaluator and SymPy's `solveset` have it: `1/tan(x)
    /// = 0` at `π/2 + 2nπ, −π/2 + 2nπ`, `cos(2x/3)/(tan(x/2) − 2) = 0` also
    /// at `π + 4nπ, −π + 4nπ`.  Before 0.40 the first was "no solution" and
    /// the second lacked them (also in [`solve`](Ex::solve)).
    ///
    /// # Errors
    ///
    /// Same as [`solve`](Ex::solve): `InfiniteSolutions` for identities,
    /// `NoSolution` for contradictions, `ComputationFailed` when nothing
    /// applies, a family mixes solutions and non-solutions, or its members
    /// in the declared domain of `var` are not decided (above).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let eq = &x.sin() - &ctx.rational(1, 2);
    /// let fam = eq.solve_general(&x).unwrap();
    /// assert_eq!(fam.solutions.len(), 2);
    /// assert_eq!(fam.parameters.len(), 1);
    /// // Every member of every family satisfies the equation.
    /// for k in -2..=2 {
    ///     for s in fam.instance(k) {
    ///         let residual = eq.subs(&x, &s).eval_f64().unwrap();
    ///         assert!(residual.abs() < 1e-12);
    ///     }
    /// }
    ///
    /// // Over ℂ, eˣ = 1 at every 2nπi; for a real x only at 0.
    /// let fam = (&x.exp() - &ctx.int(1)).solve_general(&x).unwrap();
    /// assert_eq!(fam.parameters.len(), 1);
    /// let xr = ctx.symbol_with("xr", &[Assumption::Real]).unwrap();
    /// let fam = (&xr.exp() - &ctx.int(1)).solve_general(&xr).unwrap();
    /// assert_eq!(fam.solutions, vec![ctx.int(0)]);
    /// ```
    pub fn solve_general(&self, var: &Ex) -> Result<GeneralSolution, SymplexError> {
        self.general_solution(var, crate::transforms::solve::solve_general_declared)
    }

    /// [`solve_general`](Ex::solve_general) with `var` taken real (and the
    /// parameters too): the real zeros of a periodic function, for the
    /// crate's searches on the real line (extrema on an interval), which
    /// filter the members they need.
    pub(crate) fn solve_general_real(&self, var: &Ex) -> Result<GeneralSolution, SymplexError> {
        self.general_solution(var, crate::transforms::solve::solve_general)
    }

    /// [`solve_general`](Ex::solve_general) through the general solver
    /// `solver` (`(arena, expr, var, param)`), which fixes the domains.
    fn general_solution(
        &self,
        var: &Ex,
        solver: fn(
            &mut crate::base::arena::Arena,
            ExprId,
            ExprId,
            ExprId,
        ) -> crate::transforms::solve::Solutions,
    ) -> Result<GeneralSolution, SymplexError> {
        let var_id = self.checked_id(var);
        let ctx = self.context();
        let param = fresh_symbol(&ctx, "n", &[Assumption::Integer]);
        let param_id = self.checked_id(&param);

        let outcome = {
            let mut inner = self.inner.write();
            solver(&mut inner.arena, self.raw_id(), var_id, param_id)
        };
        let outcome = {
            let inner = self.inner.read();
            crate::transforms::solve::roots_or_refusal(&inner.arena, outcome)
        };
        // (`Ok` of no roots: nothing found)
        match outcome {
            Ok(solutions) => {
                if solutions.is_empty() {
                    let is_poly = {
                        let inner = self.inner.read();
                        crate::poly::polybridge::expr_to_poly(&inner.arena, self.raw_id(), var_id)
                            .is_some()
                    };
                    if !is_poly {
                        return Err(SymplexError::computation_failed(
                            "solve_general",
                            "expression is not polynomial in the given variable and transcendental solver could not find solutions",
                        ));
                    }
                    return Ok(GeneralSolution {
                        solutions: Vec::new(),
                        parameters: Vec::new(),
                    });
                }
                let solutions: Vec<Ex> =
                    solutions.into_iter().map(|s| self.wrap(s).eval()).collect();
                let (solutions, ray_param) = self.general_in_domain(var, solutions, &param)?;
                let uses_param = solutions.iter().any(|s| s.contains(&param));
                let mut parameters = if uses_param { vec![param] } else { Vec::new() };
                if let Some(k) = ray_param
                    && solutions.iter().any(|s| s.contains(&k))
                {
                    parameters.push(k);
                }
                Ok(GeneralSolution {
                    solutions,
                    parameters,
                })
            }
            Err(crate::transforms::solve::Refusal::Identity) => {
                Err(SymplexError::infinite_solutions(
                    "solve_general",
                    format!("equation is an identity (0 = 0): every value of {var} is a solution"),
                ))
            }
            Err(crate::transforms::solve::Refusal::NoSolution(reason)) => {
                Err(SymplexError::no_solution("solve_general", reason))
            }
            Err(crate::transforms::solve::Refusal::Failed(reason)) => {
                Err(SymplexError::computation_failed("solve_general", reason))
            }
        }
    }
}

impl Ex {
    /// The general solutions `solutions` of `self = 0` restricted to the
    /// declared domain of `var`: the solutions free of `param` that
    /// certainly violate an assumption of `var` are dropped, and each family
    /// is cut to its members in the domain (all, none, one, or rays
    /// `f(n₀ ± k)` in a fresh nonnegative integer parameter `k`, returned
    /// second) — refused when that is not decided.
    fn general_in_domain(
        &self,
        var: &Ex,
        solutions: Vec<Ex>,
        param: &Ex,
    ) -> Result<(Vec<Ex>, Option<Ex>), SymplexError> {
        use crate::transforms::solve::{FamilyInDomain, family_in_domain};
        let var_id = self.checked_id(var);
        let restricted = {
            let inner = self.inner.read();
            crate::transforms::solve::declared_domain(&inner.arena, var_id).is_some()
        };
        if !restricted {
            return Ok((solutions, None));
        }
        let parts: Vec<(ExprId, bool)> = solutions
            .iter()
            .map(|s| (self.checked_id(s), s.contains(param)))
            .collect();
        let k = parts.iter().any(|&(_, fam)| fam).then(|| {
            fresh_symbol(
                &self.context(),
                "k",
                &[Assumption::Integer, Assumption::NonNegative],
            )
        });
        let param_id = self.checked_id(param);
        let k_id = k.as_ref().map(|k| self.checked_id(k));
        let mut kept: Vec<ExprId> = Vec::with_capacity(parts.len());
        {
            let mut inner = self.inner.write();
            let arena = &mut inner.arena;
            for (id, is_family) in parts {
                match (is_family, k_id) {
                    (true, Some(k_id)) => match family_in_domain(arena, var_id, id, param_id, k_id)
                    {
                        FamilyInDomain::All => kept.push(id),
                        FamilyInDomain::Empty => {}
                        FamilyInDomain::Point(m) => kept.push(m),
                        FamilyInDomain::Rays(rays) => kept.extend(rays),
                        FamilyInDomain::Undecided => {
                            let shown = arena.display(id).to_string();
                            let name = arena.display(var_id).to_string();
                            return Err(SymplexError::computation_failed(
                                "solve_general",
                                format!(
                                    "the members of the family {shown} in the declared domain of \
                                     {name} are not decided"
                                ),
                            ));
                        }
                    },
                    // As `solve` does: a member that is exactly 0 is 0, and
                    // one that is 0 to every precision without being
                    // decided is refused (up to 0.45 it was kept: `x −
                    // atan(1/2) − atan(1/3) + π/4` for a positive `x` gave
                    // the member `atan(1/2) + atan(1/3) − π/4`, which is 0).
                    _ => {
                        use crate::transforms::solve::retain_admissible;
                        let admissible =
                            retain_admissible(arena, var_id, vec![id]).or_else(|reason| {
                                match exact_zero_members(arena, var_id, vec![id])[..] {
                                    [zero] if zero != id => {
                                        retain_admissible(arena, var_id, vec![zero])
                                    }
                                    _ => Err(reason),
                                }
                            });
                        match admissible {
                            Ok(admissible) => kept.extend(admissible),
                            Err(reason) => {
                                return Err(SymplexError::computation_failed(
                                    "solve_general",
                                    reason,
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok((kept.into_iter().map(|id| self.wrap(id)).collect(), k))
    }
}

/// The solutions `ids` with each constant that is exactly 0 without being
/// written 0 (`atan(1/2) + atan(1/3) − π/4`, `cos(π/16) − √(2 + √(2 +
/// √2))/2`: the zero tests of `eval`,
/// [`constant_zero_decision`](crate::transforms::eval::constant_zero_decision))
/// replaced by `0`, which the declared domain of `var` decides.  Only a
/// value whose `f64` evaluation is within `10⁻¹⁰` of 0 is tested.  The
/// list unchanged for an unrestricted `var`.
pub(crate) fn exact_zero_members(
    arena: &mut crate::base::arena::Arena,
    var: ExprId,
    ids: Vec<ExprId>,
) -> Vec<ExprId> {
    if crate::transforms::solve::declared_domain(arena, var).is_none() {
        return ids;
    }
    ids.into_iter()
        .map(|id| crate::transforms::solve::exact_zero_form(arena, id))
        .collect()
}

// ═══════════════════════════════════════════════════════════════════════════
// Numeric multivariate solving (Newton)
// ═══════════════════════════════════════════════════════════════════════════

/// Options for [`solve_numeric_system_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code)] // public API; reachable once re-exported from lib.rs
pub struct NewtonOpts {
    /// Convergence threshold on the residual norm `‖F(x)‖∞`.
    pub tol: f64,
    /// Maximum number of Newton iterations.
    pub max_iter: usize,
    /// Enable backtracking line search (halve the step until the residual
    /// decreases).  Disable for pure Newton steps.
    pub damping: bool,
}

impl Default for NewtonOpts {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            max_iter: 100,
            damping: true,
        }
    }
}

/// Callable scalar function of `k` variables, compiled when possible and
/// falling back to exact substitution + `eval_f64` otherwise.
enum Evaluator {
    Compiled(crate::output::lambdify::CompiledFn),
    Symbolic(Ex, Vec<Ex>),
}

impl Evaluator {
    fn new(expr: &Ex, vars: &[Ex], names: &[&str]) -> Self {
        match expr.compile(names) {
            Ok(f) => Evaluator::Compiled(f),
            Err(_) => Evaluator::Symbolic(expr.clone(), vars.to_vec()),
        }
    }

    fn call(&self, x: &[f64]) -> Result<f64, SymplexError> {
        match self {
            Evaluator::Compiled(f) => Ok(f.call(x)),
            Evaluator::Symbolic(expr, vars) => {
                let mut e = expr.clone();
                for (v, &xv) in vars.iter().zip(x) {
                    let val = float_to_ex(v, xv)?;
                    e = e.subs(v, &val);
                }
                e.eval_f64()
            }
        }
    }
}

/// Exact rational literal for an `f64` (dyadic), in the context of `like`.
fn float_to_ex(like: &Ex, x: f64) -> Result<Ex, SymplexError> {
    let r = Rational::from_f64_exact(x).ok_or_else(|| {
        SymplexError::computation_failed(
            "solve_numeric_system",
            format!("non-finite value {x} encountered"),
        )
    })?;
    let mut inner = like.inner.write();
    let nid = inner.arena.intern_num(r);
    let id = inner.arena.intern(crate::base::node::ExprNode::Num(nid));
    drop(inner);
    Ok(like.wrap(id))
}

/// Solve the dense linear system `a·x = b` with partial pivoting
/// ([`dense_f64::solve_partial_pivot`]).  Returns `None` if the matrix is
/// numerically singular or has a non-finite entry.
fn gauss_solve(a: Vec<Vec<f64>>, b: Vec<f64>) -> Option<Vec<f64>> {
    let flat = dense_f64::flatten(&a);
    if flat.iter().any(|v| !v.is_finite()) {
        return None;
    }
    dense_f64::solve_partial_pivot(&flat, b.len(), &b)
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, &x| m.max(x.abs()))
}

/// Newton's method for the square nonlinear system `eqs = 0` in `vars`,
/// starting from `x0`, with default options (`tol = 1e-12`,
/// `max_iter = 100`, damping on).
///
/// See [`solve_numeric_system_with`].
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::polysys::solve_numeric_system;
///
/// let ctx = Context::new();
/// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
/// // Intersection of the unit circle with y = x, near (1, 1)
/// let eqs = [&x.powi(2) + &y.powi(2) - 1, &y - &x];
/// let sol = solve_numeric_system(&eqs, &[x, y], &[1.0, 1.0]).unwrap();
/// let r = std::f64::consts::FRAC_1_SQRT_2;
/// assert!((sol[0] - r).abs() < 1e-10 && (sol[1] - r).abs() < 1e-10);
/// ```
#[allow(dead_code)] // public API; reachable once re-exported from lib.rs
pub fn solve_numeric_system(eqs: &[Ex], vars: &[Ex], x0: &[f64]) -> Result<Vec<f64>, SymplexError> {
    solve_numeric_system_with(eqs, vars, x0, &NewtonOpts::default())
}

/// Newton's method with explicit [`NewtonOpts`].
///
/// The Jacobian is computed symbolically ([`crate::matrix::jacobian`]) and
/// compiled to native closures where possible.  Each step solves
/// `J·Δ = −F` by Gaussian elimination with partial pivoting; with
/// `damping` on, the step is halved until the residual norm decreases.
///
/// # Errors
///
/// - [`SymplexError::InvalidArgument`] if the system is not square or
///   `x0` has the wrong length.
/// - [`SymplexError::ComputationFailed`] if the Jacobian becomes singular
///   or the iteration does not converge within `max_iter` steps; the
///   message reports the final residual norm and iterate.  Also when the
///   point it converges to is certainly outside the declared domain of an
///   unknown (a negative value for a positive symbol, a value at a
///   distance above `10⁻⁶` from the integers for an integer one, …): up
///   to 0.42 that point was returned (`x² = 4` from `x₀ = −1` gave `−2` for
///   a positive `x`).
#[allow(dead_code)] // public API; reachable once re-exported from lib.rs
pub fn solve_numeric_system_with(
    eqs: &[Ex],
    vars: &[Ex],
    x0: &[f64],
    opts: &NewtonOpts,
) -> Result<Vec<f64>, SymplexError> {
    let x = newton_system(eqs, vars, x0, opts)?;
    for (v, &value) in vars.iter().zip(&x) {
        let declared = {
            let inner = v.inner.read();
            crate::transforms::solve::declared_domain(&inner.arena, v.raw_id())
        };
        if let Some(why) = declared.and_then(|a| numeric_violation(&a, value)) {
            return Err(SymplexError::computation_failed(
                "solve_numeric_system",
                format!(
                    "Newton's method converged to {v} = {value}, which is not {why} as \
                     declared; try another starting point"
                ),
            ));
        }
    }
    Ok(x)
}

/// The declared property a computed `f64` value certainly lacks (beyond a
/// relative tolerance of `10⁻⁹` for signs, `10⁻⁶` for integrality), if any.
/// (The value is a Newton iterate, an approximation by contract; the
/// tolerances only decide when to refuse it.)
pub(crate) fn numeric_violation(
    a: &crate::base::assumptions::Assumptions,
    v: f64,
) -> Option<&'static str> {
    use crate::base::assumptions::Props;
    let holds = |p: Props| Truth::from(a.query(p)).is_true();
    let tol = 1e-9 * v.abs().max(1.0);
    let r = v.round();
    let off_integer = (v - r).abs() > 1e-6 * v.abs().max(1.0);
    let r_int = (r.abs() < 9.0e15).then_some(r as i64);
    let is_prime = |n: i64| n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| n % d != 0);
    if holds(Props::POSITIVE) && v < -tol {
        Some("positive")
    } else if holds(Props::NEGATIVE) && v > tol {
        Some("negative")
    } else if holds(Props::NONNEGATIVE) && v < -tol {
        Some("nonnegative")
    } else if holds(Props::NONPOSITIVE) && v > tol {
        Some("nonpositive")
    } else if holds(Props::INTEGER) && off_integer {
        Some("an integer")
    } else if holds(Props::EVEN) && r_int.is_some_and(|n| n % 2 != 0) {
        Some("even")
    } else if holds(Props::ODD) && r_int.is_some_and(|n| n % 2 == 0) {
        Some("odd")
    } else if holds(Props::PRIME) && r_int.is_some_and(|n| n.abs() < 1 << 40 && !is_prime(n)) {
        Some("prime")
    } else {
        None
    }
}

/// The Newton iteration of [`solve_numeric_system_with`].
fn newton_system(
    eqs: &[Ex],
    vars: &[Ex],
    x0: &[f64],
    opts: &NewtonOpts,
) -> Result<Vec<f64>, SymplexError> {
    let n = vars.len();
    if n == 0 || eqs.len() != n {
        return Err(SymplexError::invalid_argument(
            "solve_numeric_system",
            format!(
                "system must be square and non-empty: {} equations, {} unknowns",
                eqs.len(),
                n
            ),
        ));
    }
    if x0.len() != n {
        return Err(SymplexError::invalid_argument(
            "solve_numeric_system",
            format!("initial guess has {} entries, expected {n}", x0.len()),
        ));
    }
    for v in vars {
        let _ = eqs[0].checked_id(v);
    }
    for e in eqs {
        let _ = eqs[0].checked_id(e);
    }

    let names: Vec<String> = vars.iter().map(|v| format!("{v}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();

    let f_refs: Vec<&Ex> = eqs.iter().collect();
    let v_refs: Vec<&Ex> = vars.iter().collect();
    let jac = crate::domains::matrix::jacobian(&f_refs, &v_refs)?;

    let f_eval: Vec<Evaluator> = eqs
        .iter()
        .map(|e| Evaluator::new(e, vars, &name_refs))
        .collect();
    let j_eval: Vec<Vec<Evaluator>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| Evaluator::new(jac.get(i, j), vars, &name_refs))
                .collect()
        })
        .collect();

    let residual = |x: &[f64]| -> Result<Vec<f64>, SymplexError> {
        f_eval.iter().map(|f| f.call(x)).collect()
    };

    let mut x = x0.to_vec();
    let mut fx = residual(&x)?;
    let mut norm = inf_norm(&fx);

    for _iter in 0..opts.max_iter {
        if norm < opts.tol {
            return Ok(x);
        }
        if !norm.is_finite() {
            break;
        }
        let mut jm = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                jm[i][j] = j_eval[i][j].call(&x)?;
            }
        }
        let neg_f: Vec<f64> = fx.iter().map(|v| -v).collect();
        let dx = match gauss_solve(jm, neg_f) {
            Some(d) => d,
            None => {
                return Err(SymplexError::computation_failed(
                    "solve_numeric_system",
                    format!("Jacobian is singular at x = {x:?} (residual norm {norm:.3e})"),
                ));
            }
        };

        // Backtracking line search (steers the iteration only).
        let mut step = 1.0;
        loop {
            let x_new: Vec<f64> = x.iter().zip(&dx).map(|(a, d)| a + step * d).collect();
            let f_new = residual(&x_new)?;
            let norm_new = inf_norm(&f_new);
            if !opts.damping || norm_new < norm || step < 1e-10 {
                x = x_new;
                fx = f_new;
                norm = norm_new;
                break;
            }
            step *= 0.5;
        }
    }

    if norm < opts.tol {
        return Ok(x);
    }
    Err(SymplexError::computation_failed(
        "solve_numeric_system",
        format!(
            "did not converge within {} iterations: residual norm {norm:.3e} at x = {x:?}",
            opts.max_iter
        ),
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// ODE initial-value problems
// ═══════════════════════════════════════════════════════════════════════════

/// One initial condition of an ODE initial-value problem:
/// **`y^(order)(x) = value`**, i.e. the `order`-th derivative of the
/// unknown function, evaluated at the point `x`, equals `value`.
///
/// `order = 0` is the plain `y(x) = value`.  Used by
/// [`Ex::solve_ode_ivp`].
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// // y'(0) = 1
/// let ic = InitialCondition { order: 1, x: ctx.int(0), value: ctx.int(1) };
/// assert_eq!(ic.order, 1);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct InitialCondition {
    /// Derivative order `k` of the condition `y^(k)(x) = value`.
    pub order: usize,
    /// The point at which the derivative is prescribed.
    pub x: Ex,
    /// The prescribed value of `y^(order)` at `x`.
    pub value: Ex,
}

impl Ex {
    /// Solve the ODE `self = 0` for `func(var)` subject to initial
    /// conditions.
    ///
    /// The unknown is written `y(x)`, or as a plain symbol `y`; see
    /// [`solve_ode`](Ex::solve_ode) for the two forms.
    ///
    /// Each [`InitialCondition`] `{ order: k, x: x0, value }` means
    /// `d^k func / d var^k (x0) = value` (`k = 0` is `func(x0) = value`).
    /// The general solution is found with [`solve_ode`](Ex::solve_ode),
    /// then the integration constants `C1, C2, …` are determined by
    /// substituting the conditions and solving the resulting (usually
    /// linear) system with [`linsolve`]; a system nonlinear in the constants
    /// is solved in triangular order (the condition with the fewest
    /// constants first), trying every root, and a fit is kept only if the
    /// ODE holds at the initial points.  Where the equation has a root or an
    /// absolute value of the unknown and a parameter, that is tried for values
    /// of the parameters that their declarations allow, and a fit that fails
    /// for one with a real solution is not returned (`y′ = y·|y|`, `y(0) = c`
    /// needs the sign of `c`).  When no family meets the conditions and the
    /// constant with the initial value solves the equation, it is the answer
    /// (`y′ = y²`, `y(0) = 0`).  When the general solution has
    /// several families ([`solve_ode_all`](Ex::solve_ode_all)) the first on
    /// which the conditions can be met is used (`y′ = y³`, `y(0) = −1` is on
    /// `−(C1 − 2x)^(−1/2)`).  Constants not pinned down by the conditions
    /// remain in the result.  With every condition at one point `x₀ ≠ 0`,
    /// a family `yₚ + Σ Cᵢ·φᵢ(x)` whose translate `yₚ + Σ Cᵢ·φᵢ(x − x₀)`
    /// still solves the equation (constant coefficients) is fitted in that
    /// form: `y″ + y = 0`, `y(1) = 1`, `y′(1) = 2` gives
    /// `cos(x − 1) + 2·sin(x − 1)`; a Cauchy–Euler family with `x₀ > 0` in
    /// the form `φᵢ(x/x₀)` (`cos(ln(3x))` for `x₀ = 1/3`).  A
    /// constant-coefficient equation whose characteristic polynomial is
    /// square-free with roots in Cardano's radicals or `RootOf`
    /// (`y‴ + y″ + 2y = 0`, `y⁽⁵⁾ − y′ + y = 0`) with the conditions
    /// `y(x₀), …, y⁽ⁿ⁻¹⁾(x₀)` is fitted exactly by the Lagrange form of the
    /// inverse Vandermonde matrix.
    ///
    /// # Errors
    ///
    /// - [`SymplexError::InvalidArgument`] if the equation has the unknown
    ///   in a form that [`solve_ode`](Ex::solve_ode) refuses, or a condition
    ///   contains it; the reason says what to write.
    /// - [`SymplexError::ComputationFailed`] if the ODE cannot be solved
    ///   or the constants cannot be determined.
    /// - [`SymplexError::NoSolution`] if the initial conditions are
    ///   contradictory.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let y = ctx.function("y")?.apply(&[&x]);
    /// // y''(x) + y(x) = 0, y(0) = 0, y'(0) = 1  →  y = sin(x)
    /// let ode = &y.diff(&x).diff(&x) + &y;
    /// let sol = ode
    ///     .solve_ode_ivp(
    ///         &y,
    ///         &x,
    ///         &[
    ///             InitialCondition { order: 0, x: ctx.int(0), value: ctx.int(0) },
    ///             InitialCondition { order: 1, x: ctx.int(0), value: ctx.int(1) },
    ///         ],
    ///     )?;
    /// assert_eq!(format!("{}", sol.simplify()), "sin(x)");
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn solve_ode_ivp(
        &self,
        func: &Ex,
        var: &Ex,
        ics: &[InitialCondition],
    ) -> Result<Ex, SymplexError> {
        let given: Vec<ExprId> = ics
            .iter()
            .flat_map(|ic| [self.checked_id(&ic.x), self.checked_id(&ic.value)])
            .collect();
        let posed = self.pose_ode(func, var, &given, "solve_ode_ivp")?;
        let ics: Vec<InitialCondition> = ics
            .iter()
            .zip(posed.given.as_chunks::<2>().0)
            .map(|(ic, &[x, value])| InitialCondition {
                order: ic.order,
                x: self.wrap(x),
                value: self.wrap(value),
            })
            .collect();
        let solution = self.wrap(posed.equation).solve_posed_ivp(&posed, &ics)?;
        Ok(self.written(&posed, &solution))
    }

    /// [`solve_ode_ivp`](Ex::solve_ode_ivp) of the equation `self = 0` in the
    /// form of the engines, `posed`; so is the solution.
    fn solve_posed_ivp(
        &self,
        posed: &crate::calculus::ode::Posed,
        ics: &[InitialCondition],
    ) -> Result<Ex, SymplexError> {
        let (func, var) = (&self.wrap(posed.func), &self.wrap(posed.var));
        // Every family failed: a constant with the values of the conditions,
        // where it solves the equation (`y′ = y·ln y`, `y(0) = 1`).
        let constant = || constant_solution(self, func, var, ics);
        let (families, constants) = match self.ode_families(posed, "solve_ode_ivp") {
            Ok(found) => found,
            Err(e) => return constant().ok_or(e),
        };
        // A fitted candidate is taken only when its residual at the initial
        // points is proved 0 there, or it solves the equation identically
        // (`check_ode_solution` proves that by identities only, among them
        // `e^{W(z)} = z/W(z)`; at a point where every part is finite the
        // residual is then 0).  With parameters in the equation there is
        // nothing to prove at a point: it is taken when no values of them
        // refute it.
        let refuted_at: std::cell::RefCell<Option<String>> = std::cell::RefCell::new(None);
        let accept = |candidate: &Ex| {
            if let Some(values) = fails_for_parameters(self, candidate, func, var, &constants, ics)
            {
                refuted_at.borrow_mut().get_or_insert_with(|| {
                    format!(
                        "the fitted solution {} does not satisfy the equation for {values}; the \
                         signs of the parameters can be declared",
                        self.written(posed, candidate)
                    )
                });
                return Truth::False;
            }
            match ode_holds_at(self, candidate, func, var, ics) {
                Truth::Unknown if self.check_ode_solution(candidate, func, var) => Truth::True,
                decided => decided,
            }
        };
        // Lagrange's formula for a linear equation with constant
        // coefficients is exact by construction (the unique solution of the
        // linear problem, from the exact characteristic roots): the check is
        // a guard that rejects it on a certified nonzero residual only (its
        // `RootOf` residuals are rarely decided, and proving them took
        // minutes).
        if let Some(sol) = linear_cc_lagrange_ivp(self, func, var, ics)
            && !ode_holds_at(self, &sol, func, var, ics).is_false()
        {
            return Ok(sol);
        }
        let mut last_error: Option<SymplexError> = None;
        for general in &families {
            if let Some(shifted) = translated_family(self, general, &constants, func, var, ics)
                && let Ok(sol) = apply_initial_conditions(
                    &shifted,
                    &constants,
                    var,
                    ics,
                    "solve_ode_ivp",
                    &accept,
                )
            {
                return Ok(sol);
            }
            if general.has_unevaluated() {
                last_error = Some(SymplexError::computation_failed(
                    "solve_ode_ivp",
                    format!(
                        "general solution contains unevaluated forms: {}",
                        self.written(posed, general)
                    ),
                ));
                continue;
            }
            // Implicit solutions (still mentioning `func`) cannot be fitted.
            if general.contains(func) {
                last_error = Some(SymplexError::computation_failed(
                    "solve_ode_ivp",
                    format!(
                        "general solution is implicit in {}: {}",
                        self.written(posed, func),
                        self.written(posed, general)
                    ),
                ));
                continue;
            }
            match apply_initial_conditions(general, &constants, var, ics, "solve_ode_ivp", &accept)
            {
                Ok(sol) => return Ok(sol),
                Err(e) => last_error = Some(e),
            }
        }
        if let Some(sol) = constant() {
            return Ok(sol);
        }
        if let Some(reason) = refuted_at.into_inner() {
            return Err(SymplexError::computation_failed("solve_ode_ivp", reason));
        }
        Err(last_error.unwrap_or_else(|| {
            SymplexError::computation_failed(
                "solve_ode_ivp",
                "could not find the general solution of the ODE",
            )
        }))
    }

    /// Every family of the general solution of the ODE `self = 0` for
    /// `func(var)`: SymPy's list of solutions.  [`solve_ode`](Ex::solve_ode)
    /// returns the first; together they are the complete set (`y′ = y³` has
    /// `(C1 − 2x)^(−1/2)` and `−(C1 − 2x)^(−1/2)`, `y″ = y′³` has
    /// `C2 ∓ √(C1 − 2x)`).  An implicit family still contains `func` (its
    /// zero set is the family; see [`solve_ode`](Ex::solve_ode)).  Where
    /// `solve_ode` returns the implicit solution because each explicit one
    /// holds for one sign of the unknown, these are the explicit ones
    /// (`y′ = y·|y|`: `1/(−C1 − x)` where it is positive, `1/(C1 + x)`
    /// where it is negative).  The unknown is written `y(x)` or `y`, as there.
    ///
    /// # Errors
    ///
    /// - [`SymplexError::ComputationFailed`] if the ODE cannot be solved or
    ///   its solution contains unevaluated forms.
    /// - [`SymplexError::InvalidArgument`] if the equation has the unknown in
    ///   a form that [`solve_ode`](Ex::solve_ode) refuses; the reason says
    ///   what to write.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let y = ctx.apply("y", &[&x]).unwrap();
    /// // y'(x) = y(x)³: y = ±(C1 − 2x)^(−1/2)
    /// let ode = &y.diff(&x) - &y.powi(3);
    /// let all = ode.solve_ode_all(&y, &x).unwrap();
    /// assert_eq!(all.len(), 2);
    /// assert!(all.iter().all(|s| ode.check_ode_solution(s, &y, &x)));
    /// assert_eq!(all[1], -&all[0]);
    /// ```
    pub fn solve_ode_all(&self, func: &Ex, var: &Ex) -> Result<Vec<Ex>, SymplexError> {
        let posed = self.pose_ode(func, var, &[], "solve_ode_all")?;
        let (mut families, _) = self.ode_families(&posed, "solve_ode_all")?;
        // An implicit solution with its explicit families: these, when every
        // sign of the unknown has one.
        if families.len() > 2 && families[0].contains(&self.wrap(posed.func)) {
            families.remove(0);
        } else if families.len() == 2 && families[0].contains(&self.wrap(posed.func)) {
            families.truncate(1);
        }
        let families: Vec<Ex> = families.iter().map(|f| self.written(&posed, f)).collect();
        if let Some(bad) = families.iter().find(|f| f.has_unevaluated()) {
            return Err(SymplexError::computation_failed(
                "solve_ode_all",
                format!("general solution contains unevaluated forms: {bad}"),
            ));
        }
        Ok(families)
    }

    /// The ODE `self = 0` for `func(var)` and the `given` expressions, all
    /// in the form of the engines (see [`Posed`](crate::calculus::ode::Posed)).
    pub(crate) fn pose_ode(
        &self,
        func: &Ex,
        var: &Ex,
        given: &[ExprId],
        operation: &'static str,
    ) -> Result<crate::calculus::ode::Posed, SymplexError> {
        let func_id = self.checked_id(func);
        let var_id = self.checked_id(var);
        let mut inner = self.inner.write();
        let arena = &mut inner.arena;
        crate::calculus::ode::Posed::new(arena, self.raw_id(), func_id, var_id, given).map_err(
            |refused| {
                let reason = ode_refusal(arena, refused, func_id, var_id);
                SymplexError::invalid_argument(operation, reason)
            },
        )
    }

    /// The answer `e` of an engine as the caller of `posed` writes it.
    pub(crate) fn written(&self, posed: &crate::calculus::ode::Posed, e: &Ex) -> Ex {
        let id = posed.written(&mut self.inner.write().arena, e.raw_id());
        self.wrap(id)
    }

    /// The families of the general solution (`solution`, then `branches`)
    /// and the integration constants, in the form of the engines.
    fn ode_families(
        &self,
        posed: &crate::calculus::ode::Posed,
        operation: &'static str,
    ) -> Result<(Vec<Ex>, Vec<Ex>), SymplexError> {
        let mut inner = self.inner.write();
        let Some(res) =
            crate::calculus::ode::dsolve(&mut inner.arena, posed.equation, posed.func, posed.var)
        else {
            return Err(SymplexError::computation_failed(
                operation,
                "could not find the general solution of the ODE",
            ));
        };
        drop(inner);
        let families = std::iter::once(res.solution)
            .chain(res.branches)
            .map(|id| self.wrap(id))
            .collect();
        let constants = res.constants.into_iter().map(|c| self.wrap(c)).collect();
        Ok((families, constants))
    }
}

/// `refused` in words that say what to write, for an equation whose unknown
/// was given as `func` and its variable as `var`.
fn ode_refusal(
    arena: &crate::base::arena::Arena,
    refused: crate::calculus::ode::Refused,
    func: ExprId,
    var: ExprId,
) -> String {
    use crate::base::node::ExprNode;
    use crate::calculus::ode::Refused;
    let text = |e: ExprId| crate::output::display::format_expr(arena, e);
    let (given, x) = (text(func), text(var));
    let y = match arena.node(func) {
        ExprNode::Symbol(name) | ExprNode::Apply(name, _) => arena.symbols.name(*name),
        _ => given.as_str(),
    };
    match refused {
        Refused::Variable => format!("the variable must be a symbol, not `{x}`"),
        Refused::UnknownOfSeveral => format!(
            "`{given}` is a function of several variables, and an equation for it a partial \
             differential equation; an ordinary one has an unknown of one variable, `{y}({x})`"
        ),
        Refused::UnknownOfAnother => format!(
            "the unknown `{given}` is not a function of the variable `{x}`: write `{y}({x})`"
        ),
        Refused::Mixed => format!(
            "the equation has both the symbol `{y}` and `{y}({x})`: write the unknown in one way, \
             `{y}({x})` everywhere (a parameter named `{y}` needs another name)"
        ),
        Refused::SymbolInEquation => format!(
            "the equation has the symbol `{y}`, the unknown is given as `{given}`: write \
             `{given}` in the equation, or give `{y}` as the unknown"
        ),
        Refused::ApplicationInEquation => format!(
            "the equation has `{y}({x})`, the unknown is given as the symbol `{y}`: give \
             `{y}({x})` as the unknown"
        ),
        Refused::At(at) if crate::base::walk::has_free_var(arena, at, var) => format!(
            "the equation has the unknown at `{0}`, `{y}({0})`: a delay or functional equation, \
             not an ordinary differential equation, which has `{y}({x})` only",
            text(at)
        ),
        Refused::At(at) if matches!(arena.node(at), ExprNode::Symbol(_)) => format!(
            "the equation has `{y}({0})`, and its variable is `{x}`: write `{y}({x})`, or solve \
             with respect to `{0}`",
            text(at)
        ),
        Refused::At(at) => format!(
            "the equation has the unknown at the point `{0}`, `{y}({0})`: give values at a point \
             as initial conditions (`solve_ode_ivp`), or write a symbol for the constant",
            text(at)
        ),
        Refused::OfSeveral(application) => format!(
            "the equation has `{}`; the unknown of an ordinary differential equation is a \
             function of one variable, `{y}({x})`",
            text(application)
        ),
        Refused::Derivative(derivative) => format!(
            "the equation has `{}`; it may contain the derivatives of `{given}` with respect to \
             `{x}` only",
            text(derivative)
        ),
        Refused::Inside(node) => {
            let place = match arena.node(node) {
                ExprNode::Integral(..) | ExprNode::DefiniteIntegral(..) => {
                    "an integral (an integral equation: differentiate it first)"
                }
                ExprNode::Sum(..) => "a sum",
                ExprNode::Product_(..) => "a product over an index",
                ExprNode::Limit(..) => "a limit",
                ExprNode::LaplaceTransform(..) | ExprNode::InverseLaplaceTransform(..) => {
                    "an integral transform"
                }
                _ => "an unevaluated expression",
            };
            format!(
                "`{given}` stands inside {place}; an ordinary differential equation has the \
                 unknown and its derivatives outside of it"
            )
        }
        Refused::NotTaken => format!(
            "a derivative of an expression in `{given}` cannot be taken: write the equation with \
             the derivatives of `{given}` itself"
        ),
        Refused::Given(value) => format!(
            "the given expression `{}` contains the unknown `{given}` (a parameter of that name \
             needs another name)",
            text(value)
        ),
    }
}

/// Highest derivative order [`ode_holds_at`] looks for.
const MAX_ODE_ORDER: usize = 12;

/// The general solution `yₚ + Σ Cᵢ·φᵢ(x)` rewritten as
/// `yₚ + Σ Cᵢ·φᵢ(x − x₀)` when every condition is at the same point
/// `x₀ ≠ 0` and some `φᵢ(x₀)` is not rational, provided the rewritten
/// family still solves the equation (constant-coefficient homogeneous
/// parts are translation invariant; `check_ode_solution` decides, and the
/// translates of independent `φᵢ` are independent).  The conditions
/// then meet the matrix `φᵢ⁽ᵏ⁾(0)` of algebraic numbers instead of
/// `cos(1/3)`, `e^{−1/6}·sin(√3/6)`, …, whose symbolic elimination took
/// minutes at order 4 (`y⁴ + y‴ + 2y″ + y′ + y = e^{2x}` with conditions
/// at `1/3`).  `None` when the shape does not apply.
fn translated_family(
    ode: &Ex,
    general: &Ex,
    constants: &[Ex],
    func: &Ex,
    var: &Ex,
    ics: &[InitialCondition],
) -> Option<Ex> {
    let x0 = &ics.first()?.x;
    if ics.iter().any(|ic| ic.x != *x0) || x0.eval().is_zero_structural() || general.contains(func)
    {
        return None;
    }
    let present: Vec<&Ex> = constants.iter().filter(|c| general.contains(c)).collect();
    if present.is_empty() {
        return None;
    }
    let ctx = general.context();
    let mut particular = general.clone();
    for c in &present {
        particular = particular.subs(c, &ctx.zero());
    }
    let particular = particular.eval();
    let mut modes: Vec<Ex> = Vec::with_capacity(present.len());
    let mut all_rational = true;
    for c in &present {
        // Affine in the constants: each ∂/∂Cᵢ is free of all of them.
        let phi = general.diff(c).eval();
        if present.iter().any(|d| phi.contains(d)) {
            return None;
        }
        if all_rational {
            let at = phi.subs(var, x0).eval();
            all_rational = at.as_rational().is_some();
        }
        modes.push(phi);
    }
    if all_rational {
        return None;
    }
    // A Cauchy–Euler equation maps homogeneous solutions to homogeneous
    // solutions under `x → x/x₀`: the conditions at `x₀ > 0` then meet
    // `φᵢ(1)` and its derivatives (`ln 1 = 0`) instead of `cos(ln(1/3))`, …
    // (the fourth-order `x⁴y⁗ + 2x³y‴ − 2xy′ + 4y = 0` with conditions at
    // `1/3` took 7 s).
    if x0.as_rational().is_some_and(|q| q.is_positive()) && is_cauchy_euler(ode, func, var) {
        let scale = var / x0;
        let mut scaled = particular;
        for (c, phi) in present.iter().zip(&modes) {
            scaled = &scaled + &(*c * &phi.subs(var, &scale));
        }
        return Some(scaled);
    }
    let shift = var - x0;
    let mut shifted = particular;
    for (c, phi) in present.iter().zip(&modes) {
        shifted = &shifted + &(*c * &phi.subs(var, &shift));
    }
    // A linear equation with coefficients free of `var` maps homogeneous
    // solutions to homogeneous solutions under translation: no check
    // needed (it failed on Cardano's roots of `r³ + r² + 2`, and the
    // untranslated fit at `x₀ = 1/3` took 27 s).
    (is_linear_autonomous(ode, func, var) || ode.check_ode_solution(&shifted, func, var))
        .then_some(shifted)
}

/// Is the ODE `ode = 0` a Cauchy–Euler equation (see
/// [`crate::calculus::ode::is_cauchy_euler`])?
fn is_cauchy_euler(ode: &Ex, func: &Ex, var: &Ex) -> bool {
    let func_id = ode.checked_id(func);
    let var_id = ode.checked_id(var);
    let mut inner = ode.inner.write();
    crate::calculus::ode::is_cauchy_euler(&mut inner.arena, ode.raw_id(), func_id, var_id)
}

/// Is the ODE `ode = 0` linear in `func` with coefficients free of `var`
/// (see [`crate::calculus::ode::is_linear_autonomous`])?
fn is_linear_autonomous(ode: &Ex, func: &Ex, var: &Ex) -> bool {
    let func_id = ode.checked_id(func);
    let var_id = ode.checked_id(var);
    let mut inner = ode.inner.write();
    crate::calculus::ode::is_linear_autonomous(&mut inner.arena, ode.raw_id(), func_id, var_id)
}

/// [`crate::calculus::ode::linear_cc_ivp_lagrange`] for conditions on
/// `y, y′, …, y⁽ⁿ⁻¹⁾` (each once) at one point: the exact fit of a
/// constant-coefficient family whose modes have Cardano or `RootOf`
/// exponents.  `None` when the conditions or the equation have another
/// shape.
fn linear_cc_lagrange_ivp(ode: &Ex, func: &Ex, var: &Ex, ics: &[InitialCondition]) -> Option<Ex> {
    let x0 = &ics.first()?.x;
    if ics.iter().any(|ic| ic.x != *x0) {
        return None;
    }
    let mut values: Vec<Option<&Ex>> = vec![None; ics.len()];
    for ic in ics {
        let slot = values.get_mut(ic.order)?;
        if slot.replace(&ic.value).is_some() {
            return None;
        }
    }
    let values: Vec<&Ex> = values.into_iter().collect::<Option<_>>()?;
    let func_id = ode.checked_id(func);
    let var_id = ode.checked_id(var);
    let x0_id = ode.checked_id(x0);
    let value_ids: Vec<_> = values.iter().map(|v| ode.checked_id(v)).collect();
    let mut inner = ode.inner.write();
    let sol = crate::calculus::ode::linear_cc_ivp_lagrange(
        &mut inner.arena,
        ode.raw_id(),
        func_id,
        var_id,
        x0_id,
        &value_ids,
    )?;
    drop(inner);
    Some(ode.wrap(sol))
}

/// The unknown `func` with its formal derivatives, and `candidate` with its
/// derivatives up to the highest order in the ODE `ode = 0`.
fn ode_derivatives(ode: &Ex, candidate: &Ex, func: &Ex, var: &Ex) -> (Vec<Ex>, Vec<Ex>) {
    let mut chain = vec![func.clone()];
    let mut max_order = 0;
    for k in 1..=MAX_ODE_ORDER {
        let next = chain[k - 1].formal_diff(var);
        if ode.contains(&next) {
            max_order = k;
        }
        chain.push(next);
    }
    let mut derivs = vec![candidate.clone()];
    for k in 1..=max_order {
        derivs.push(derivs[k - 1].diff(var));
    }
    (chain, derivs)
}

/// The ODE `ode = 0` with `derivs` in the place of `chain`, both of
/// [`ode_derivatives`].
fn ode_residual(ode: &Ex, chain: &[Ex], derivs: &[Ex]) -> Ex {
    let mut residual = ode.clone();
    for (y, value) in chain.iter().zip(derivs).rev() {
        residual = residual.subs(y, value);
    }
    residual
}

/// Does `candidate` satisfy the ODE `ode = 0` (in `func(var)`) at the points
/// of the initial conditions?  The residual there is decided by
/// [`residual_is_zero`] (exact tests, the values of Lambert W at `g·e^g`,
/// certified values): `True` is a proof, `False` (a certified nonzero
/// digit) rejects the candidate, `Unknown` leaves it to the caller (the
/// fits refuse it unless the candidate solves the equation identically); a
/// candidate that cannot be evaluated there (free constants, a singular
/// point) is not rejected.
/// Up to 0.61 one whose residual has no digits because a power is taken on
/// its cut passed too: `y^(3/4) − y′ = 0`, `y(0) = −1` had `y′(0) = (1 − i)/√2`
/// for `(−1)^(3/4) = (−1 + i)/√2`.
/// This rejects a root of the constants' equations that fits the conditions
/// but not the equation: `y′ = √y`, `y(0) = 1` has `C1 = ±2` for the family
/// `(x/2 + C1/2)²`, and only `C1 = 2` gives `y′(0) = √y(0)`.  Up to 0.53 a
/// residual below `10⁻⁸` counted as 0, so for `y(0) = 10⁻²⁰` the wrong
/// branch (`y′(0) = −10⁻¹⁰`) passed as well; up to 0.54 a residual zero to
/// every digit but not proved was taken when no candidate was proved.
///
/// Where the equation has a branch in the unknown (`√y`, `|y|`), a point
/// close by on each side is asked too, and a certified nonzero residual on
/// both rejects: at the point itself a factor that is 0 there hides the wrong
/// branch (`y′ = x·y·|y|`, `y(0) = −1`: `1/(−x²/2 − 1)` solves
/// `y′ = −x·y·|y|`, and both sides are 0 at `x = 0`).
///
/// One side is enough where the equation is real at the condition: `y′ = √y`,
/// `y(0) = 0` has `x²/4` for `x ≥ 0`.  Where it is not, the solution would have
/// to cross the cut of the root there, and none goes through: up to 0.65
/// `y′ = √y`, `y(0) = −1` had `(x/2 + i)²`, whose root is `−(x/2 + i)` for `x < 0`.
fn ode_holds_at(ode: &Ex, candidate: &Ex, func: &Ex, var: &Ex, ics: &[InitialCondition]) -> Truth {
    let (chain, derivs) = ode_derivatives(ode, candidate, func, var);
    let residual = ode_residual(ode, &chain, &derivs);
    let mut points: Vec<&Ex> = Vec::new();
    for ic in ics {
        if !points.contains(&&ic.x) {
            points.push(&ic.x);
        }
    }
    let finite = |e: &Ex| {
        crate::base::budget::aside(|| e.eval_complex64())
            .is_ok_and(|z| z.re.is_finite() && z.im.is_finite())
    };
    let mut holds = Truth::True;
    let branching = has_a_branch_of(ode, func);
    for x0 in points {
        if !finite(&candidate.subs(var, x0)) {
            continue;
        }
        let r = residual.subs(var, x0);
        let decided = (r.is_constant() && finite(&r)).then(|| residual_is_zero(&r));
        // The same with the values the conditions give, which the candidate
        // takes: the power of a value on its cut has digits only in this form
        // (`((1/2 − i·√3/2)³)^(2/3)` for `(−1)^(2/3)`).  It only rejects.
        let decided = match decided {
            Some(Truth::True | Truth::False) => decided,
            _ => {
                let r = equation_at(ode, &chain, &derivs, var, x0, ics);
                if has_a_nonzero_digit(&r.subs(var, x0).eval()) {
                    Some(Truth::False)
                } else {
                    decided
                }
            }
        };
        if let Some(decided) = decided {
            holds = holds.and(decided);
        }
        if branching && !holds.is_false() {
            let step = x0.context().rational(1, NEAR_THE_CONDITION);
            let near = [x0 + &step, x0 - &step];
            let failures = near
                .iter()
                .filter(|x| has_a_nonzero_digit(&residual.subs(var, x).eval()))
                .count();
            let problem = || equation_at(ode, &chain, &without_highest(&derivs), var, x0, ics);
            if failures == near.len()
                || (failures > 0 && is_not_real_at(&problem(), var, near.iter().chain([x0])))
            {
                holds = Truth::False;
            }
        }
    }
    holds
}

/// [`ode_holds_at`] looks at `x₀ ± 1/NEAR_THE_CONDITION` too.  A solution
/// holds on one side of `x₀` at least, however short the other side is; one
/// that holds less far than this (about 10⁻⁶) on both is refused.
const NEAR_THE_CONDITION: i64 = 1 << 20;

/// The equation `ode = 0` at the condition's `x₀`: the values given there, and
/// `derivs` for the other derivatives.
fn equation_at(
    ode: &Ex,
    chain: &[Ex],
    derivs: &[Ex],
    var: &Ex,
    x0: &Ex,
    ics: &[InitialCondition],
) -> Ex {
    let mut e = ode.clone();
    for (k, (unknown, derivative)) in chain.iter().zip(derivs).enumerate().rev() {
        let given = ics.iter().find(|ic| ic.order == k && ic.x == *x0);
        let value = given.map_or_else(|| derivative.subs(var, x0), |ic| ic.value.clone());
        e = e.subs(unknown, &value);
    }
    e
}

/// `derivs` with 0 for the highest: then [`equation_at`] is not real where no
/// real solution goes through the condition.
fn without_highest(derivs: &[Ex]) -> Vec<Ex> {
    let mut derivs = derivs.to_vec();
    if let Some(highest) = derivs.last_mut() {
        *highest = highest.context().zero();
    }
    derivs
}

/// Has `e` an imaginary part with a certified sign at one of the `points`?
fn is_not_real_at<'a>(e: &Ex, var: &Ex, points: impl IntoIterator<Item = &'a Ex>) -> bool {
    points.into_iter().any(|x| {
        let e = e.subs(var, x).eval();
        let signs = e.inner.read().arena.part_signs(e.raw_id());
        signs.is_some_and(|s| s.im.is_some())
    })
}

/// Values of the parameters, allowed by their assumptions, for which
/// `candidate` certainly fails the ODE `ode = 0`, which has a branch in the
/// unknown ([`has_a_branch_of`]), at a condition, on both sides of it, or on one
/// where the equation is not real there, as [`ode_holds_at`] asks for numbers;
/// written for a message.  `None` when none
/// of the values tried is one, or there is nothing to ask: no parameter, or a
/// constant of integration is left.
///
/// The equation is asked where it is real: where the formula holds for some
/// values with a real problem, values at which the right side is not real for
/// the initial value do not count (`y′ = −k·√(2gy)`, `y(0) = 1` for `g < 0`);
/// `y′ = y·√|y|`, `y(0) = c` is a real problem for both signs of `c`.
///
/// Up to 0.63 an equation with a parameter was not checked: `y′ = k·(y − √y)`,
/// `y(0) = 1` had `(1 − 2·e^{kx/2})²`, for which `y′(0) = 2k` and the right side
/// is 0.
fn fails_for_parameters(
    ode: &Ex,
    candidate: &Ex,
    func: &Ex,
    var: &Ex,
    constants: &[Ex],
    ics: &[InitialCondition],
) -> Option<String> {
    if !has_a_branch_of(ode, func) || constants.iter().any(|c| candidate.contains(c)) {
        return None;
    }
    let mut parameters: Vec<Ex> = Vec::new();
    let given = ics.iter().flat_map(|ic| [&ic.x, &ic.value]);
    for e in [ode, candidate].into_iter().chain(given) {
        for s in e.free_symbols() {
            if s != *var && s != *func && !parameters.contains(&s) {
                parameters.push(s);
            }
        }
    }
    if parameters.is_empty() {
        return None;
    }
    let ids: Vec<ExprId> = parameters.iter().map(Ex::raw_id).collect();
    let samples = crate::transforms::solve::parameter_samples(&mut ode.inner.write().arena, &ids);
    let (chain, derivs) = ode_derivatives(ode, candidate, func, var);
    let residual = ode_residual(ode, &chain, &derivs);
    let slopes = without_highest(&derivs);
    let at =
        |derivs: &[Ex], ic: &InitialCondition| equation_at(ode, &chain, derivs, var, &ic.x, ics);
    // The problem, and the residual with the values given (as `ode_holds_at`
    // asks it): the root of a value on its cut has digits in this form only.
    let problems: Vec<(Ex, Ex)> = ics
        .iter()
        .map(|ic| (at(&slopes, ic), at(&derivs, ic)))
        .collect();
    let finite = |e: &Ex| {
        crate::base::budget::aside(|| e.eval_complex64())
            .is_ok_and(|z| z.re.is_finite() && z.im.is_finite())
    };
    let mut not_real: Option<String> = None;
    let mut holds_where_real = false;
    for values in samples {
        let values: Vec<Ex> = values.into_iter().map(|v| ode.wrap(v)).collect();
        let at_values = |e: &Ex| {
            let pairs = parameters.iter().zip(&values);
            pairs.fold(e.clone(), |e, (p, v)| e.subs(p, v))
        };
        let residual = at_values(&residual);
        let candidate = at_values(candidate);
        let fails = |x: &Ex| has_a_nonzero_digit(&residual.subs(var, x).eval());
        let (mut refuted, mut all_real) = (false, true);
        for (ic, (problem, given)) in ics.iter().zip(&problems) {
            let x0 = at_values(&ic.x);
            if !finite(&candidate.subs(var, &x0).eval()) {
                all_real = false;
                continue;
            }
            let step = x0.context().rational(1, NEAR_THE_CONDITION);
            let near = [&x0 + &step, &x0 - &step];
            let real = !is_not_real_at(&at_values(problem), var, near.iter().chain([&x0]));
            all_real &= real;
            let failures = near.iter().filter(|x| fails(x)).count();
            refuted |= failures == near.len()
                || (failures > 0 && !real)
                || fails(&x0)
                || has_a_nonzero_digit(&at_values(given).subs(var, &x0).eval());
        }
        if !refuted {
            holds_where_real |= all_real;
            continue;
        }
        let shown: Vec<String> = parameters
            .iter()
            .zip(&values)
            .map(|(p, v)| format!("{p} = {v}"))
            .collect();
        if all_real {
            return Some(shown.join(", "));
        }
        not_real.get_or_insert_with(|| shown.join(", "));
    }
    not_real.filter(|_| !holds_where_real)
}

/// The constant that has the values of the conditions `ics` (one value of the
/// unknown, derivatives 0), where it is proved to solve the ODE `ode = 0`.
fn constant_solution(ode: &Ex, func: &Ex, var: &Ex, ics: &[InitialCondition]) -> Option<Ex> {
    let value = &ics.iter().find(|ic| ic.order == 0)?.value;
    let fits = ics.iter().all(|ic| match ic.order {
        0 => ic.value == *value,
        _ => ic.value.is_zero_structural(),
    });
    (fits && !value.contains(var) && ode.check_ode_solution(value, func, var))
        .then(|| value.clone())
}

/// Does the equation `ode` have a power with an exponent that is no integer,
/// a logarithm, an absolute value or a sign with the unknown `func` inside?  Then a formula
/// can solve it on one branch only.
fn has_a_branch_of(ode: &Ex, func: &Ex) -> bool {
    use crate::base::node::ExprNode;
    let func = ode.checked_id(func);
    let inner = ode.inner.read();
    let arena = &inner.arena;
    crate::base::walk::post_order_ids(arena, ode.raw_id())
        .into_iter()
        .any(|id| match *arena.node(id) {
            ExprNode::Abs(u) | ExprNode::Sign(u) | ExprNode::Ln(u) => {
                crate::base::walk::contains(arena, u, func)
            }
            ExprNode::Pow(base, exp) => {
                !arena.as_num(exp).is_some_and(|q| q.is_integer())
                    && crate::base::walk::contains(arena, base, func)
            }
            _ => false,
        })
}

/// Has the constant `e` a certified nonzero digit?  The search for one stops
/// at the cap of every evaluation: where `e` is 0 the deep search of a number
/// to print takes minutes for a fifth root.  `false` proves nothing.
fn has_a_nonzero_digit(e: &Ex) -> bool {
    use crate::transforms::evalf::{Settled, ZeroSearch, evalf_settled};
    let inner = e.inner.read();
    e.is_constant()
        && matches!(
            evalf_settled(&inner.arena, e.raw_id(), 12, ZeroSearch::Cap),
            Ok((z, Settled::Certified)) if !(z.0.is_zero() && z.1.is_zero())
        )
}

impl Ex {
    /// Solve the Riccati equation `self = 0`, i.e.
    /// `y' = q₀(x) + q₁(x)·y + q₂(x)·y²`, given a known particular
    /// solution `particular`.
    ///
    /// The substitution `y = y_p + 1/v` reduces the equation to the linear
    /// ODE `v' + (q₁ + 2·q₂·y_p)·v = −q₂`; the result is `y_p + 1/v` with the
    /// integration constant `C1`.  The unknown is written `y(x)` or `y`, as in
    /// [`solve_ode`](Ex::solve_ode).
    ///
    /// # Errors
    ///
    /// - [`SymplexError::InvalidArgument`] if `self` is not a Riccati
    ///   equation in `func`, `particular` does not satisfy it, or the unknown
    ///   is in a form that [`solve_ode`](Ex::solve_ode) refuses.
    /// - [`SymplexError::ComputationFailed`] if the linear equation for
    ///   `v` cannot be solved in closed form.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let y = ctx.apply("y", &[&x]).unwrap();
    /// // y'(x) = y(x)² - 2/x² has the particular solution y = 1/x
    /// let ode = &y.diff(&x) - &y.powi(2) + &(&ctx.int(2) / &x.powi(2));
    /// let sol = ode.solve_riccati(&y, &x, &(&ctx.int(1) / &x)).unwrap();
    /// assert!(sol.contains(&ctx.symbol("C1")));
    /// assert!(ode.check_ode_solution(&sol, &y, &x));
    /// ```
    pub fn solve_riccati(&self, func: &Ex, var: &Ex, particular: &Ex) -> Result<Ex, SymplexError> {
        let part_id = self.checked_id(particular);
        let posed = self.pose_ode(func, var, &[part_id], "solve_riccati")?;
        let mut inner = self.inner.write();
        match crate::calculus::ode::solve_riccati(
            &mut inner.arena,
            posed.equation,
            posed.func,
            posed.var,
            posed.given[0],
        ) {
            Some(res) => {
                let sol = res.solution;
                drop(inner);
                let sol = self.written(&posed, &self.wrap(sol));
                if sol.has_unevaluated() {
                    return Err(SymplexError::computation_failed(
                        "solve_riccati",
                        format!(
                            "linear equation for the substitution could not be solved in closed form: {sol}"
                        ),
                    ));
                }
                Ok(sol)
            }
            None => {
                drop(inner);
                Err(SymplexError::invalid_argument(
                    "solve_riccati",
                    format!(
                        "not a Riccati equation in {func}, or {particular} is not a particular solution"
                    ),
                ))
            }
        }
    }
}

/// Fit integration constants to initial conditions `y^(order)(x) = value`;
/// `accept` vets each candidate (see [`fit_constants_with`]).
pub(crate) fn apply_initial_conditions(
    general: &Ex,
    constants: &[Ex],
    var: &Ex,
    ics: &[InitialCondition],
    operation: &'static str,
    accept: &dyn Fn(&Ex) -> Truth,
) -> Result<Ex, SymplexError> {
    if ics.is_empty() || constants.is_empty() {
        return Ok(general.clone());
    }
    // Build one equation per initial condition.
    let mut eqs: Vec<Ex> = Vec::with_capacity(ics.len());
    for ic in ics {
        let mut d = general.clone();
        for _ in 0..ic.order {
            d = d.diff(var);
        }
        let at = d.subs(var, &ic.x).eval();
        eqs.push((&at - &ic.value).eval());
    }
    fit_constants_with(general, constants, &eqs, operation, accept)
}

/// Solve `eqs = 0` for `constants` (linear first, then in triangular
/// order; see [`fit_nonlinear`]) and substitute into `general`.
pub(crate) fn fit_constants(
    general: &Ex,
    constants: &[Ex],
    eqs: &[Ex],
    operation: &'static str,
) -> Result<Ex, SymplexError> {
    fit_constants_with(general, constants, eqs, operation, &|_| Truth::True)
}

/// The error for a fitted solution that `accept` rejected.
fn fit_rejected(sol: &Ex, operation: &'static str) -> SymplexError {
    SymplexError::no_solution(
        operation,
        format!("the fitted solution {sol} does not satisfy the equation"),
    )
}

/// The error for a fitted solution that `accept` did not decide.
fn fit_undecided(sol: &Ex, operation: &'static str) -> SymplexError {
    SymplexError::computation_failed(
        operation,
        format!(
            "cannot prove that the fitted solution {sol} satisfies the equation at the initial \
             point (its residual is not shown to be 0)"
        ),
    )
}

/// [`fit_constants`], keeping only a fit that `accept` approves (the
/// substituted solution before simplification); a root of a nonlinear
/// system that it rejects or does not decide makes way for the next one.
/// One it does not decide (`Unknown`: a residual zero to every digit the
/// evaluator reaches but not proved) is never taken: up to 0.54 it was
/// taken when no root was approved, so the claim rested on digits.
pub(crate) fn fit_constants_with(
    general: &Ex,
    constants: &[Ex],
    eqs: &[Ex],
    operation: &'static str,
    accept: &dyn Fn(&Ex) -> Truth,
) -> Result<Ex, SymplexError> {
    // Only constants that actually appear matter.
    let present: Vec<Ex> = constants
        .iter()
        .filter(|c| general.contains(c) || eqs.iter().any(|e| e.contains(c)))
        .cloned()
        .collect();
    if present.is_empty() {
        return Ok(general.clone());
    }
    match linsolve(eqs, &present) {
        Ok(LinearSolution::Inconsistent) => Err(SymplexError::no_solution(
            operation,
            "initial conditions are contradictory",
        )),
        Ok(LinearSolution::Unique(pairs)) => {
            let mut sol = general.clone();
            for (c, v) in &pairs {
                sol = sol.subs(c, v);
            }
            match accept(&sol) {
                Truth::True => {}
                Truth::False => return Err(fit_rejected(&sol, operation)),
                Truth::Unknown => return Err(fit_undecided(&sol, operation)),
            }
            // Substituting algebraic constants can swell the expression;
            // bound the work before simplifying.
            crate::domains::matrix::budget_check([&sol], operation)?;
            let sol = sol.eval();
            crate::domains::matrix::budget_check([&sol], operation)?;
            Ok(sol.simplify())
        }
        Ok(LinearSolution::Parametric { solution, free }) => {
            let mut sol = general.clone();
            for (c, v) in &solution {
                if !free.contains(c) {
                    sol = sol.subs(c, v);
                }
            }
            crate::domains::matrix::budget_check([&sol], operation)?;
            Ok(sol.eval().simplify())
        }
        Err(_) => {
            let sol = fit_nonlinear(general, eqs, &present, operation, accept)?;
            Ok(sol.eval().simplify())
        }
    }
}

/// Most partial assignments [`fit_nonlinear`] explores before giving up.
const MAX_FIT_BRANCHES: usize = 64;

/// One partial assignment of [`fit_nonlinear`]: `general` with some
/// constants substituted, the equations still to satisfy and the constants
/// still free.
struct FitState {
    sol: Ex,
    remaining: Vec<Ex>,
    unsolved: Vec<Ex>,
}

/// Is the constant-free residual `eq` zero?  Decided structurally, then by
/// [`Ex::is_zero`] of its simplified form (exact tests and certified
/// values), then the same after the values of Lambert W at `g·e^g`
/// ([`lambert_values`](crate::transforms::solve::lambert_values): `W(e^{3 +
/// e³}) = e³`); `Unknown` otherwise.
///
/// Up to 0.49 a residual whose `f64` value was below `10⁻¹⁰` in modulus
/// counted as zero, so contradictory initial conditions were accepted:
/// `y′ = y`, `y(0) = 0`, `y′(0) = e^{−10⁻⁵⁰⁰⁰} − 1` (`≈ −10⁻⁵⁰⁰⁰ ≠ 0`)
/// gave `y = 0`.
fn residual_is_zero(eq: &Ex) -> Truth {
    let decide = |e: &Ex| -> Truth {
        if e.is_zero_structural() {
            return Truth::True;
        }
        let s = e.simplify();
        if s.is_zero_structural() {
            return Truth::True;
        }
        Truth::from(s.is_zero())
    };
    match decide(eq) {
        Truth::Unknown => {}
        decided => return decided,
    }
    let rewritten = {
        let mut inner = eq.inner.write();
        crate::transforms::solve::lambert_values(&mut inner.arena, eq.raw_id())
    };
    match rewritten {
        Some(w) => decide(&eq.wrap(w)),
        None => Truth::Unknown,
    }
}

/// Solve the equations `eqs = 0`, nonlinear in `constants`, and substitute
/// the values into `general`.
///
/// The system is solved in triangular order: at each step the equation with
/// the fewest free constants is solved for one of them (an initial condition
/// on `y'` usually involves fewer constants than one on `y`), and the value
/// is substituted into the rest.  Every root is a branch; a branch whose
/// remaining equations lose all their constants without vanishing is
/// inconsistent and the next root is tried (depth first, at most
/// [`MAX_FIT_BRANCHES`] partial assignments).  Before 0.30 the first
/// equation was solved for its first constant and the first root kept:
/// `y″ + 2y′² = 0` with `y(1/3) = 2/3`, `y′(1/3) = 5/4` solved
/// `ln(2/3 + C1)/2 + C2 = 2/3` for `C1` and then failed on `C2`.
fn fit_nonlinear(
    general: &Ex,
    eqs: &[Ex],
    constants: &[Ex],
    operation: &'static str,
    accept: &dyn Fn(&Ex) -> Truth,
) -> Result<Ex, SymplexError> {
    let mut stack = vec![FitState {
        sol: general.clone(),
        remaining: eqs.iter().map(Ex::eval).collect(),
        unsolved: constants.to_vec(),
    }];
    let mut last_error: Option<SymplexError> = None;
    let mut explored = 0usize;
    'states: while let Some(state) = stack.pop() {
        explored += 1;
        if explored > MAX_FIT_BRANCHES {
            break;
        }
        // Equations without free constants must vanish; the others are
        // ordered by how many constants they involve.
        let mut open: Vec<(usize, Ex)> = Vec::new();
        for eq in &state.remaining {
            let n = state.unsolved.iter().filter(|c| eq.contains(c)).count();
            if n > 0 {
                open.push((n, eq.clone()));
                continue;
            }
            match residual_is_zero(eq) {
                Truth::True => {}
                Truth::False => {
                    last_error = Some(SymplexError::no_solution(
                        operation,
                        format!("initial conditions are contradictory: {eq} = 0"),
                    ));
                    continue 'states;
                }
                // Not proved zero is not proved contradictory: refuse the
                // branch without claiming there is no solution.
                Truth::Unknown => {
                    last_error = Some(SymplexError::computation_failed(
                        operation,
                        format!("cannot decide whether the condition {eq} = 0 holds"),
                    ));
                    continue 'states;
                }
            }
        }
        if open.is_empty() {
            // Constants the conditions do not pin down stay free.
            match accept(&state.sol) {
                Truth::True => return Ok(state.sol),
                Truth::Unknown => last_error = Some(fit_undecided(&state.sol, operation)),
                Truth::False => last_error = Some(fit_rejected(&state.sol, operation)),
            }
            continue;
        }
        open.sort_by_key(|(n, _)| *n);
        for (idx, (_, eq)) in open.iter().enumerate() {
            for c in state.unsolved.iter().filter(|c| eq.contains(c)) {
                let roots = match eq.solve(c) {
                    Ok(r) => r,
                    Err(e) => {
                        last_error = Some(SymplexError::computation_failed(
                            operation,
                            format!("could not solve {eq} = 0 for {c}: {e}"),
                        ));
                        continue;
                    }
                };
                let roots: Vec<Ex> = roots.into_iter().filter(|r| !r.contains(c)).collect();
                if roots.is_empty() {
                    last_error = Some(SymplexError::computation_failed(
                        operation,
                        format!("no value of {c} satisfies {eq} = 0"),
                    ));
                    continue;
                }
                let unsolved: Vec<Ex> =
                    state.unsolved.iter().filter(|u| *u != c).cloned().collect();
                let others: Vec<&Ex> = open
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != idx)
                    .map(|(_, (_, e))| e)
                    .collect();
                // Depth first, the first root on top.
                for value in roots.iter().rev() {
                    stack.push(FitState {
                        sol: state.sol.subs(c, value),
                        remaining: others.iter().map(|e| e.subs(c, value).eval()).collect(),
                        unsolved: unsolved.clone(),
                    });
                }
                continue 'states;
            }
        }
        // No open equation could be solved for any of its constants.
    }
    Err(last_error.unwrap_or_else(|| {
        SymplexError::computation_failed(operation, "could not solve for the integration constants")
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_symbol_avoids_existing_names() {
        let ctx = Context::new();
        let n = ctx.symbol("n");
        let fresh = fresh_symbol(&ctx, "n", &[Assumption::Integer]);
        assert_ne!(fresh, n);
        assert_eq!(format!("{fresh}"), "n1");
        let fresh2 = fresh_symbol(&ctx, "n", &[Assumption::Integer]);
        assert_eq!(format!("{fresh2}"), "n2");
    }

    #[test]
    fn linsolve_inconsistent() {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let sol = linsolve(&[&x - 1, &x - 2], std::slice::from_ref(&x)).unwrap();
        assert!(sol.is_inconsistent());
    }

    #[test]
    fn linsolve_rejects_nonlinear() {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let r = linsolve(&[x.powi(2) - 1], std::slice::from_ref(&x));
        assert!(matches!(r, Err(SymplexError::InvalidArgument { .. })));
    }

    #[test]
    fn linsolve_accepts_equations() {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let y = ctx.symbol("y");
        let e1 = Equation::new(&x + &y, ctx.int(3));
        let e2 = Equation::new(&x - &y, ctx.int(1));
        let sol = linsolve(&[e1, e2], &[x.clone(), y.clone()]).unwrap();
        assert_eq!(format!("{}", sol.get(&x).unwrap()), "2");
        assert_eq!(format!("{}", sol.get(&y).unwrap()), "1");
    }

    #[test]
    fn gauss_solve_basic() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let b = vec![3.0, 5.0];
        let x = gauss_solve(a, b).unwrap();
        assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
    }

    #[test]
    fn gauss_solve_singular() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        assert!(gauss_solve(a, vec![1.0, 2.0]).is_none());
    }
}
