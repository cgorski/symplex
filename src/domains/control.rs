//! Control systems analysis: state-space models, transfer functions,
//! stability analysis, and controller design utilities.
//!
//! # State-Space Models
//!
//! A linear time-invariant (LTI) system in state-space form:
//!     ẋ = Ax + Bu
//!     y = Cx + Du
//!
//! # Transfer Functions
//!
//! G(s) = num(s) / den(s) — a ratio of polynomials in the Laplace variable s.

use crate::base::numeric::Q;
use crate::base::truth::{SignSet, Truth};
use crate::domains::matrix::{Matrix, Spectrum};
use crate::prelude::*;
use num_bigint::BigInt;

/// Ascending coefficients of `expr` viewed as a polynomial in `var`,
/// allowing symbolic (var-free) coefficients.
///
/// [`Ex::coeffs`] only handles rational coefficients; transfer functions
/// such as `K·ωₙ² / (s² + 2ζωₙ s + ωₙ²)` need the symbolic variant.
/// Returns `None` if `var` occurs in a non-polynomial position.
fn poly_coeffs_symbolic(expr: &Ex, var: &Ex) -> Option<Vec<Ex>> {
    let var_id = expr.checked_id(var);
    let mut inner = expr.inner.write();
    let ids =
        crate::transforms::solve::symbolic_poly_coeffs(&mut inner.arena, expr.raw_id(), var_id)?;
    drop(inner);
    Some(ids.into_iter().map(|id| expr.wrap(id)).collect())
}

/// Roots of `p`, a polynomial in `var`, repeated with multiplicity (SymPy's
/// `roots(…, multiple=True)`, which `TransferFunction.poles()` uses), or
/// the error that says why they are not all known.
///
/// They are the eigenvalues of the companion matrix of `p`, so they agree
/// with [`StateSpace::poles`] of the realisation.  When the eigenvalue
/// solver does not find every root, the roots of the equation solver are
/// taken if they are as many as the degree (all simple).  `Err` when they
/// are not, when `p` is not a polynomial in `var` (`1 − e⁻ˢ` has infinitely
/// many roots, of which a solver lists the principal one), and for the
/// zero polynomial.  Up to 0.48 the distinct roots of the solver were
/// returned, or an empty list when it failed: `(s⁵ + a·s + 1)(s − 2)` had
/// no poles, not even `2`.
fn try_roots_with_multiplicity(
    p: &Ex,
    var: &Ex,
    operation: &'static str,
) -> Result<Vec<Ex>, SymplexError> {
    let Some(mut c) = poly_coeffs_symbolic(p, var) else {
        return Err(SymplexError::computation_failed(
            operation,
            format!("{p} is not a polynomial in {var}: its roots are not a finite list"),
        ));
    };
    while c.len() > 1 && c.last().is_some_and(is_exact_zero) {
        c.pop();
    }
    let n = c.len().saturating_sub(1);
    if n == 0 {
        // A nonzero constant has no roots, the zero polynomial every value.
        if c.first().is_none_or(is_exact_zero) {
            return Err(SymplexError::InfiniteSolutions {
                operation,
                reason: format!("the zero polynomial vanishes at every {var}"),
            });
        }
        return Ok(Vec::new());
    }
    let ctx = p.context();
    let lead = &c[n];
    let companion = Matrix::from_fn(n, n, |i, j| {
        if i + 1 < n {
            if j == i + 1 { ctx.one() } else { ctx.zero() }
        } else {
            (-(&c[j] / lead)).eval()
        }
    });
    if let Ok(ev) = companion.and_then(|m| m.eigenvals())
        && ev.len() == n
    {
        return Ok(ev);
    }
    // every root, whatever the declared domain of `var`
    let roots = p.solve_over_all_values(var)?;
    if roots.len() == n {
        return Ok(roots);
    }
    Err(SymplexError::computation_failed(
        operation,
        format!(
            "found {} distinct roots of the polynomial {p} of degree {n} in {var}: the others, or \
             the multiplicities, are not known",
            roots.len()
        ),
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// Proved signs
// ═══════════════════════════════════════════════════════════════════════════

/// The signs the value of `e` can have, as far as the certified queries
/// prove them: [`Ex::is_real`], [`Ex::is_negative`], [`Ex::is_positive`],
/// [`Ex::is_zero`], [`Ex::is_nonnegative`] and [`Ex::is_nonpositive`] (the
/// assumption system, and for a constant its certified value and the exact
/// zero tests).  A single atom is a proof; [`SignSet::UNKNOWN`] says
/// nothing.
///
/// A verdict about a system is read from this and from nothing weaker: no
/// `f64` value takes part.  (Up to 0.59 the stability test compared
/// `eval_f64()` with `0.0`: the correctly rounded value of `−e^(−1000)` is
/// `−0.0`, which is `>= 0.0`.)
fn queried_sign(e: &Ex) -> SignSet {
    let narrow =
        |signs: SignSet, answer: Option<bool>, yes: SignSet, no: SignSet| match Truth::from(answer)
        {
            Truth::True => signs.intersect(yes),
            Truth::False => signs.intersect(no),
            Truth::Unknown => signs,
        };
    let nonreal = SignSet::NONREAL;
    let mut signs = SignSet::UNKNOWN;
    signs = narrow(signs, e.is_real(), SignSet::REAL, nonreal);
    signs = narrow(
        signs,
        e.is_negative(),
        SignSet::NEGATIVE,
        SignSet::NONNEGATIVE.union(nonreal),
    );
    if signs.is_single() {
        return signs;
    }
    signs = narrow(
        signs,
        e.is_positive(),
        SignSet::POSITIVE,
        SignSet::NONPOSITIVE.union(nonreal),
    );
    if signs.is_single() {
        return signs;
    }
    signs = narrow(signs, e.is_zero(), SignSet::ZERO, SignSet::NONZERO);
    if signs.is_single() {
        return signs;
    }
    signs = narrow(
        signs,
        e.is_nonnegative(),
        SignSet::NONNEGATIVE,
        SignSet::NEGATIVE.union(nonreal),
    );
    signs = narrow(
        signs,
        e.is_nonpositive(),
        SignSet::NONPOSITIVE,
        SignSet::POSITIVE.union(nonreal),
    );
    // Contradictory answers prove nothing.
    if signs.is_empty() {
        SignSet::UNKNOWN
    } else {
        signs
    }
}

/// [`queried_sign`] of `e` and — where that leaves more than one sign — of
/// `e.eval().simplify()` (the effort of the matrix module's
/// `ex_is_positive`).
fn proved_sign(e: &Ex) -> SignSet {
    let signs = queried_sign(e);
    if signs.is_single() {
        return signs;
    }
    let signs = signs.intersect(queried_sign(&e.eval().simplify()));
    if signs.is_empty() {
        SignSet::UNKNOWN
    } else {
        signs
    }
}

/// [`proved_sign`], and where it leaves more than one sign the exact zero
/// test of the matrix module (rational functions over `ℚ(radicals, i)`,
/// number fields): a zero that the queries do not see is still a proved
/// zero.
fn proved_sign_or_zero(e: &Ex) -> SignSet {
    let signs = proved_sign(e);
    if signs.is_single() {
        return signs;
    }
    let signs = match crate::domains::matrix::ex_is_zero(e) {
        Truth::True => signs.intersect(SignSet::ZERO),
        Truth::False => signs.intersect(SignSet::NONZERO),
        Truth::Unknown => signs,
    };
    if signs.is_empty() {
        SignSet::UNKNOWN
    } else {
        signs
    }
}

/// Largest real part (tree nodes) that [`real_part_sign`] simplifies and
/// hands to the exact zero test when the queries leave its sign open.  A
/// pole in Cardano's radicals of the symbols has thousands of nodes, and
/// simplifying it takes longer than the Routh table that decides instead.
const SIGN_EFFORT_NODES: usize = 400;

/// The proved signs of the real part of `z` (those of `re z`): `NEGATIVE`
/// puts `z` in the open left half-plane, `ZERO` on the imaginary axis — a
/// proved zero, not a value below a tolerance.
fn real_part_sign(z: &Ex) -> SignSet {
    let re = z.re().eval();
    let signs = queried_sign(&re);
    let size = crate::domains::matrix::tree_size_capped(&re, SIGN_EFFORT_NODES);
    if signs.is_single() || size > SIGN_EFFORT_NODES {
        return signs;
    }
    proved_sign_or_zero(&re)
}

// ═══════════════════════════════════════════════════════════════════════════
// State-Space Model
// ═══════════════════════════════════════════════════════════════════════════

/// A linear time-invariant (LTI) state-space model.
///
/// ẋ = Ax + Bu
/// y = Cx + Du
///
/// where:
/// - `x` is the state vector (n×1)
/// - `u` is the input vector (m×1)
/// - `y` is the output vector (p×1)
/// - `A` is the state matrix (n×n)
/// - `B` is the input matrix (n×m)
/// - `C` is the output matrix (p×n)
/// - `D` is the feedthrough matrix (p×m)
///
/// The fields are private: [`StateSpace::new`] is the only way in, so every
/// model has conformant shapes.  Read them with [`a`](Self::a),
/// [`b`](Self::b), [`c`](Self::c) and [`d`](Self::d).
#[derive(Clone, Debug)]
pub struct StateSpace {
    a: Matrix,
    b: Matrix,
    c: Matrix,
    d: Matrix,
}

impl StateSpace {
    /// Extract a [`Context`] from this model's state matrix.
    fn ctx(&self) -> crate::api::context::Context {
        self.a.get(0, 0).context()
    }

    /// Create a new state-space model from the four system matrices.
    ///
    /// # Errors
    ///
    /// Returns [`SymplexError::InvalidArgument`] if the dimensions are
    /// inconsistent:
    /// - A must be n×n (square)
    /// - B must be n×m
    /// - C must be p×n
    /// - D must be p×m
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let ss = StateSpace::new(
    ///     matrix![ctx, [0, 1], [-2, -3]],
    ///     matrix![ctx, [0], [1]],
    ///     matrix![ctx, [1, 0]],
    ///     matrix![ctx, [0]],
    /// )
    /// .unwrap();
    /// assert_eq!((ss.num_states(), ss.num_inputs(), ss.num_outputs()), (2, 1, 1));
    /// // B has 1 row, A has 2.
    /// assert!(
    ///     StateSpace::new(
    ///         matrix![ctx, [0, 1], [-2, -3]],
    ///         matrix![ctx, [1]],
    ///         matrix![ctx, [1, 0]],
    ///         matrix![ctx, [0]],
    ///     )
    ///     .is_err()
    /// );
    /// ```
    pub fn new(a: Matrix, b: Matrix, c: Matrix, d: Matrix) -> Result<Self, SymplexError> {
        let bad = |reason: String| Err(SymplexError::invalid_argument("StateSpace::new", reason));
        let n = a.nrows();
        if a.ncols() != n {
            return bad(format!("A must be square, got {}×{}", n, a.ncols()));
        }
        if b.nrows() != n {
            return bad(format!(
                "B must have {n} rows (same as A), got {}",
                b.nrows()
            ));
        }
        if c.ncols() != n {
            return bad(format!(
                "C must have {n} columns (same as A), got {}",
                c.ncols()
            ));
        }
        let (m, p) = (b.ncols(), c.nrows());
        if d.shape() != (p, m) {
            return bad(format!(
                "D must be {p}×{m} (rows of C × columns of B), got {}×{}",
                d.nrows(),
                d.ncols()
            ));
        }
        Ok(StateSpace { a, b, c, d })
    }

    /// State matrix `A` (n×n).
    pub fn a(&self) -> &Matrix {
        &self.a
    }

    /// Input matrix `B` (n×m).
    pub fn b(&self) -> &Matrix {
        &self.b
    }

    /// Output matrix `C` (p×n).
    pub fn c(&self) -> &Matrix {
        &self.c
    }

    /// Feedthrough matrix `D` (p×m).
    pub fn d(&self) -> &Matrix {
        &self.d
    }

    /// Number of states (dimension of the state vector).
    pub fn num_states(&self) -> usize {
        self.a.nrows()
    }

    /// Number of inputs (dimension of the input vector).
    pub fn num_inputs(&self) -> usize {
        self.b.ncols()
    }

    /// Number of outputs (dimension of the output vector).
    pub fn num_outputs(&self) -> usize {
        self.c.nrows()
    }

    /// Poles of the system (eigenvalues of A), repeated with multiplicity.
    ///
    /// The list has one pole per state, or it is empty: when the
    /// eigenvalues are not all found (a factor of the characteristic
    /// polynomial without roots in closed form) no pole is returned, never
    /// a part of them — as [`TransferFunction::poles`].  (Up to 0.59 the
    /// poles that were found came back alone: a 6-state system with the
    /// characteristic polynomial `(s − 1)·(s⁵ − a·s − 1)` had the poles
    /// `[1]`.)  [`try_poles`](Self::try_poles) says why.
    pub fn poles(&self) -> Vec<Ex> {
        self.try_poles().unwrap_or_default()
    }

    /// [`poles`](Self::poles), or the error that says why they are not all
    /// known.
    ///
    /// # Errors
    ///
    /// [`SymplexError::ComputationFailed`] when the eigenvalues of `A` are
    /// not all found (the message names the ones that were), and whatever
    /// [`Matrix::eigenvals`] reports.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let ss = StateSpace::new(
    ///     matrix![ctx, [0, 1], [-2, -3]],
    ///     matrix![ctx, [0], [1]],
    ///     matrix![ctx, [1, 0]],
    ///     matrix![ctx, [0]],
    /// )
    /// .unwrap();
    /// let mut poles = ss.try_poles().unwrap();
    /// poles.sort_by_key(|p| p.to_string());
    /// assert_eq!(poles, vec![ctx.int(-1), ctx.int(-2)]);
    /// ```
    pub fn try_poles(&self) -> Result<Vec<Ex>, SymplexError> {
        self.a
            .eigenvals()
            .map_err(|e| crate::domains::matrix::reop(e, "StateSpace::try_poles"))
    }

    /// Characteristic polynomial: det(sI - A).
    ///
    /// Returns a polynomial expression in the given variable `s`, or NaN if
    /// the determinant cannot be computed — use
    /// [`try_char_poly`](Self::try_char_poly) for the error.  (`A` is
    /// square: [`StateSpace::new`] validates it.)
    pub fn char_poly(&self, s: &Ex) -> Ex {
        self.try_char_poly(s).unwrap_or_else(|_| self.ctx().nan())
    }

    /// Characteristic polynomial `det(sI − A)` in the variable `s`.
    ///
    /// # Errors
    ///
    /// Returns an error if the determinant cannot be computed.  `A` is
    /// square by construction, so a shape error cannot occur.
    pub fn try_char_poly(&self, s: &Ex) -> Result<Ex, SymplexError> {
        let n = self.num_states();
        let si = Matrix::identity(&self.ctx(), n)?.scale(s);
        si.sub(&self.a)?.det()
    }

    /// Transfer function `G(s) = C (sI − A)⁻¹ B + D` of a single-input,
    /// single-output system.
    ///
    /// The result has denominator `det(sI − A)` and numerator
    /// `C·adj(sI − A)·B + D·det(sI − A)`, both expanded polynomials in
    /// `s`; common factors are **not** cancelled.
    ///
    /// # Errors
    ///
    /// Returns [`SymplexError::InvalidArgument`] if the system is not SISO.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let s = ctx.symbol("s");
    /// // ẋ = [[0, 1], [-2, -3]] x + [0, 1] u,  y = [1, 0] x
    /// let ss = StateSpace::new(
    ///     matrix![ctx, [0, 1], [-2, -3]],
    ///     matrix![ctx, [0], [1]],
    ///     matrix![ctx, [1, 0]],
    ///     matrix![ctx, [0]],
    /// )
    /// .unwrap();
    /// let g = ss.to_transfer_function(&s).unwrap();
    /// // G(s) = 1 / (s² + 3s + 2)
    /// assert_eq!(g.num, ctx.int(1));
    /// assert_eq!(g.den, &s.powi(2) + &s * 3 + 2);
    /// ```
    pub fn to_transfer_function(&self, s: &Ex) -> Result<TransferFunction, SymplexError> {
        if self.num_inputs() != 1 || self.num_outputs() != 1 {
            return Err(SymplexError::InvalidArgument {
                operation: "StateSpace::to_transfer_function",
                reason: format!(
                    "requires a SISO system, got {} input(s) and {} output(s)",
                    self.num_inputs(),
                    self.num_outputs()
                ),
            });
        }
        let n = self.num_states();
        let si_minus_a = Matrix::identity(&self.ctx(), n)?.scale(s).sub(&self.a)?;
        let den = si_minus_a.det()?.expand();
        let adj = si_minus_a.adjugate()?;
        let c_adj_b = self.c.matmul(&adj)?.matmul(&self.b)?;
        let num = (c_adj_b.get(0, 0) + &(self.d.get(0, 0) * &den)).expand();
        Ok(TransferFunction::new(num, den, s.clone()))
    }

    /// Controllability matrix: \[B, AB, A²B, ..., Aⁿ⁻¹B\].
    ///
    /// For an n-state, m-input system, this is an n×(n·m) matrix.
    /// The system is controllable if and only if this matrix has rank n.
    ///
    /// # Errors
    ///
    /// Returns an error if a matrix product fails.  The shapes of `A` and
    /// `B` are validated by [`StateSpace::new`], so a shape error cannot
    /// occur.
    pub fn controllability_matrix(&self) -> Result<Matrix, SymplexError> {
        let n = self.num_states();
        let mut cols: Vec<Matrix> = vec![self.b.clone()];
        let mut ab = self.a.matmul(&self.b)?;
        for _ in 1..n {
            cols.push(ab.clone());
            ab = self.a.matmul(&ab)?;
        }
        let refs: Vec<&Matrix> = cols.iter().collect();
        Matrix::hstack(&refs)
    }

    /// Observability matrix: \[C; CA; CA²; ...; CAⁿ⁻¹\].
    ///
    /// For an n-state, p-output system, this is an (n·p)×n matrix.
    /// The system is observable if and only if this matrix has rank n.
    ///
    /// # Errors
    ///
    /// Returns an error if a matrix product fails.  The shapes of `A` and
    /// `C` are validated by [`StateSpace::new`], so a shape error cannot
    /// occur.
    pub fn observability_matrix(&self) -> Result<Matrix, SymplexError> {
        let n = self.num_states();
        let mut rows: Vec<Matrix> = vec![self.c.clone()];
        let mut ca = self.c.matmul(&self.a)?;
        for _ in 1..n {
            rows.push(ca.clone());
            ca = ca.matmul(&self.a)?;
        }
        let refs: Vec<&Matrix> = rows.iter().collect();
        Matrix::vstack(&refs)
    }

    /// Check controllability: rank(controllability_matrix) == n.
    ///
    /// Returns `true` only when that rank is **proved** to be `n`: every
    /// pivot of the elimination proved nonzero.  For a system with symbols
    /// the rank is the generic one of [`Matrix::rank`] (`A = diag(1, x)`,
    /// `B = (1, 1)ᵀ` is controllable, although not at `x = 1`).  `false`
    /// if the system is not controllable, if the controllability matrix
    /// cannot be computed, or if an entry of the elimination is neither
    /// proved zero nor proved nonzero.  (Up to 0.60.0 such an entry counted
    /// as nonzero: `A = [[0]]`, `B = [[sin(1)² + cos(1)² − 1]]`, an input
    /// matrix that is zero, was controllable.)
    pub fn is_controllable(&self) -> bool {
        self.controllability_matrix().is_ok_and(|m| {
            m.rank_decided("StateSpace::is_controllable")
                .is_ok_and(|r| r == self.num_states())
        })
    }

    /// Check observability: rank(observability_matrix) == n.
    ///
    /// Returns `true` only when that rank is **proved** to be `n`, with the
    /// reading of [`is_controllable`](Self::is_controllable): `false` if
    /// the system is not observable, if the observability matrix cannot be
    /// computed, or if an entry of the elimination is neither proved zero
    /// nor proved nonzero.
    pub fn is_observable(&self) -> bool {
        self.observability_matrix().is_ok_and(|m| {
            m.rank_decided("StateSpace::is_observable")
                .is_ok_and(|r| r == self.num_states())
        })
    }

    /// Check stability: all eigenvalues have negative real part.
    ///
    /// Returns `Some(true)` if all poles are in the open left half-plane.
    /// Returns `Some(false)` if any pole can be shown to have non-negative real part.
    /// Returns `None` if stability cannot be determined symbolically.
    ///
    /// Every verdict is a proof.  `Some(true)` needs every pole — the
    /// multiplicities of the eigenvalues found sum to the number of states
    /// — with the sign of its real part proved negative; `Some(false)`
    /// needs one pole whose real part is proved positive or proved zero (a
    /// pole on the imaginary axis is decided by an exact zero, not by a
    /// tolerance).  The signs are those of the certified queries
    /// ([`Ex::is_negative`], [`Ex::is_zero`], … of `re(pole)`): the
    /// assumption system for a pole with symbols, a certified value and the
    /// exact zero tests for a constant.  Up to 0.59 the `f64` value of a
    /// pole was compared with `0.0`, and a pole below the range of `f64`
    /// read as `−0.0 >= 0.0`: `A = [[−e^(−1000)]]` was `Some(false)`.
    ///
    /// When the poles do not decide (a real part of undecided sign, or
    /// poles not found), the Routh–Hurwitz test
    /// [`is_routh_stable`] decides from the coefficients of `det(sI − A)`,
    /// as SymPy's `get_asymptotic_stability_conditions` does: `A =
    /// [[−k, 1], [0, −k − 1]]` with `k > 0` is stable (before 0.41 every
    /// symbolic pole gave `None`).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let system = |a: Matrix| {
    ///     StateSpace::new(a, matrix![ctx, [1]], matrix![ctx, [1]], matrix![ctx, [0]]).unwrap()
    /// };
    /// let tiny = ctx.parse("exp(-1000)").unwrap();
    /// // a pole at −e^(−1000): in the open left half-plane
    /// let stable = system(Matrix::new(vec![vec![-&tiny]]).unwrap());
    /// assert_eq!(stable.is_stable(), Some(true));
    /// let unstable = system(Matrix::new(vec![vec![tiny]]).unwrap());
    /// assert_eq!(unstable.is_stable(), Some(false));
    /// // a pole at 0: not asymptotically stable
    /// assert_eq!(system(matrix![ctx, [0]]).is_stable(), Some(false));
    /// ```
    pub fn is_stable(&self) -> Option<bool> {
        let (poles, complete) = match self.a.spectrum() {
            Ok(Spectrum::Complete(all)) => (all, true),
            // One pole proved in the closed right half-plane decides "not
            // stable" whatever the missing poles are; "stable" needs them
            // all, so a part of the spectrum never proves it.
            Ok(Spectrum::Partial { found, .. }) => (found, false),
            Err(_) => (Vec::new(), false),
        };
        let mut all_negative = complete;
        for (pole, _) in &poles {
            let sign = real_part_sign(pole);
            if sign.is_nonnegative().is_true() {
                return Some(false);
            }
            if !sign.is_negative().is_true() {
                // not proved in the open left half-plane
                all_negative = false;
            }
        }
        if all_negative {
            return Some(true);
        }
        let s = self.a.fresh_symbol("s");
        let cp = self.try_char_poly(&s).ok()?.expand();
        let mut coeffs = poly_coeffs_symbolic(&cp, &s)?;
        coeffs.reverse();
        is_routh_stable(&coeffs)
    }

    /// Discretize using zero-order hold (ZOH).
    ///
    /// Aᵈ = eᴬᵈᵗ (matrix exponential)
    /// Bᵈ = A⁻¹(eᴬᵈᵗ - I)B — computed via series to avoid inverting A.
    ///
    /// Uses series approximation for the matrix exponential.
    /// `dt` is the sampling period (symbolic or numeric).
    /// `order` is the Taylor series truncation order.
    ///
    /// The discrete-time B matrix is computed as:
    ///   Bᵈ = (I·dt + A·dt²/2! + A²·dt³/3! + ...)B
    /// which avoids requiring A to be invertible.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrix exponential series or a matrix
    /// product fails.  The shapes of `A` and `B` are validated by
    /// [`StateSpace::new`], so a shape error cannot occur.
    pub fn discretize_zoh(&self, dt: &Ex, order: usize) -> Result<StateSpace, SymplexError> {
        let n = self.num_states();
        let a_dt = self.a.scale(dt);
        let exp_a_dt = a_dt.exp_series(order)?;

        // Bᵈ = (I·dt + A·dt²/2! + A²·dt³/3! + ...)B, the term
        // Aᵏ⁻¹·dtᵏ/k! built from the previous one (an `i64` k! overflowed
        // and panicked for order > 20 before 0.41).
        let ctx = self.ctx();
        let mut term = Matrix::identity(&ctx, n)?.scale(dt);
        let mut b_sum = term.clone();
        for k in 2..=order {
            let step = dt * &ctx.rational(1, i64::try_from(k).unwrap_or(i64::MAX));
            term = term.matmul(&self.a)?.scale(&step);
            b_sum = b_sum.add(&term)?;
        }
        let b_d = b_sum.matmul(&self.b)?;

        // Discretisation preserves every shape, so the result is as
        // well-formed as `self`.
        Ok(StateSpace {
            a: exp_a_dt,
            b: b_d,
            c: self.c.clone(),
            d: self.d.clone(),
        })
    }

    // ── Advanced control: Riccati & pole placement ─────────────────────

    /// Set up the continuous-time algebraic Riccati equation (CARE).
    ///
    /// Returns the residual matrix: AᵀP + PA − PBR⁻¹BᵀP + Q
    /// which should equal zero when P is the solution.
    ///
    /// # Errors
    ///
    /// Returns an error if `R` is singular, or if `P` is not n×n, `Q` is not
    /// n×n or `R` is not m×m.
    pub fn riccati_residual(
        &self,
        p: &Matrix,
        q: &Matrix,
        r: &Matrix,
    ) -> Result<Matrix, SymplexError> {
        let at = self.a.transpose();
        let r_inv = r.inv()?;
        let bt = self.b.transpose();

        let term1 = at.matmul(p)?; // AᵀP
        let term2 = p.matmul(&self.a)?; // PA
        let term3 = p.matmul(&self.b)?.matmul(&r_inv)?.matmul(&bt)?.matmul(p)?; // PBR⁻¹BᵀP

        term1.add(&term2)?.sub(&term3)?.add(q)
    }

    /// Pole placement via Ackermann's formula (single-input systems only).
    ///
    /// Given desired pole locations, computes feedback gain K such that
    /// the eigenvalues of (A − BK) equal the desired poles.
    ///
    /// Only works for single-input (m=1) controllable systems.
    /// The number of desired poles must equal the number of states.
    ///
    /// # Errors
    ///
    /// Returns [`SymplexError::InvalidArgument`] if the system is not
    /// single-input or the number of desired poles is not `n`, and
    /// [`SymplexError::ComputationFailed`] if the system is not controllable.
    pub fn ackermann(&self, desired_poles: &[Ex]) -> Result<Matrix, SymplexError> {
        if self.num_inputs() != 1 {
            return Err(SymplexError::InvalidArgument {
                operation: "StateSpace::ackermann",
                reason: format!(
                    "requires a single-input system, got {} inputs",
                    self.num_inputs()
                ),
            });
        }
        let n = self.num_states();
        if desired_poles.len() != n {
            return Err(SymplexError::InvalidArgument {
                operation: "StateSpace::ackermann",
                reason: format!("need {n} desired poles, got {}", desired_poles.len()),
            });
        }

        let ctrb = self.controllability_matrix()?;
        if ctrb.rank_decided("StateSpace::ackermann")? != n {
            return Err(SymplexError::ComputationFailed {
                operation: "StateSpace::ackermann",
                reason: "system is not controllable".into(),
            });
        }
        let ctrb_inv = ctrb.inv()?;

        // Build the desired characteristic polynomial:
        // p(s) = (s − p₁)(s − p₂)···(s − pₙ)
        // poly_coeffs[0] is the leading coefficient (1),
        // poly_coeffs[k] is the coefficient of s^(n-k).
        let mut poly_coeffs: Vec<Ex> = vec![self.ctx().int(1)];
        for pole in desired_poles {
            let neg_pole = -(pole.clone());
            let prev = poly_coeffs;
            poly_coeffs = vec![self.ctx().int(0); prev.len() + 1];
            for (i, c) in prev.into_iter().enumerate() {
                let c_neg_pole = &c * &neg_pole;
                poly_coeffs[i] = poly_coeffs[i].clone() + c;
                poly_coeffs[i + 1] = poly_coeffs[i + 1].clone() + c_neg_pole;
            }
        }

        // Evaluate p(A) = poly_coeffs[0]·Aⁿ + poly_coeffs[1]·Aⁿ⁻¹ + ··· + poly_coeffs[n]·I
        let mut p_a = Matrix::zeros(&self.ctx(), n, n)?;
        for (i, coeff) in poly_coeffs.iter().enumerate() {
            let power = (poly_coeffs.len() - 1 - i) as u32;
            let a_power = self.a.powi(power)?;
            p_a = p_a.add(&a_power.scale(coeff))?;
        }

        // K = eₙᵀ · C⁻¹ · p(A)
        // where eₙᵀ is the last standard basis row vector,
        // so eₙᵀ · C⁻¹ is the last row of C⁻¹.
        let last_row: Vec<Ex> = (0..n).map(|j| ctrb_inv.get(n - 1, j).clone()).collect();
        let last_row_mat = Matrix::new(vec![last_row])?; // 1×n

        last_row_mat.matmul(&p_a) // 1×n
    }
}

impl std::fmt::Display for StateSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "StateSpace(n={}, m={}, p={})\nA = {}\nB = {}\nC = {}\nD = {}",
            self.num_states(),
            self.num_inputs(),
            self.num_outputs(),
            self.a,
            self.b,
            self.c,
            self.d
        )
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Transfer Function
// ═══════════════════════════════════════════════════════════════════════════

/// A transfer function G(s) = num(s) / den(s).
///
/// Numerator and denominator are represented as symbolic expressions
/// in the Laplace variable s. This representation supports symbolic
/// manipulation: series/parallel connections, feedback loops, pole/zero
/// analysis, and evaluation.
#[derive(Clone, Debug)]
pub struct TransferFunction {
    /// Numerator polynomial in s.
    pub num: Ex,
    /// Denominator polynomial in s.
    pub den: Ex,
    /// The Laplace variable (typically "s").
    pub var: Ex,
}

impl TransferFunction {
    /// Extract a [`Context`] from this transfer function's numerator.
    fn ctx(&self) -> crate::api::context::Context {
        self.num.context()
    }

    /// Create a new transfer function G(s) = num / den.
    ///
    /// # Arguments
    ///
    /// * `num` - Numerator polynomial expression
    /// * `den` - Denominator polynomial expression
    /// * `var` - The Laplace variable (e.g., `Context::new().symbol("s")`)
    pub fn new(num: Ex, den: Ex, var: Ex) -> Self {
        TransferFunction { num, den, var }
    }

    /// Create a transfer function from coefficient slices.
    ///
    /// Coefficients are in ascending power order:
    /// `coeffs[0] + coeffs[1]*s + coeffs[2]*s² + ...`
    ///
    /// # Example
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::control::TransferFunction;
    /// let ctx = Context::new();
    /// let s = ctx.symbol("s");
    /// // G(s) = 1 / (s² + 3s + 2)
    /// let g = TransferFunction::from_coeffs(&[1], &[2, 3, 1], &s);
    /// ```
    pub fn from_coeffs(num_coeffs: &[i64], den_coeffs: &[i64], var: &Ex) -> Self {
        let ctx = var.context();
        let build_poly = |coeffs: &[i64]| -> Ex {
            let mut result = ctx.int(0);
            for (i, &c) in coeffs.iter().enumerate() {
                if c != 0 {
                    let term = if i == 0 {
                        ctx.int(c)
                    } else {
                        &ctx.int(c) * &var.powi(i as i64)
                    };
                    result = &result + &term;
                }
            }
            result
        };
        Self::new(build_poly(num_coeffs), build_poly(den_coeffs), var.clone())
    }

    /// Poles: roots of the denominator polynomial, repeated with
    /// multiplicity (as SymPy's `TransferFunction.poles()`; common factors
    /// with the numerator are **not** cancelled).
    ///
    /// `1/(s + 1)²` has the poles `[−1, −1]`.  (Before 0.41 every
    /// repeated pole was listed once, unlike [`StateSpace::poles`].)
    ///
    /// The list is empty both for a constant denominator and when the poles
    /// are not all known — a denominator that is not a polynomial in the
    /// variable, a factor without roots in closed form, multiplicities not
    /// found; it is never a part of them (up to 0.48 it could be: the
    /// solver's distinct roots, or principal roots of a transcendental
    /// denominator).  [`try_poles`](Self::try_poles) tells the cases apart.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let s = ctx.symbol("s");
    /// let g = TransferFunction::new(ctx.int(1), (&s + 1).powi(2), s.clone());
    /// assert_eq!(g.poles(), vec![ctx.int(-1), ctx.int(-1)]);
    /// ```
    pub fn poles(&self) -> Vec<Ex> {
        self.try_poles().unwrap_or_default()
    }

    /// [`poles`](Self::poles), or the error that says why they are not all
    /// known.
    ///
    /// # Errors
    ///
    /// [`SymplexError::ComputationFailed`] when the denominator is not a
    /// polynomial in the variable, or its roots are not all found with
    /// their multiplicities; [`SymplexError::InfiniteSolutions`] for the
    /// zero denominator.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let s = ctx.symbol("s");
    /// let g = TransferFunction::new(ctx.int(1), &s.powi(2) + 1, s.clone());
    /// assert_eq!(g.try_poles().unwrap().len(), 2);
    /// // no poles at all
    /// let k = TransferFunction::new(ctx.int(1), ctx.int(2), s.clone());
    /// assert!(k.try_poles().unwrap().is_empty());
    /// // infinitely many poles: refused (`poles` is empty)
    /// let d = TransferFunction::new(ctx.int(1), &s.exp() + 1, s.clone());
    /// assert!(d.try_poles().is_err());
    /// assert!(d.poles().is_empty());
    /// ```
    pub fn try_poles(&self) -> Result<Vec<Ex>, SymplexError> {
        try_roots_with_multiplicity(&self.den, &self.var, "TransferFunction::try_poles")
    }

    /// Zeros: roots of the numerator polynomial, repeated with
    /// multiplicity (as SymPy's `TransferFunction.zeros()`).
    ///
    /// The list is empty both for a constant numerator and when the zeros
    /// are not all known, never a part of them, as for
    /// [`poles`](Self::poles); [`try_zeros`](Self::try_zeros) tells the
    /// cases apart.
    pub fn zeros(&self) -> Vec<Ex> {
        self.try_zeros().unwrap_or_default()
    }

    /// [`zeros`](Self::zeros), or the error that says why they are not all
    /// known.
    ///
    /// # Errors
    ///
    /// As [`try_poles`](Self::try_poles), for the numerator.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let s = ctx.symbol("s");
    /// let g = TransferFunction::new(&s - 3, (&s + 1).powi(2), s.clone());
    /// assert_eq!(g.try_zeros().unwrap(), vec![ctx.int(3)]);
    /// ```
    pub fn try_zeros(&self) -> Result<Vec<Ex>, SymplexError> {
        try_roots_with_multiplicity(&self.num, &self.var, "TransferFunction::try_zeros")
    }

    /// DC gain: `lim_{s→0} G(s)` (SymPy: `limit(G, s, 0)`).
    ///
    /// The steady-state gain for a step input: `num(0)/den(0)`, complex
    /// infinity `zoo` for a pole at the origin, and for a pole-zero
    /// cancellation at the origin (`num(0) = den(0) = 0`) the ratio of the
    /// lowest-order coefficients.  (Before 0.41 the cancellation gave
    /// `num(0)/den(0) = 0/0 = nan`: `s/(s² + s)` had DC gain `nan`, not 1.)
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let s = ctx.symbol("s");
    /// let g = TransferFunction::from_coeffs(&[0, 1], &[0, 1, 1], &s); // s/(s² + s)
    /// assert_eq!(g.dc_gain(), ctx.int(1));
    /// ```
    pub fn dc_gain(&self) -> Ex {
        let ctx = self.ctx();
        let zero = ctx.int(0);
        let num_0 = self.num.subs(&self.var, &zero).eval();
        let den_0 = self.den.subs(&self.var, &zero).eval();
        if !(is_exact_zero(&num_0) && is_exact_zero(&den_0)) {
            return &num_0 / &den_0;
        }
        // 0/0: cancel the common power of s through the lowest-order
        // nonzero coefficients.
        if let (Some(n), Some(d)) = (
            poly_coeffs_symbolic(&self.num, &self.var),
            poly_coeffs_symbolic(&self.den, &self.var),
        ) {
            let order = |c: &[Ex]| c.iter().position(|e| !is_exact_zero(e));
            return match (order(&n), order(&d)) {
                (None, Some(_)) => zero, // G = 0
                (Some(i), Some(j)) if i > j => zero,
                (Some(i), Some(j)) if i < j => ctx.complex_infinity(),
                (Some(i), Some(j)) => (&n[i] / &d[j]).eval(),
                (_, None) => ctx.nan(), // zero denominator
            };
        }
        (&self.num / &self.den).limit(&self.var, &zero)
    }

    /// `other`'s numerator and denominator in `self`'s Laplace variable.
    ///
    /// Each transfer function is a function of its own variable, so an
    /// `other` written in `p` is renamed to `s` before the two are combined
    /// (before 0.41 the `p` stayed in the result as a constant).
    fn other_in_var(&self, other: &TransferFunction) -> (Ex, Ex) {
        if other.var == self.var {
            (other.num.clone(), other.den.clone())
        } else {
            (
                other.num.subs(&other.var, &self.var),
                other.den.subs(&other.var, &self.var),
            )
        }
    }

    /// Series connection: G₁(s) · G₂(s).
    ///
    /// The series (cascade) connection multiplies the transfer functions:
    /// G_series = G₁ · G₂ = (num₁·num₂) / (den₁·den₂)
    ///
    /// The result is in `self`'s Laplace variable; if `other` uses another
    /// one it is renamed (as for [`parallel`](Self::parallel) and
    /// [`feedback_with`](Self::feedback_with)).
    pub fn series(&self, other: &TransferFunction) -> TransferFunction {
        let (num2, den2) = self.other_in_var(other);
        TransferFunction {
            num: &self.num * &num2,
            den: &self.den * &den2,
            var: self.var.clone(),
        }
    }

    /// Parallel connection: G₁(s) + G₂(s).
    ///
    /// The parallel connection adds the transfer functions:
    /// G_parallel = (num₁·den₂ + num₂·den₁) / (den₁·den₂)
    pub fn parallel(&self, other: &TransferFunction) -> TransferFunction {
        let (num2, den2) = self.other_in_var(other);
        TransferFunction {
            num: &(&self.num * &den2) + &(&num2 * &self.den),
            den: &self.den * &den2,
            var: self.var.clone(),
        }
    }

    /// Negative unity feedback: G(s) / (1 + G(s)).
    ///
    /// The closed-loop transfer function with unity negative feedback:
    /// G_cl = num / (den + num)
    pub fn feedback(&self) -> TransferFunction {
        TransferFunction {
            num: self.num.clone(),
            den: &self.den + &self.num,
            var: self.var.clone(),
        }
    }

    /// Feedback with controller H(s): G(s) / (1 + G(s)·H(s)).
    ///
    /// The closed-loop transfer function with feedback element H(s):
    /// G_cl = (num_G · den_H) / (den_G · den_H + num_G · num_H)
    pub fn feedback_with(&self, h: &TransferFunction) -> TransferFunction {
        let (h_num, h_den) = self.other_in_var(h);
        TransferFunction {
            num: &self.num * &h_den,
            den: &(&self.den * &h_den) + &(&self.num * &h_num),
            var: self.var.clone(),
        }
    }

    /// Evaluate the transfer function at a specific value of s.
    ///
    /// Substitutes `s_val` for the Laplace variable and evaluates:
    /// G(s_val) = num(s_val) / den(s_val)
    pub fn eval_at(&self, s_val: &Ex) -> Ex {
        let num = self.num.subs(&self.var, s_val).eval();
        let den = self.den.subs(&self.var, s_val).eval();
        &num / &den
    }

    /// State-space realisation in **controllable canonical form**.
    ///
    /// For a proper transfer function with monic-normalised denominator
    /// `sⁿ + aₙ₋₁sⁿ⁻¹ + … + a₀` and numerator `bₙsⁿ + … + b₀`:
    ///
    /// ```text
    /// A = [ 0    1    0  …  0   ]   B = [0]   C = [b₀−a₀bₙ, …, bₙ₋₁−aₙ₋₁bₙ]   D = [bₙ]
    ///     [ 0    0    1  …  0   ]       [0]
    ///     [ …                  ]       […]
    ///     [−a₀ −a₁ −a₂ … −aₙ₋₁]       [1]
    /// ```
    ///
    /// Coefficients may be symbolic.
    ///
    /// # Errors
    ///
    /// Returns [`SymplexError::InvalidArgument`] if numerator or denominator
    /// is not a polynomial in the Laplace variable, the denominator is
    /// constant, or the transfer function is improper (`deg num > deg den`).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let s = ctx.symbol("s");
    /// let g = TransferFunction::from_coeffs(&[1], &[2, 3, 1], &s); // 1/(s²+3s+2)
    /// let ss = g.to_state_space().unwrap();
    /// assert_eq!(ss.a(), &matrix![ctx, [0, 1], [-2, -3]]);
    /// assert_eq!(ss.b(), &matrix![ctx, [0], [1]]);
    /// assert_eq!(ss.c(), &matrix![ctx, [1, 0]]);
    /// // Round trip
    /// let back = ss.to_transfer_function(&s).unwrap();
    /// assert_eq!(back.den, g.den.expand());
    /// assert_eq!(back.num, g.num);
    /// ```
    pub fn to_state_space(&self) -> Result<StateSpace, SymplexError> {
        let ctx = self.ctx();
        let inv = |reason: String| SymplexError::InvalidArgument {
            operation: "TransferFunction::to_state_space",
            reason,
        };
        let den = poly_coeffs_symbolic(&self.den, &self.var)
            .ok_or_else(|| inv("denominator is not a polynomial in the Laplace variable".into()))?;
        let num = poly_coeffs_symbolic(&self.num, &self.var)
            .ok_or_else(|| inv("numerator is not a polynomial in the Laplace variable".into()))?;
        let n = den.len().saturating_sub(1);
        if n == 0 {
            return Err(inv("denominator must have degree ≥ 1".into()));
        }
        if num.len() > den.len() {
            return Err(inv(format!(
                "improper transfer function: numerator degree {} > denominator degree {}",
                num.len() - 1,
                n
            )));
        }
        // Normalise so the denominator is monic.
        let lead = &den[n];
        let a_coef: Vec<Ex> = den.iter().take(n).map(|c| (c / lead).eval()).collect();
        let mut b_coef: Vec<Ex> = num.iter().map(|c| (c / lead).eval()).collect();
        b_coef.resize(n + 1, ctx.zero());
        let bn = b_coef[n].clone();

        let a = Matrix::from_fn(n, n, |i, j| {
            if i + 1 < n {
                if j == i + 1 { ctx.one() } else { ctx.zero() }
            } else {
                -&a_coef[j]
            }
        })?;
        let b = Matrix::from_fn(n, 1, |i, _| if i + 1 == n { ctx.one() } else { ctx.zero() })?;
        let c = Matrix::from_fn(1, n, |_, j| (&b_coef[j] - &(&a_coef[j] * &bn)).eval())?;
        let d = Matrix::new(vec![vec![bn]])?;
        StateSpace::new(a, b, c, d)
    }
}

impl std::fmt::Display for TransferFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}) / ({})", self.num, self.den)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Routh-Hurwitz Stability Criterion
// ═══════════════════════════════════════════════════════════════════════════

/// Compute the Routh array for stability analysis.
///
/// Given coefficients of a characteristic polynomial ordered from
/// highest degree to lowest:
///
///   aₙsⁿ + aₙ₋₁sⁿ⁻¹ + ... + a₁s + a₀
///
/// passed as `coeffs = [aₙ, aₙ₋₁, ..., a₁, a₀]`,
/// this function builds the Routh array and returns it as a vector of rows.
///
/// The first two rows are formed from the even-indexed and odd-indexed
/// coefficients respectively. Subsequent rows are computed as:
///
/// ```text
/// routh[i][j] = (routh[i-1][0] * routh[i-2][j+1] - routh[i-2][0] * routh[i-1][j+1]) / routh[i-1][0]
/// ```
///
/// Leading zero coefficients are dropped (they do not change the
/// polynomial).  Zero tests are exact.  The two special cases follow the
/// textbook rules:
///
/// * a row that vanishes entirely is replaced by the coefficients of the
///   derivative of the auxiliary polynomial formed from the row above it
///   (roots symmetric about the origin, e.g. on the imaginary axis);
/// * a zero first entry in an otherwise nonzero row is replaced by the
///   symbol `ε` (primed if the coefficients already use that name), a
///   positive infinitesimal: the entries below are rational functions of
///   `ε` whose signs are read as `ε → 0⁺`.
///
/// (Before 0.30 zeros were detected with an `f64` threshold of `10⁻³⁰`
/// and replaced by the number `10⁻⁹`, which gave wrong sign patterns when
/// the coefficients were small, and leading zeros were kept.)
///
/// # Errors
///
/// Returns [`SymplexError::InvalidArgument`] if `coeffs` is empty or all
/// coefficients are zero.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::control::routh_array;
///
/// let ctx = Context::new();
/// // s² + 3s + 2
/// let table = routh_array(&[ctx.int(1), ctx.int(3), ctx.int(2)]).unwrap();
/// assert_eq!(table.len(), 3);
/// assert!(routh_array(&[]).is_err());
/// ```
pub fn routh_array(coeffs: &[Ex]) -> Result<Vec<Vec<Ex>>, SymplexError> {
    routh_table(coeffs, None).map(|t| t.rows)
}

/// The Routh table and whether a special case occurred in it.
struct RouthTable {
    rows: Vec<Vec<Ex>>,
    /// A zero first entry, or an entirely zero row: the polynomial has a
    /// root with non-negative real part.
    degenerate: bool,
    /// The table was stopped at its size limit: `rows` are its first ones.
    stopped: bool,
}

/// Most nodes of the entries of one row of the Routh table behind a verdict
/// ([`is_routh_stable`] answers `None` beyond it, unless something else
/// decides).  Every entry is a quotient of the two rows above it, so the
/// entries grow from row to row where nothing cancels; up to 0.60.1 the zero
/// test of an entry of one system of six states did not return.  In the
/// stability hunt (957 systems) no verdict is lost by this limit, and at
/// least three systems with poles on the imaginary axis need rows of more
/// than 1,000 nodes.
const VERDICT_ROW_NODES: usize = 4_000;

fn is_exact_zero(e: &Ex) -> bool {
    crate::domains::matrix::ex_is_zero(e).is_true()
}

/// The Routh table of `coeffs`.  With `row_nodes` (for a verdict, which is
/// read off the signs of the entries and not off their form) an entry
/// without symbols is written shorter where it can be
/// ([`shorter_constant`]), and the table is stopped at the first row with
/// more nodes.
fn routh_table(coeffs: &[Ex], row_nodes: Option<usize>) -> Result<RouthTable, SymplexError> {
    if coeffs.is_empty() {
        return Err(SymplexError::invalid_argument(
            "routh_array",
            "coefficients must not be empty",
        ));
    }
    // Leading zeros do not change the polynomial.
    let first_nonzero = coeffs.iter().position(|c| !is_exact_zero(c));
    let Some(start) = first_nonzero else {
        return Err(SymplexError::invalid_argument(
            "routh_array",
            "the zero polynomial has no Routh array",
        ));
    };
    let coeffs = &coeffs[start..];
    let lead = &coeffs[0];
    let ctx = lead.context();

    let n = coeffs.len();
    if n == 1 {
        return Ok(RouthTable {
            rows: vec![vec![lead.clone()]],
            degenerate: false,
            stopped: false,
        });
    }

    // Number of columns in the Routh table
    let num_cols = n.div_ceil(2);

    // Build first row: even-indexed coefficients (a_n, a_{n-2}, a_{n-4}, ...)
    let mut row0: Vec<Ex> = Vec::with_capacity(num_cols);
    for i in (0..n).step_by(2) {
        row0.push(coeffs[i].clone());
    }
    // Pad with zeros if needed
    while row0.len() < num_cols {
        row0.push(coeffs[0].context().int(0));
    }

    // Build second row: odd-indexed coefficients (a_{n-1}, a_{n-3}, ...)
    let mut row1: Vec<Ex> = Vec::with_capacity(num_cols);
    for i in (1..n).step_by(2) {
        row1.push(coeffs[i].clone());
    }
    // Pad with zeros if needed
    while row1.len() < num_cols {
        row1.push(coeffs[0].context().int(0));
    }

    let mut table: Vec<Vec<Ex>> = vec![row0, row1];
    let mut degenerate = false;
    // The infinitesimal of the ε method, named apart from the input's symbols.
    let epsilon = {
        let used: Vec<String> = coeffs
            .iter()
            .flat_map(|c| c.free_symbols())
            .map(|s| s.to_string())
            .collect();
        let mut name = String::from("ε");
        while used.contains(&name) {
            name.push('\'');
        }
        ctx.symbol(&name)
    };

    // Build subsequent rows (row i belongs to the power s^(n-1-i)).
    let total_rows = n;
    for i in 2..=total_rows {
        // Special cases in row i − 1 (the row about to become the pivot).
        let last = i - 1;
        if table[last].iter().all(is_exact_zero) {
            // Auxiliary polynomial A(s) = Σₖ row[k]·s^(d−2k) of the row
            // above, d = n − 1 − (last − 1); replace the zero row by A′.
            degenerate = true;
            let d = (n - 1 - (last - 1)) as i64;
            let above = table[last - 1].clone();
            let deriv: Vec<Ex> = above
                .iter()
                .enumerate()
                .map(|(k, c)| (c * (d - 2 * k as i64)).eval())
                .collect();
            table[last] = deriv;
        }
        if is_exact_zero(&table[last][0]) {
            degenerate = true;
            table[last][0] = epsilon.clone();
        }
        if i == total_rows {
            break;
        }
        let prev = &table[i - 1];
        let prev2 = &table[i - 2];
        let pivot = prev[0].clone();

        let mut new_row: Vec<Ex> = Vec::with_capacity(num_cols);
        for j in 0..(num_cols - 1) {
            let prev2_j1 = if j + 1 < prev2.len() {
                prev2[j + 1].clone()
            } else {
                coeffs[0].context().int(0)
            };
            let prev_j1 = if j + 1 < prev.len() {
                prev[j + 1].clone()
            } else {
                coeffs[0].context().int(0)
            };
            // routh[i][j] = (pivot * prev2[j+1] - prev2[0] * prev[j+1]) / pivot
            let numerator = &(&pivot * &prev2_j1) - &(&prev2[0] * &prev_j1);
            let mut entry = (&numerator / &pivot).eval();
            if entry.contains(&epsilon) {
                entry = entry.ratsimp();
            } else if row_nodes.is_some() && entry.is_constant() {
                entry = shorter_constant(entry);
            }
            new_row.push(entry);
        }
        if let Some(most) = row_nodes {
            let nodes: usize = new_row
                .iter()
                .map(|e| crate::domains::matrix::tree_size_capped(e, most))
                .sum();
            if nodes > most {
                return Ok(RouthTable {
                    rows: table,
                    degenerate,
                    stopped: true,
                });
            }
        }
        // Last column is always zero (or not needed), pad if row is too short
        if new_row.is_empty() {
            new_row.push(coeffs[0].context().int(0));
        }
        table.push(new_row);
    }

    Ok(RouthTable {
        rows: table,
        degenerate,
        stopped: false,
    })
}

/// A constant of more than `NESTED_NODES` nodes in normal form, when that
/// is shorter: in its number field when it is built from square roots and
/// `i`, otherwise as a rational function of the constants in it (`π`,
/// `sin(10⁻³⁰)`).  A smaller one is left as it is: a zero written as a factor
/// (`√2 + √3 − √(5 + 2√6)` times something) is proved zero, and need not be
/// when it is multiplied out.
fn shorter_constant(e: Ex) -> Ex {
    const NESTED_NODES: usize = 400;
    let nodes = |x: &Ex| crate::domains::matrix::tree_size_capped(x, 100 * VERDICT_ROW_NODES);
    if nodes(&e) <= NESTED_NODES {
        return e;
    }
    let normal = crate::domains::linalg::algebraic_constant_normal_form(&e)
        .unwrap_or_else(|| crate::domains::matrix::parametric_normal(&e));
    if nodes(&normal) < nodes(&e) {
        normal
    } else {
        e
    }
}

/// A real number enclosed between two rational ones.
#[derive(Clone)]
struct Enclosure {
    lo: Q,
    hi: Q,
}

impl Enclosure {
    /// The constant `e`, known to be real, to `digits` significant digits;
    /// `None` when it does not evaluate.
    fn of(e: &Ex, digits: u32) -> Option<Enclosure> {
        /// Beyond this decimal exponent the power of ten is not formed.
        const MOST_EXPONENT: u64 = 100_000;
        if let Some(q) = e.as_rational() {
            return Some(Enclosure {
                lo: q.clone(),
                hi: q,
            });
        }
        let value = {
            let inner = e.inner.read();
            crate::transforms::evalf::const_value(&inner.arena, e.raw_id(), digits).ok()?
        };
        // The digits are certified: the error is at most a unit of the last
        // one.  Three digits are left as a margin.
        if !value.re_sign().is_nonzero().is_true() {
            return None;
        }
        let v = value.re_decimal()?.to_ratio(MOST_EXPONENT)?;
        let unit = num_traits::pow(BigInt::from(10), digits.saturating_sub(3) as usize);
        let radius = num_traits::Signed::abs(&v) / Q::from_integer(unit);
        Some(Enclosure {
            lo: &v - &radius,
            hi: v + radius,
        })
    }

    /// The sign: `POSITIVE`, `NEGATIVE`, or `REAL` when 0 is enclosed.
    fn sign(&self) -> SignSet {
        use num_traits::Signed;
        if self.lo.is_positive() {
            SignSet::POSITIVE
        } else if self.hi.is_negative() {
            SignSet::NEGATIVE
        } else {
            SignSet::REAL
        }
    }

    /// `self − a·b/c`, with its ends rounded outwards to `bits` significant
    /// bits; `None` when `c` may be 0.
    fn minus_ratio(&self, a: &Self, b: &Self, c: &Self, bits: u64) -> Option<Self> {
        if c.sign() == SignSet::REAL {
            return None;
        }
        let ends = |x: [Q; 4]| -> (Q, Q) {
            let [mut lo, mut hi] = [x[0].clone(), x[0].clone()];
            for v in x {
                if v < lo {
                    lo = v;
                } else if v > hi {
                    hi = v;
                }
            }
            (lo, hi)
        };
        let (lo, hi) = ends([&a.lo * &b.lo, &a.lo * &b.hi, &a.hi * &b.lo, &a.hi * &b.hi]);
        let (lo, hi) = ends([&lo / &c.lo, &lo / &c.hi, &hi / &c.lo, &hi / &c.hi]);
        Some(Enclosure {
            lo: rounded(&(&self.lo - hi), bits, false),
            hi: rounded(&(&self.hi - lo), bits, true),
        })
    }
}

/// `q` to about `bits` significant bits, not below it (`up`) or not above it.
fn rounded(q: &Q, bits: u64, up: bool) -> Q {
    let size = |n: &BigInt| i64::try_from(n.bits()).unwrap_or(i64::MAX / 4);
    let shift = i64::try_from(bits).unwrap_or(i64::MAX / 4) - size(q.numer()) + size(q.denom());
    let by = BigInt::from(1) << shift.unsigned_abs();
    let scale = if shift >= 0 {
        Q::from_integer(by)
    } else {
        Q::new(BigInt::from(1), by)
    };
    let scaled = q * &scale;
    let whole = if up { scaled.ceil() } else { scaled.floor() };
    whole / scale
}

/// The verdict of the Routh criterion for a polynomial with **constant**
/// coefficients proved real (highest power first, the leading one proved
/// nonzero), from certified enclosures of the coefficients with `digits`
/// significant digits: the first column of the table in interval
/// arithmetic.  `True` and `False` are proofs — each sign read is that of an
/// enclosure that excludes 0.  `Unknown` when an entry of the first column
/// encloses 0: it may be an exact zero (a root on the imaginary axis),
/// which the table over expressions decides, or need more digits (a pair of
/// poles at a distance `d` from the axis takes about `2·log₁₀(1/d)`).
///
/// Up to 0.60.1 every polynomial went to the table over expressions, whose
/// entries are quotients nested to the depth of the degree: for a system of
/// six states with poles at a distance of 10⁻⁴⁰⁰ from the axis and
/// `sin(10⁻³⁰)` in its matrix the zero test of one entry did not return.
fn routh_by_enclosures(coeffs: &[Ex], digits: u32) -> Truth {
    let bits = 4 * u64::from(digits);
    let enclosed: Option<Vec<Enclosure>> =
        coeffs.iter().map(|e| Enclosure::of(e, digits)).collect();
    let Some(c) = enclosed else {
        return Truth::Unknown;
    };
    let Some(sign) = c.first().map(Enclosure::sign) else {
        return Truth::Unknown;
    };
    let mut above: Vec<Enclosure> = c.iter().step_by(2).cloned().collect();
    let mut row: Vec<Enclosure> = c.iter().skip(1).step_by(2).cloned().collect();
    while let (Some(top), Some(pivot)) = (above.first(), row.first()) {
        let here = pivot.sign();
        if here == SignSet::REAL {
            return Truth::Unknown;
        }
        if here != sign {
            return Truth::False;
        }
        // The entry above a missing one is carried down unchanged.
        let next: Option<Vec<Enclosure>> = above
            .iter()
            .skip(1)
            .enumerate()
            .map(|(j, x)| match row.get(j + 1) {
                Some(y) => x.minus_ratio(top, y, pivot, bits),
                None => Some(x.clone()),
            })
            .collect();
        let Some(next) = next else {
            return Truth::Unknown;
        };
        above = std::mem::replace(&mut row, next);
    }
    Truth::True
}

/// Check Routh-Hurwitz stability: all first-column entries must be positive
/// (or all negative) for stability.
///
/// Given coefficients of a characteristic polynomial from highest degree
/// to lowest (`coeffs = [aₙ, aₙ₋₁, ..., a₁, a₀]`), builds the Routh
/// array and checks for sign changes in the first column.
///
/// Returns `Some(true)` if stable (no sign changes), `Some(false)` if
/// unstable (sign changes, or a zero first-column entry / zero row, which
/// means a root with non-negative real part), or `None` if stability cannot
/// be determined symbolically.  Leading zero coefficients are ignored; an
/// empty or all-zero coefficient list is `Some(false)`.
///
/// A coefficient that is provably zero or of the opposite sign to the
/// leading one is `Some(false)` before the table is consulted (a Hurwitz
/// polynomial has all its coefficients of one sign); this decides symbolic
/// coefficients whose table entries are undecidable: `s³ + (k − 1)·s² −
/// k·s + 1` with `k > 0` (before 0.41 `None`: the sign of `k − 1` is
/// unknown).
///
/// The criterion is one of **real** polynomials of a known degree, and
/// every verdict is a proof: the leading coefficient must be proved
/// nonzero, every coefficient proved real (a symbol without assumptions
/// may be complex: declare it real or positive), and every sign read from
/// the table proved — otherwise the answer is `None`.  A polynomial `p`
/// with constant coefficients that are not all real is decided through
/// `p·p̄` (`p̄` with the conjugate coefficients): its coefficients are real,
/// and its roots are those of `p` and their conjugates, with the same real
/// parts.  And whatever the coefficients are, the roots sum to
/// `−aₙ₋₁/aₙ`: when the real part of that quotient is proved `≤ 0`, one
/// root has a real part `≥ 0` and the answer is `Some(false)`.  Up to 0.59
/// a coefficient or table entry that was not positive and not zero counted
/// as negative, also when it was not real: `i·s + 1 − i` (root `1 + i`)
/// was `Some(true)` and `s + 1 + i` (root `−1 − i`) `Some(false)`.
///
/// # Examples
///
/// ```
/// use symplex::control::is_routh_stable;
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let i = ctx.i_unit();
/// // s² + 3s + 2 = (s + 1)(s + 2)
/// assert_eq!(is_routh_stable(&[ctx.int(1), ctx.int(3), ctx.int(2)]), Some(true));
/// // s² + 1: roots ±i on the axis
/// assert_eq!(is_routh_stable(&[ctx.int(1), ctx.int(0), ctx.int(1)]), Some(false));
/// // i·s + 1 − i: the root is 1 + i
/// assert_eq!(is_routh_stable(&[i.clone(), &ctx.int(1) - &i]), Some(false));
/// // s + 1 + i: the root is −1 − i
/// assert_eq!(is_routh_stable(&[ctx.int(1), &ctx.int(1) + &i]), Some(true));
/// // a symbol without assumptions may be complex: not decided
/// let k = ctx.symbol("k");
/// assert_eq!(is_routh_stable(&[ctx.int(1), ctx.int(1), k]), None);
/// ```
pub fn is_routh_stable(coeffs: &[Ex]) -> Option<bool> {
    routh_verdict(coeffs, true).known()
}

/// [`is_routh_stable`]; with `complex`, a polynomial with constant
/// coefficients not all proved real is decided through `p·p̄` (once: the
/// coefficients of the product are real, and when that is not proved there
/// is no verdict).
/// `True`: every root is proved in the open left half-plane; `False`: a
/// root is proved to have a real part `≥ 0`; `Unknown`: neither.
fn routh_verdict(coeffs: &[Ex], complex: bool) -> Truth {
    let mut significant = coeffs.iter().skip_while(|c| is_exact_zero(c));
    // An empty or zero coefficient list: not stable.
    let Some(lead) = significant.next() else {
        return Truth::False;
    };
    let rest: Vec<&Ex> = significant.collect();
    let lead_sign = proved_sign(lead);
    if rest.is_empty() {
        // A constant: no roots when it is not zero.
        return match lead_sign.is_nonzero() {
            Truth::True => Truth::True,
            Truth::False | Truth::Unknown => Truth::Unknown,
        };
    }

    // Whatever the coefficients are, the roots sum to −aₙ₋₁/aₙ: when the
    // real part of that quotient is proved ≤ 0, a root has a real part ≥ 0.
    if lead_sign.is_nonzero().is_true()
        && real_part_sign(&(rest[0] / lead)).is_nonpositive().is_true()
    {
        return Truth::False;
    }

    // From here on the criterion of real polynomials: every coefficient is
    // proved real and the degree is known (the leading coefficient has a
    // proved sign).
    let signs: Vec<SignSet> = rest.iter().map(|c| proved_sign_or_zero(c)).collect();
    if !lead_sign.is_real().is_true() || !signs.iter().all(|s| s.is_real().is_true()) {
        // Through p·p̄ for constants only: with symbols the table of twice
        // the degree swells, and its entries are rarely decided.
        if !complex || !lead.is_constant() || !rest.iter().all(|c| c.is_constant()) {
            return Truth::Unknown;
        }
        // p·p̄, highest power first: cₖ = Σ aᵢ·conj(aₖ₋ᵢ).
        let p: Vec<&Ex> = std::iter::once(lead).chain(rest.iter().copied()).collect();
        let zero = lead.context().zero();
        let product: Vec<Ex> = (0..2 * p.len() - 1)
            .map(|k| {
                let mut c = zero.clone();
                for (i, a) in p.iter().enumerate() {
                    if let Some(b) = k.checked_sub(i).and_then(|j| p.get(j)) {
                        c = &c + &(*a * &b.conjugate());
                    }
                }
                c.expand()
            })
            .collect();
        return routh_verdict(&product, false);
    }
    let (same, opposite) = if lead_sign == SignSet::POSITIVE {
        (SignSet::POSITIVE, SignSet::NEGATIVE)
    } else if lead_sign == SignSet::NEGATIVE {
        (SignSet::NEGATIVE, SignSet::POSITIVE)
    } else {
        return Truth::Unknown;
    };
    // Necessary condition: a Hurwitz polynomial has all its coefficients
    // nonzero and of the leading coefficient's sign (see above).
    if signs
        .iter()
        .any(|s| s.is_in(SignSet::ZERO.union(opposite)).is_true())
    {
        return Truth::False;
    }
    // The table, built only now (its entries swell with symbolic
    // coefficients).
    let by_table = || table_verdict(coeffs, same, opposite);
    if !lead.is_constant() || !rest.iter().all(|c| c.is_constant()) {
        return by_table();
    }
    // Constants: certified enclosures decide unless an entry of the first
    // column is zero or closer to it than their digits, and an exact zero
    // is seen in the table.  The enclosures come first at every precision:
    // they take half a second together, where a zero test of an entry of
    // the table can take several.
    let p: Vec<Ex> = std::iter::once(lead)
        .chain(rest.iter().copied())
        .cloned()
        .collect();
    routh_by_enclosures(&p, 40)
        .if_unknown(|| routh_by_enclosures(&p, 400))
        .if_unknown(|| routh_by_enclosures(&p, 1_600))
        .if_unknown(by_table)
}

/// The verdict read off the Routh table over expressions, for a leading
/// coefficient of the proved sign `same` (`opposite` is the other one).
fn table_verdict(coeffs: &[Ex], same: SignSet, opposite: SignSet) -> Truth {
    // Its only errors are an empty or zero list.
    let Ok(table) = routh_table(coeffs, Some(VERDICT_ROW_NODES)) else {
        return Truth::False;
    };
    // A zero in the first column (proved): a root with a real part ≥ 0,
    // whatever the entries above it are — one of them being zero says the
    // same.
    if table.degenerate {
        return Truth::False;
    }

    // All first-column entries must have the sign of the leading
    // coefficient.  Each is a rational function of real coefficients, so
    // it is real where it has a value; its sign must be proved (certified
    // evaluation, the assumption system), from the top: an entry of the
    // opposite sign below entries of proved sign is a sign change.
    for row in &table.rows {
        let sign = proved_sign(&row[0]).intersect(SignSet::REAL);
        if sign == opposite {
            return Truth::False;
        }
        if sign != same {
            return Truth::Unknown;
        }
    }
    if table.stopped {
        return Truth::Unknown;
    }
    Truth::True
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_space_basic_construction() {
        let ctx = crate::api::context::Context::new();
        let a = Matrix::new(vec![
            vec![ctx.int(0), ctx.int(1)],
            vec![ctx.int(-2), ctx.int(-3)],
        ])
        .unwrap();
        let b = Matrix::new(vec![vec![ctx.int(0)], vec![ctx.int(1)]]).unwrap();
        let c = Matrix::new(vec![vec![ctx.int(1), ctx.int(0)]]).unwrap();
        let d = Matrix::new(vec![vec![ctx.int(0)]]).unwrap();
        let ss = StateSpace::new(a, b, c, d).unwrap();
        assert_eq!(ss.num_states(), 2);
        assert_eq!(ss.num_inputs(), 1);
        assert_eq!(ss.num_outputs(), 1);
    }

    #[test]
    fn transfer_function_basic_display() {
        let ctx = crate::api::context::Context::new();
        let s = ctx.symbol("s");
        let tf = TransferFunction::new(ctx.int(1), &s * &s + &s * 3 + 2, s);
        let display = format!("{tf}");
        assert!(
            display.contains("/"),
            "Display should show fraction: {display}"
        );
    }

    #[test]
    fn routh_array_row_count() {
        let ctx = crate::api::context::Context::new();
        // s^2 + 3s + 2 → 3 coefficients → 3 rows
        let coeffs = vec![ctx.int(1), ctx.int(3), ctx.int(2)];
        let table = routh_array(&coeffs).unwrap();
        assert_eq!(table.len(), 3);
    }
}
