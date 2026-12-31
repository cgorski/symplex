//! Definite / improper / numeric integration methods on [`Ex`].

use tracing::debug_span;

use crate::api::expr::{Ex, Expr, Numeric};
use crate::base::budget;
use crate::base::errors::SymplexError;
use crate::base::interval::Interval;
use crate::base::node::ExprNode;
use crate::calculus::definite::{self, QuadOpts, QuadResult, QuadRule};

/// The error `integrate_numeric_with` states for an `f64` value, in units of
/// QUADPACK's estimate.
const STATED_ERROR: f64 = 16.0;

/// The share of the tolerance that the rounding of the integrand may take
/// when the rule's own error estimate has used it up: the rule then runs once
/// more with less.
const ROUNDING_SHARE: f64 = 1.0 / 16.0;

impl Expr<Numeric> {
    /// Compute the definite integral `∫_lo^hi self dvar`.
    ///
    /// Unlike a naive `F(hi) − F(lo)`, this locates singularities of the
    /// integrand inside the interval, treats infinite bounds and endpoint
    /// singularities as improper integrals via one-sided limits, applies
    /// symmetry shortcuts, resolves `Abs`/`Sign`/`Heaviside`/`DiracDelta`/
    /// `Piecewise` integrands, and consults a table of classical improper
    /// integrals when no elementary antiderivative exists.
    ///
    /// If the integral is divergent or cannot be evaluated the result is an
    /// **unevaluated** definite-integral node `Integral(f, x, lo, hi)`
    /// (see [`definite_integral_node`](Self::definite_integral_node)) —
    /// never a wrong finite number.  Use
    /// [`try_integrate_definite`](Self::try_integrate_definite) to
    /// distinguish "diverges" from "could not compute".
    ///
    /// With parameters, a closed form is returned only where it holds for
    /// every allowed value of them: no principal branch in the
    /// antiderivative (`ln`, `atan`, powers) can jump along `[lo, hi]`, and
    /// no pole of the integrand can lie on it.  A parameter is what its
    /// assumptions say, so an unassumed one may be complex (decision D4):
    /// `∫₀¹ dx/(x + a − i)` stays unevaluated, since the pole `x = −a + i`
    /// is on `[0, 1]` for `a = −1/2 + i`, while for a declared-real `a` it
    /// is `ln(a − i + 1) − ln(a − i)`.  Where that cannot be decided the
    /// integral is left unevaluated rather than split into cases, with one
    /// exception: a closed form that holds for every nonzero value of a real
    /// parameter is returned with that condition.  For a declared-real `a`,
    /// `∫₀¹ dx/(x² + a²)` is `Piecewise((atan(1/a)/a, a ≠ 0), (the
    /// unevaluated integral, True))`; declare `a` nonzero or positive to get
    /// the plain value.  [`has_unevaluated`](Self::has_unevaluated) is `true`
    /// for such an answer.
    ///
    /// If `self` is, or contains, such a node, the inner integrals are
    /// evaluated first (innermost out), so nested integrals can be built up
    /// with repeated calls.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    ///
    /// // ∫₀¹ x² dx = 1/3
    /// let v = x.powi(2).integrate_definite(&x, &ctx.int(0), &ctx.int(1));
    /// assert_eq!(format!("{v}"), "1/3");
    ///
    /// // ∫₀^∞ e^{−x} dx = 1
    /// let v = (-&x).exp().integrate_definite(&x, &ctx.int(0), &ctx.infinity());
    /// assert_eq!(format!("{v}"), "1");
    ///
    /// // ∫₋∞^∞ e^{−x²} dx = √π
    /// let v = (-x.powi(2)).exp().integrate_definite(&x, &ctx.neg_infinity(), &ctx.infinity());
    /// assert_eq!(format!("{v}"), "sqrt(pi)");
    ///
    /// // ∫₋₁¹ x⁻² dx diverges: the result stays unevaluated, bounds intact.
    /// let v = x.powi(-2).integrate_definite(&x, &ctx.int(-1), &ctx.int(1));
    /// assert!(v.has_unevaluated());
    /// assert!(v.is_definite_integral());
    /// assert_eq!(format!("{v}"), "Integral(x^(-2), x, -1, 1)");
    ///
    /// // ∫₀¹ xˣ dx has no closed form; the node still has a numeric value.
    /// let v = x.pow(&x).integrate_definite(&x, &ctx.int(0), &ctx.int(1));
    /// assert!(v.is_definite_integral());
    /// assert!((v.eval_f64().unwrap() - 0.7834305107).abs() < 1e-8);
    /// ```
    #[must_use = "returns the definite integral value"]
    pub fn integrate_definite(&self, var: &Ex, lo: &Ex, hi: &Ex) -> Ex {
        let var_id = self.checked_id(var);
        let lo_id = self.checked_id(lo);
        let hi_id = self.checked_id(hi);
        let _span =
            debug_span!("integrate_definite", expr = ?self.raw_id(), var = ?var_id).entered();
        let mut inner = self.inner.write();
        let id = match definite::integrate_definite(
            &mut inner.arena,
            self.raw_id(),
            var_id,
            lo_id,
            hi_id,
        ) {
            Ok(id) => id,
            Err(_) => definite::unevaluated_definite(
                &mut inner.arena,
                self.raw_id(),
                var_id,
                lo_id,
                hi_id,
            ),
        };
        drop(inner);
        self.wrap(id)
    }

    /// Like [`integrate_definite`](Self::integrate_definite), but returns
    /// `Err` instead of an unevaluated form.
    ///
    /// * [`SymplexError::Divergent`] — the integral was proven to diverge,
    /// * [`SymplexError::ComputationFailed`] — no closed form could be
    ///   established, or the result still contains an unevaluated form
    ///   (a `DefiniteIntegral`, `Integral`, `Limit`, … node),
    /// * [`SymplexError::InvalidArgument`] — `var` is not a symbol.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    ///
    /// let r = x.powi(-2).try_integrate_definite(&x, &ctx.int(-1), &ctx.int(1));
    /// assert!(matches!(r, Err(SymplexError::Divergent { .. })));
    ///
    /// let v = x.ln().try_integrate_definite(&x, &ctx.int(0), &ctx.int(1)).unwrap();
    /// assert_eq!(format!("{v}"), "-1");
    /// ```
    pub fn try_integrate_definite(&self, var: &Ex, lo: &Ex, hi: &Ex) -> Result<Ex, SymplexError> {
        let var_id = self.checked_id(var);
        let lo_id = self.checked_id(lo);
        let hi_id = self.checked_id(hi);
        let _span =
            debug_span!("try_integrate_definite", expr = ?self.raw_id(), var = ?var_id).entered();
        let mut inner = self.inner.write();
        let id =
            definite::integrate_definite(&mut inner.arena, self.raw_id(), var_id, lo_id, hi_id)?;
        let unevaluated = crate::base::walk::has_unevaluated(&inner.arena, id);
        drop(inner);
        if unevaluated {
            return Err(SymplexError::computation_failed(
                "integrate_definite",
                "result contains unevaluated forms",
            ));
        }
        Ok(self.wrap(id))
    }

    /// Build the formal, unevaluated definite integral `∫_lo^hi self dvar`
    /// **without** attempting to evaluate it.
    ///
    /// Useful for display, LaTeX, and formal manipulation (differentiation
    /// by the Leibniz rule, substitution into the bounds, numeric
    /// evaluation by quadrature).  Only the cheap structural folds are
    /// applied: `lo == hi` gives `0`, an integrand free of `var` over a
    /// finite interval gives `self · (hi − lo)`, and numeric bounds with
    /// `lo > hi` are reordered with a sign flip.  To evaluate the node
    /// later, call [`eval_integrals`](Self::eval_integrals) on it (or on any
    /// expression containing it).
    ///
    /// The integration variable is bound inside the integrand: it is not
    /// reported by [`free_symbols`](Self::free_symbols) and is not touched
    /// by [`subs`](Self::subs); the bounds are in the enclosing scope.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let t = ctx.symbol("t");
    ///
    /// let node = x.sin().definite_integral_node(&x, &ctx.int(0), &t);
    /// assert!(node.is_definite_integral());
    /// assert!(node.has_unevaluated());
    /// assert_eq!(format!("{node}"), "Integral(sin(x), x, 0, t)");
    /// assert_eq!(node.to_latex(), r"\int_{0}^{t} \sin\left(x\right)\, dx");
    ///
    /// // Only `t` is free; `x` is bound.
    /// assert_eq!(node.free_symbols().len(), 1);
    ///
    /// // Leibniz rule: d/dt ∫₀ᵗ sin(x) dx = sin(t).
    /// assert_eq!(format!("{}", node.diff(&t)), "sin(t)");
    ///
    /// // Evaluating recovers the closed form 1 − cos(t).
    /// let v = node.eval_integrals();
    /// assert_eq!(format!("{v}"), "-cos(t) + 1");
    /// ```
    #[must_use = "returns the formal definite integral node"]
    pub fn definite_integral_node(&self, var: &Ex, lo: &Ex, hi: &Ex) -> Ex {
        let var_id = self.checked_id(var);
        let lo_id = self.checked_id(lo);
        let hi_id = self.checked_id(hi);
        let mut inner = self.inner.write();
        let id = inner
            .arena
            .definite_integral(self.raw_id(), var_id, lo_id, hi_id);
        drop(inner);
        self.wrap(id)
    }

    /// Is this expression an unevaluated definite integral node
    /// (`Integral(f, x, lo, hi)`)?
    ///
    /// Only the root node is inspected; use
    /// [`has_unevaluated`](Self::has_unevaluated) to search the whole tree.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// // No closed form → the node comes back.
    /// let v = x.pow(&x).integrate_definite(&x, &ctx.int(0), &ctx.int(1));
    /// assert!(v.is_definite_integral());
    /// // Closed form → a number.
    /// let v = x.integrate_definite(&x, &ctx.int(0), &ctx.int(1));
    /// assert!(!v.is_definite_integral());
    /// ```
    #[must_use]
    pub fn is_definite_integral(&self) -> bool {
        let inner = self.inner.read();
        matches!(
            inner.arena.node(self.raw_id()),
            ExprNode::DefiniteIntegral(..)
        )
    }

    /// Evaluate every formal definite-integral node in this expression,
    /// innermost first.
    ///
    /// This is the "doit" operation for `Integral(f, x, lo, hi)` nodes (the
    /// analogue of [`eval_derivatives`](Self::eval_derivatives) for
    /// `Derivative`): each node is run through the definite integrator and
    /// replaced by its closed form.  Nodes that still cannot be evaluated —
    /// no closed form, or a proven divergence — are left in place, so the
    /// result is never a wrong finite number; check with
    /// [`has_unevaluated`](Self::has_unevaluated).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let t = ctx.symbol("t");
    ///
    /// // d/dt ∫₀¹ sin(t·x) dx = ∫₀¹ x·cos(t·x) dx, then evaluate it.
    /// let node = (&t * &x).sin().definite_integral_node(&x, &ctx.int(0), &ctx.int(1));
    /// let d = node.diff(&t);
    /// assert!(d.is_definite_integral());
    /// let v = d.eval_integrals();
    /// assert!(!v.has_unevaluated(), "{v}");
    ///
    /// // No closed form: the node is returned unchanged.
    /// let n = x.pow(&x).definite_integral_node(&x, &ctx.int(0), &ctx.int(1));
    /// assert!(n.eval_integrals().is_definite_integral());
    /// ```
    #[must_use = "returns the expression with definite integrals evaluated"]
    pub fn eval_integrals(&self) -> Ex {
        let _span = debug_span!("eval_integrals", expr = ?self.raw_id()).entered();
        let id = {
            let mut inner = self.inner.write();
            definite::evaluate_inner_definite(&mut inner.arena, self.raw_id())
        };
        self.wrap(id)
    }

    /// Numerically integrate `self` over `[lo, hi]` to the default
    /// [`QuadOpts`] tolerance, `max(10⁻¹², 10⁻¹⁰·|value|)`: adaptive
    /// Gauss–Kronrod (G7/K15) quadrature in `f64`, and where its error
    /// estimate exceeds the tolerance the arbitrary-precision quadrature of
    /// [`integrate_numeric_with`](Self::integrate_numeric_with).
    ///
    /// Infinite bounds are supported.  The integrand is compiled with
    /// [`compile`](Self::compile), so it must contain no free symbols other
    /// than `var` and only nodes the compiler supports.
    ///
    /// A value is returned only when its error estimate is within the
    /// tolerance.  It is an **estimate with a checked error**, not a proof:
    /// two successive rules agree, and every place where a term of the
    /// integrand is known to concentrate was sampled.  An integrand with a
    /// narrow feature that its formula does not show can still be
    /// misjudged; give such points explicitly
    /// ([`integrate_numeric_decimal`](Self::integrate_numeric_decimal) takes
    /// them).  Up to 0.60.1 the places were not sampled: the density of
    /// `1/2·Normal(−64, 1) + 1/2·Normal(0, 1)` over ℝ was `0.5`.
    ///
    /// Before 0.44 an estimate up to 1000 times the tolerance
    /// was accepted, and next to a singularity at a nonzero end the estimate
    /// itself was too small: `∫₀¹ dx/√(1 − x)` was `1.9999999898808887`,
    /// `∫₀¹ log²(1 − x)/√(1 − x) dx` `15.99998` (both now exact to the last
    /// digit or two).
    ///
    /// # Errors
    ///
    /// * [`SymplexError::FreeSymbol`] — another free symbol is present,
    /// * [`SymplexError::NotImplemented`] — the integrand contains a node
    ///   that cannot be compiled to `f64` code,
    /// * [`SymplexError::Unevaluable`] — a bound is not a real number, or the
    ///   integrand contains `DiracDelta` of `var` (a distribution, 0 at every
    ///   point a quadrature samples; before 0.43 `∫₋₁¹ δ(x) dx` was `0`),
    /// * [`SymplexError::ComputationFailed`] — neither quadrature reached
    ///   the tolerance (e.g. a divergent integral), the integrand has more
    ///   than 10,000 poles, kinks or steps in the range (`Γ(9·10¹⁸x)` on
    ///   `[−1, 1]`: up to 0.49 a search of minutes), or a kink or step the
    ///   breakpoint scan cannot place could not be located numerically,
    /// * [`SymplexError::Divergent`] — the arbitrary-precision quadrature
    ///   met terms that do not decay and a comparison test proves the
    ///   divergence (`(x − c)·f(x)`, `x·f(x)` at `±∞`, or with a factor
    ///   `ln`, tends to a nonzero limit).
    ///
    /// Bounds that round to the same `f64`, or lie within `2⁻²⁰` of each
    /// other relatively, are integrated by the arbitrary-precision quadrature
    /// with the bounds as they are, and the rounding of the bounds to `f64`
    /// counts in the error estimate otherwise: up to 0.49 `∫|sin x| dx` over
    /// `[10²⁰, 10²⁰ + 4]` was `Ok(0.0)` (it is `2.2483…`).  The integrand is
    /// split at its breakpoints (poles, kinks, steps), the periodic ones
    /// enumerated between the exact bounds; before 0.50 only an integrand
    /// with a kink was split, and `∫₋₂² tan x dx`, which diverges, was
    /// `Ok(0.0)`.
    ///
    /// On an infinite range the `f64` value is returned only when the
    /// integrand's tail beyond `|x| = 2¹⁶`, evaluated with certified bounds
    /// out to `2²⁰⁴⁸`, carries less than the tolerance or was seen by the
    /// compiled integrand.  Before 0.47 an overflow in the compiled integrand
    /// cut a divergent integral off: `∫_{−∞}^{∞} |x|/((x² + 1)π) dx` was
    /// `225.93` (`|x|/(x² + 1)` is 0 in `f64` once `x²` overflows).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    ///
    /// let v = x.sin().integrate_numeric(&x, &ctx.int(0), &ctx.pi()).unwrap();
    /// assert!((v - 2.0).abs() < 1e-10);
    ///
    /// // ∫₀^∞ e^{−x²} dx = √π/2
    /// let v = (-x.powi(2)).exp().integrate_numeric(&x, &ctx.int(0), &ctx.infinity()).unwrap();
    /// assert!((v - std::f64::consts::PI.sqrt() / 2.0).abs() < 1e-10);
    ///
    /// // A divergent integral is reported as an error, not a number.
    /// assert!(x.powi(-2).integrate_numeric(&x, &ctx.int(-1), &ctx.int(1)).is_err());
    /// ```
    ///
    /// Conditionally convergent or slowly decaying oscillatory tails (e.g.
    /// `sin(x)/x` on `[0, ∞)`) are beyond plain adaptive quadrature and
    /// also return an error; use [`integrate_definite`](Self::integrate_definite)
    /// for those.
    pub fn integrate_numeric(&self, var: &Ex, lo: &Ex, hi: &Ex) -> Result<f64, SymplexError> {
        let opts = QuadOpts::default();
        let QuadResult { value, error: err } = self.integrate_numeric_with(var, lo, hi, &opts)?;
        let tol = opts.abs_tol.max(opts.rel_tol * value.abs());
        if err > tol {
            return Err(SymplexError::computation_failed(
                "integrate_numeric",
                format!(
                    "quadrature did not converge: estimate {value} with error {err:e} (integral may diverge)"
                ),
            ));
        }
        Ok(value)
    }

    /// Numerically integrate with explicit [`QuadOpts`], returning the
    /// estimate and its error estimate as a [`QuadResult`].
    ///
    /// The `f64` adaptive Gauss–Kronrod quadrature runs first (see
    /// [`QuadResult::error`] for what its estimate covers), split at the
    /// centres of narrow peaks — complex poles next to the range, narrow
    /// Gaussians — and, for an integrand with a kink or a step (`|·|`,
    /// `sign`, `Heaviside`, `floor`, `Piecewise`, …), at its breakpoints.
    /// When its estimate exceeds the tolerance — an endpoint or interior singularity
    /// the `f64` bisection cannot resolve, a tolerance beyond `f64` — the
    /// integral is evaluated as [`integrate_numeric_decimal`](Self::integrate_numeric_decimal)
    /// evaluates it (tanh-sinh quadrature over arbitrary-precision floats,
    /// breakpoints split off, the bounds exact) to 17 digits, and
    /// that value is returned with an error of two units in its last place
    /// (`2⁻⁶⁰` for 0).  So is a run none of whose nodes came near a place
    /// where the formula shows that a term of the integrand has mass, after
    /// a second `f64` run split at those places.  So is a run whose every node gave 0 (an estimate 0
    /// with an error of 0 proves nothing: up to 0.53 `∫₀^(10³⁰⁰) e^{−1000}
    /// dx`, `5.0759588975494566·10⁻¹³⁵`, was `0` with an error of 0); when
    /// that fails, it gets the value [`eval_f64`](Self::eval_f64) gives
    /// for the integral (`0.0` for one it proves below the `f64` range), or
    /// is refused as `eval_f64` refuses it.  An estimate that is not larger
    /// than its own error estimate is all error: it is replaced by the
    /// arbitrary-precision value as well, and when that fails and the error is within
    /// the tolerance the integral is refused (up to 0.60.0 the density of
    /// `Normal(0, 10⁸⁰)` over ℝ came out `6.13·10⁻⁶⁶` with an error estimate
    /// of `4.8·10⁻⁶²`, inside the absolute tolerance; it is 1).  Nor is a
    /// piece between two breakpoints, every node of which gave 0, taken for
    /// 0 unless the integrand is an exact 0 next to its ends or below the
    /// exponent range there: a bound of what it holds next to them is added
    /// to the error estimate, and beyond the tolerance the arbitrary-precision route
    /// decides the whole range, or the integral is refused (up to 0.60.0 the
    /// integral of
    /// `e^{−x²/2}/(2√(2π)) + f(x)/2` over `(−∞, 1]`, `f` the density of
    /// `FDistribution(10⁻²⁷⁰, 1)`, was `0.1707`, the part on `[0, 1]`: the
    /// range is split at `−10²⁷⁰`, a pole of the formula of `f`, and no node
    /// of `[−10²⁷⁰, 0]` came near 0).  Otherwise
    /// the `f64` estimate is returned even if the tolerance was not met, with
    /// an error of at least its own size: no digit of it is vouched for.  (An
    /// estimate whose nodes missed a place where a term has mass is refused
    /// instead.)  The error of an `f64` value is 16 times QUADPACK's estimate
    /// (since 0.61.0; before it was the estimate itself, up to 7 times below
    /// the true error on smooth integrands): an estimate still, no bound.  To
    /// it is added what the rounding of the `f64` integrand can move the
    /// integral by, from a running error bound at the nodes (since 0.61.0);
    /// where that exceeds the tolerance — terms that absorb or cancel each
    /// other, a condition decided by rounding — the arbitrary-precision route
    /// decides, or the integral is refused (up to 0.60.1 `(x + 10²⁰)³ −
    /// 3·10²⁰x² − 3·10⁴⁰x − 10⁶⁰`, which is `x³`, was `−1.5·10⁴⁰` over
    /// `[0, 1]`).
    ///
    /// Before 0.44 the error estimate next to a singularity at a nonzero
    /// end was 30 to 60 times smaller than the error: `∫₀¹ dx/√(1 − x)` was
    /// `1.9999999898808887` with an estimate of `3.2·10⁻¹⁰`, the Beta moment
    /// `∫₀¹ x⁴e^{x/10}/(√(1 − x)·B(5, ½)) dx` `1.0952385480452325` with
    /// `4.4·10⁻¹⁰` (truly `1.0952385618059876`, mpmath); and a peak no node
    /// saw was missed: `exp(−10⁶(x − 2/3)²)·(x + 1)²cos(4x/3)` on `[0, 2]`
    /// integrated to `0` with an estimate of 0 (truly `0.0031`).
    ///
    /// # Errors
    ///
    /// As [`integrate_numeric`](Self::integrate_numeric), except that a
    /// result short of the tolerance is returned with its estimate.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::definite::QuadOpts;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let opts = QuadOpts { rel_tol: 1e-6, ..QuadOpts::default() };
    /// let r = (-x.powi(2)).exp()
    ///     .integrate_numeric_with(&x, &ctx.neg_infinity(), &ctx.infinity(), &opts)
    ///     .unwrap();
    /// assert!((r.value - std::f64::consts::PI.sqrt()).abs() < 1e-6);
    /// assert!(r.error < 1e-4);
    /// ```
    pub fn integrate_numeric_with(
        &self,
        var: &Ex,
        lo: &Ex,
        hi: &Ex,
        opts: &QuadOpts,
    ) -> Result<QuadResult, SymplexError> {
        let _call = self.inner.enter();
        budget::numeric("integrate_numeric", || {
            self.integrate_numeric_routes(var, lo, hi, opts)
        })
    }

    /// The routes of [`integrate_numeric_with`](Self::integrate_numeric_with).
    fn integrate_numeric_routes(
        &self,
        var: &Ex,
        lo: &Ex,
        hi: &Ex,
        opts: &QuadOpts,
    ) -> Result<QuadResult, SymplexError> {
        let var_id = self.checked_id(var);
        let lo_id = self.checked_id(lo);
        let hi_id = self.checked_id(hi);

        let mut inner = self.inner.write();
        let arena = &mut inner.arena;

        let var_name = match arena.node(var_id) {
            ExprNode::Symbol(sid) => arena.symbol_name(*sid).to_string(),
            _ => {
                return Err(SymplexError::invalid_argument(
                    "integrate_numeric",
                    "integration variable must be a symbol",
                ));
            }
        };

        // Bounds → f64 (infinities allowed).
        let bound_f64 = |arena: &mut crate::base::arena::Arena, id| -> Result<f64, SymplexError> {
            if id == arena.infinity() {
                return Ok(f64::INFINITY);
            }
            if id == arena.neg_infinity() {
                return Ok(f64::NEG_INFINITY);
            }
            crate::transforms::evalf::eval_const_f64(arena, id).ok_or_else(|| {
                SymplexError::unevaluable(format!(
                    "integration bound {} is not a real number",
                    arena.display(id)
                ))
            })
        };
        let a = bound_f64(arena, lo_id)?;
        let b = bound_f64(arena, hi_id)?;

        // Free symbols other than the variable.
        let evaled = crate::transforms::eval::eval(arena, self.raw_id());
        for s in crate::base::walk::free_symbols(arena, evaled) {
            if s != var_id
                && let ExprNode::Symbol(sid) = arena.node(s)
            {
                return Err(SymplexError::free_symbol(
                    arena.symbol_name(*sid).to_string(),
                ));
            }
        }

        // `DiracDelta` compiles to 0 at every point: its integral is not a
        // sum of values, and only its closed form has one (`evalf`'s exact
        // route; refused without).  Before 0.43 `∫₋₁¹ δ(x) dx` came out `0`,
        // and up to 0.51 it was refused.
        if crate::base::walk::post_order_ids(arena, evaled)
            .iter()
            .any(|&id| {
                matches!(arena.node(id), ExprNode::DiracDelta(inner)
                if crate::base::walk::contains(arena, *inner, var_id))
            })
        {
            drop(inner);
            return self.certified_quadrature(var, lo, hi);
        }

        let func = crate::output::lambdify::compile(arena, evaled, &[&var_name]).map_err(|e| {
            SymplexError::unsupported(format!(
                "integrand {} cannot be compiled for numeric quadrature: {e}",
                arena.display(evaled)
            ))
        })?;
        let (lo_f, hi_f) = if a <= b { (a, b) } else { (b, a) };
        let lo_x = crate::transforms::eval::eval(arena, lo_id);
        let hi_x = crate::transforms::eval::eval(arena, hi_id);
        // How far the `f64` bounds are from the bounds themselves.
        let rounded = [
            definite::bound_rounding(arena, lo_x, a),
            definite::bound_rounding(arena, hi_x, b),
        ];
        let moved = rounded.iter().sum::<f64>();
        let range = Interval::closed(lo_f, hi_f);
        let rounding = if a <= b {
            Interval::closed(rounded[0], rounded[1])
        } else {
            Interval::closed(rounded[1], rounded[0])
        };
        let exact = (a.is_finite() && b.is_finite()).then(|| {
            if a <= b {
                Interval::closed(lo_x, hi_x)
            } else {
                Interval::closed(hi_x, lo_x)
            }
        });
        let points = definite::quadrature_split_points(arena, evaled, var_id, lo_f, hi_f, exact)?;
        drop(inner);

        // Distinct bounds with one `f64` value (`[10²⁰, 10²⁰ + 4]`), or a
        // few thousand ulps apart: the `f64` quadrature has no interval, or
        // too few `f64` nodes, to integrate over.  Up to 0.49 it returned
        // `Ok(0.0)` for the first; the arbitrary-precision quadrature takes
        // the bounds as they are.
        if definite::f64_narrow(lo_f, hi_f) && lo_x != hi_x {
            return self.certified_quadrature(var, lo, hi);
        }

        let peak = std::cell::Cell::new(0.0f64);
        // The largest `|x·f(x)|`: a node is `x` to its rounding, which moves
        // the value next to a narrow peak of height `h` by up to `h·ε·|x|`
        // times its width.
        let drift = std::cell::Cell::new(0.0f64);
        // The pieces between the split points: whether a node lay in each,
        // and the largest value its nodes gave (see below).
        let cuts: Vec<f64> = points
            .iter()
            .copied()
            .filter(|&p| lo_f < p && p < hi_f)
            .collect();
        let sights = std::cell::RefCell::new(vec![(false, 0.0f64); cuts.len() + 1]);
        let nodes = std::cell::RefCell::new(Vec::<f64>::new());
        let f = |t: f64| {
            let v = func(&[t]);
            if let Ok(mut nodes) = nodes.try_borrow_mut() {
                nodes.push(t);
            }
            if v.is_finite() {
                peak.set(peak.get().max(v.abs()));
                drift.set(drift.get().max((v * t).abs()));
            }
            let i = cuts.partition_point(|&c| c < t);
            if !cuts.is_empty()
                && cuts.get(i) != Some(&t)
                && let Ok(mut sights) = sights.try_borrow_mut()
                && let Some((visited, largest)) = sights.get_mut(i)
            {
                *visited = true;
                // (An infinite value counts; NaN is left to the quadrature.)
                *largest = largest.max(v.abs());
            }
            v
        };
        // The bounds' rounding to `f64` moves the range: its effect is in the
        // error estimate (at most the largest value seen times the shift).
        let with_bounds = |r: QuadResult| QuadResult {
            error: r.error
                + 2.0 * moved * peak.get()
                + 2.0 * f64::EPSILON * (drift.get() + r.value.abs()),
            ..r
        };
        let tolerance = |r: &QuadResult| opts.abs_tol.max(opts.rel_tol * r.value.abs());
        // On an infinite range the compiled body is cut off where an
        // intermediate value overflows (`|x|/(x² + 1)` is 0 beyond `x ≈
        // 1.3·10¹⁵⁴`) and no node lies beyond `f64::MAX`: the integrand's
        // far tail is checked by certified evaluations.
        let tail_seen = |r: &QuadResult| {
            let guard = self.inner.read();
            // (Not `f`: the samples of the tail are no nodes of the run.)
            let compiled = |t: f64| func(&[t]);
            crate::transforms::evalf::f64_quadrature_tail_trusted(
                &guard.arena,
                evaled,
                var_id,
                a,
                b,
                &compiled,
                tolerance(r),
            )
        };
        // Did the nodes visit every place where the formula shows that a
        // term of the integrand has mass, to within `allowed`?  An error
        // estimate says nothing of a place no node came near: up to 0.60.1
        // the density of `1/2·Normal(−64, 1) + 1/2·Normal(0, 1)` over ℝ was
        // `0.5`, that of `Normal(−2805, ln 2)` `0`.  A run that missed one
        // goes to the certified route, whose refusal stands.
        let visited = |r: &QuadResult, allowed: f64| {
            let guard = self.inner.read();
            nodes.try_borrow().is_ok_and(|nodes| {
                crate::transforms::evalf::f64_quadrature_visited(
                    &guard.arena,
                    evaled,
                    var_id,
                    range,
                    rounding,
                    &cuts,
                    [0, 0],
                    &nodes,
                    r.value,
                    allowed,
                )
            })
        };
        // Is the `f64` integrand the integrand?  What its rounding (terms
        // absorbed or cancelled, a condition or a breakpoint decided by
        // rounding noise) can move the integral by, from a running error
        // bound at the nodes: part of the error, and beyond the tolerance the
        // certified route decides, whose refusal stands.  Up to 0.60.1
        // `(x + 10²⁰)³ − 3·10²⁰x² − 3·10⁴⁰x − 10⁶⁰` over `[0, 1]` was
        // `−1.5·10⁴⁰` (1/4), `Heaviside(√(x + 10³⁰) − √(10³⁰ + 1/3))` `0.5`
        // (2/3).
        let absorbed = |nodes: &std::cell::RefCell<Vec<f64>>| {
            let guard = self.inner.read();
            let compiled = |t: f64| func(&[t]);
            nodes.try_borrow().map_or(f64::INFINITY, |nodes| {
                crate::transforms::evalf::f64_quadrature_rounding(
                    &guard.arena,
                    evaled,
                    var_id,
                    range,
                    &cuts,
                    &nodes,
                    &compiled,
                )
            })
        };
        let with_rounding = |r: QuadResult, bound: f64| QuadResult {
            error: r.error + bound,
            ..r
        };
        // An estimate whose error is 0 — every node gave 0, as for values
        // below the `f64` range — is no proof that the integral is 0, as in
        // `evalf`'s `f64` route: up to 0.53 `∫₀^(10³⁰⁰) e^{−1000} dx`
        // (`5.0759588975494566·10⁻¹³⁵`) was `Ok(0.0)`.
        //
        // Nor is an estimate that is not larger than its own error estimate:
        // the nodes saw nothing of the integrand that the error does not
        // cover, and such an estimate passes the absolute tolerance however
        // wrong it is.  Up to 0.60.0 the density of `Normal(0, 10⁸⁰)` over ℝ
        // was `Ok(6.13·10⁻⁶⁶)` with an error estimate of `4.8·10⁻⁶²` (it is
        // 1: the nodes of the unit-scale map lie where the density is
        // `10⁻⁸¹`).  It is decided by the certified route like an estimate
        // of exactly 0, or refused.
        let seen = |r: &QuadResult| r.error > 0.0;
        let measured = |r: &QuadResult| seen(r) && r.value.abs() > r.error;
        // QUADPACK's estimate of a segment, `(200·|K15 − G7|/s)^{3/2}·s`, is no
        // bound: on smooth integrands it was up to 7 times below the error.
        // The run aims at a sixteenth of the tolerance and states 16 times
        // the estimate.
        let strict = QuadOpts {
            abs_tol: opts.abs_tol / STATED_ERROR,
            rel_tol: opts.rel_tol / STATED_ERROR,
            ..*opts
        };
        let stated = |r: QuadResult| QuadResult {
            error: STATED_ERROR * r.error,
            ..r
        };
        let run = |aim: &QuadOpts| {
            if a <= b {
                budget::evaluating(|| definite::quadrature_split(&f, a, b, &points, aim))
            } else {
                budget::evaluating(|| definite::quadrature_split(&f, b, a, &points, aim)).map(
                    |(r, ok)| {
                        (
                            QuadResult {
                                value: -r.value,
                                ..r
                            },
                            ok,
                        )
                    },
                )
            }
            .map(|(r, ok)| (with_bounds(stated(r)), ok))
        };
        let report = run(&strict);
        // A piece every node of which gave 0 adds `0 ± 0` to the sum, and
        // the other pieces' error estimates hide it: it is no more measured
        // than a whole range of such nodes.  What the integrand holds next
        // to the ends of such a piece is added to the error estimate —
        // nothing where it is an exact 0 there (the 0 branch of a
        // `Piecewise`) or below the exponent range (a far tail), as a piece
        // none of whose nodes saw a value counts in the certified route; a
        // first-order bound of the layer otherwise — and beyond the
        // tolerance the nodes are too coarse for this integrand: the whole
        // range goes to the certified route.  Up to 0.60.0 `P(X ≤ 1)` of
        // `1/2·Normal(0, 1) + 1/2·FDistribution(10⁻²⁷⁰, 1)`, an integral
        // over `(−∞, 1]` split at `−10²⁷⁰` (a pole of the F density's
        // formula) and at 0, was `0.1707`, the part on `[0, 1]`: every node
        // of `[−10²⁷⁰, 0]` gave 0 and the normal half's `0.25` there was
        // lost.
        // (Float evidence: a largest value of 0 proves nothing, it only
        // sends the piece to the certified test below.)
        let gave_value = |largest: f64| largest > 0.0;
        let blind: Vec<usize> = sights.try_borrow().map_or_else(
            |_| Vec::new(),
            |s| {
                s.iter()
                    .enumerate()
                    .filter(|(_, (visited, largest))| *visited && !gave_value(*largest))
                    .map(|(i, _)| i)
                    .collect()
            },
        );
        let mut unseen_piece = false;
        let report = report.map(|(mut r, ok)| {
            for &i in &blind {
                let from = i
                    .checked_sub(1)
                    .and_then(|k| cuts.get(k))
                    .map_or(lo_f, |c| *c);
                let to = cuts.get(i).map_or(hi_f, |c| *c);
                let held = {
                    let guard = self.inner.read();
                    crate::transforms::evalf::f64_piece_ends_bound(
                        &guard.arena,
                        evaled,
                        var_id,
                        from,
                        to,
                    )
                };
                if held <= tolerance(&r) {
                    r.error += held;
                } else {
                    unseen_piece = true;
                    break;
                }
            }
            (r, ok)
        });
        let accepted = |r: &QuadResult| {
            !unseen_piece && r.error <= tolerance(r) && measured(r) && tail_seen(r)
        };
        let mut missed = false;
        // The estimate of a run that resolved an integrand which double
        // precision does not hold, and what it can be wrong by.
        let mut inexact: Option<(f64, f64)> = None;
        if let Ok((r, _)) = &report {
            if accepted(r) {
                if visited(r, tolerance(r)) {
                    let bound = absorbed(&nodes);
                    let served = with_rounding(*r, bound);
                    if served.error <= tolerance(r) {
                        return Ok(served);
                    }
                    // The bisection stops at the first estimate that meets
                    // its aim: where that left no room for a small rounding,
                    // once more with an aim that does.
                    if bound <= ROUNDING_SHARE * tolerance(r)
                        && let Ok((again, _)) = run(&QuadOpts {
                            abs_tol: (1.0 - 2.0 * ROUNDING_SHARE) * strict.abs_tol,
                            rel_tol: (1.0 - 2.0 * ROUNDING_SHARE) * strict.rel_tol,
                            ..strict
                        })
                        && accepted(&again)
                    {
                        let served = with_rounding(again, absorbed(&nodes));
                        if served.error <= tolerance(&again) {
                            return Ok(served);
                        }
                    }
                    inexact = Some((r.value, bound));
                } else {
                    missed = true;
                }
            }
            // Every node gave next to nothing: they all lay elsewhere.
            missed |= !measured(r) && r.error <= tolerance(r);
        }
        if missed {
            // Once more, split where the formula shows the mass, each
            // half-line in the unit of the layer next to it.  To the relative
            // tolerance: `10⁻¹³¹` within `10⁻¹²` is for the certified route.
            // (Its nodes are its own: they vouch for nothing of the first run.)
            let second = std::cell::RefCell::new(Vec::<f64>::new());
            let again = |t: f64| {
                let v = func(&[t]);
                if let Ok(mut second) = second.try_borrow_mut() {
                    second.push(t);
                }
                if v.is_finite() {
                    peak.set(peak.get().max(v.abs()));
                    drift.set(drift.get().max((v * t).abs()));
                }
                v
            };
            if let Some(r) = self
                .quadrature_by_mass(&again, evaled, var_id, range, rounding, &cuts, opts)
                .map(with_bounds)
                && r.error <= opts.rel_tol * r.value.abs()
                && measured(&r)
                && tail_seen(&r)
                && let r = with_rounding(r, absorbed(&second))
                && r.error <= opts.rel_tol * r.value.abs()
            {
                let sign = if a <= b { 1.0 } else { -1.0 };
                return Ok(QuadResult {
                    value: sign * r.value,
                    ..r
                });
            }
        }
        let certified = match self.certified_quadrature(var, lo, hi) {
            Ok(r) => return Ok(r),
            Err(e @ SymplexError::Divergent { .. }) => return Err(e),
            Err(e) => e,
        };
        if let Some((value, bound)) = inexact {
            return Err(SymplexError::computation_failed(
                "integrate_numeric",
                format!(
                    "double precision does not hold the integrand (terms that absorb or cancel \
                     each other, or a condition decided by rounding): the f64 estimate {value:e} \
                     can be wrong by {bound:e}, and the arbitrary-precision quadrature failed: \
                     {certified}"
                ),
            ));
        }
        // Fewer digits than 17 do for the tolerance (an oscillating tail that
        // tanh-sinh does not resolve): 10, with four bits to spare, which that
        // route's own `f64` stage can have where double precision holds the
        // integrand.  (Elsewhere it would refuse once more, at twice the cost.)
        if let Ok((estimate, _)) = &report
            && absorbed(&nodes) <= tolerance(estimate)
            && let Ok(r) = self.certified_digits(var, lo, hi, 10)
            && r.error <= tolerance(&r)
        {
            return Ok(r);
        }
        match report {
            Ok((r, _)) if !tail_seen(&r) => Err(SymplexError::computation_failed(
                "integrate_numeric",
                format!(
                    "quadrature did not converge: the estimate {} misses the integrand's tail \
                     beyond |x| = 2^16, which does not decay fast enough (the integral may diverge)",
                    r.value
                ),
            )),
            // The estimate has nothing of a piece of the range, and its
            // error estimate does not say so.
            Ok(_) if unseen_piece => Err(SymplexError::computation_failed(
                "integrate_numeric",
                format!(
                    "every node of the f64 quadrature gave 0 on a piece of the range between \
                     two breakpoints of the integrand, which does not show that the integral \
                     is 0 there (its mass may lie between the nodes), and the \
                     arbitrary-precision quadrature failed: {certified}"
                ),
            )),
            // An estimate that is all error and within the tolerance: no
            // value to return (a caller comparing the error with the
            // tolerance would take it).
            Ok((r, _)) if seen(&r) && !measured(&r) && r.error <= tolerance(&r) => {
                Err(SymplexError::computation_failed(
                    "integrate_numeric",
                    format!(
                        "the f64 estimate {:e} is not larger than its error estimate {:e}, which \
                         does not show what the integral is (the integrand may live on a scale \
                         the nodes did not reach), and the arbitrary-precision quadrature \
                         failed: {certified}",
                        r.value, r.error
                    ),
                ))
            }
            // `eval_f64`'s value then, certified to its 8 digits (`0.0` for
            // an integral it proves below the `f64` range), or its refusal.
            Ok((r, _)) if !seen(&r) => match self.definite_integral_node(var, lo, hi).eval_f64() {
                Ok(value) => Ok(QuadResult {
                    value,
                    error: (2e-8 * value.abs()).max(f64::MIN_POSITIVE),
                }),
                Err(_) => Err(SymplexError::computation_failed(
                    "integrate_numeric",
                    format!(
                        "every node of the f64 quadrature gave 0, which does not show that the \
                         integral is 0 (its values may lie below the f64 range), and the \
                         arbitrary-precision quadrature failed: {certified}"
                    ),
                )),
            },
            // An estimate from nodes that missed a term of the integrand:
            // its error estimate does not say so.
            Ok((r, _)) if !visited(&r, tolerance(&r).max(r.error)) => {
                Err(SymplexError::computation_failed(
                    "integrate_numeric",
                    format!(
                        "the nodes of the f64 quadrature missed a place where a term of the \
                         integrand has mass by its formula, and the arbitrary-precision \
                         quadrature failed: {certified}"
                    ),
                ))
            }
            // Short of the tolerance, and the arbitrary-precision route has
            // no value: the estimate of segments that are not resolved says
            // nothing (the Poisson kernel `(1 − r²)/(1 − 2r·cos(x − 1) + r²)`,
            // `r = 1 − 10⁻⁸`, over a period was `4.42` with a far smaller
            // error; it is `2π`), so no digit is vouched for.
            report => report.map(|(r, _)| QuadResult {
                error: (r.error + absorbed(&nodes)).max(r.value.abs()),
                ..r
            }),
        }
    }

    /// The `f64` quadrature of `body` (in `var`, compiled as `func`) over the
    /// range split where its formula shows that a term has mass, after a run
    /// split at `first` missed such a place: each half-line as `y ↦ 2^k·f(c ±
    /// 2^k·y)` in the unit of the layer next to it.  `None` when a piece is
    /// not resolved, or a place is missed again.
    #[allow(clippy::too_many_arguments)]
    fn quadrature_by_mass(
        &self,
        func: &dyn Fn(f64) -> f64,
        body: crate::base::node::ExprId,
        var: crate::base::node::ExprId,
        range: Interval<f64>,
        rounding: Interval<f64>,
        first: &[f64],
        opts: &QuadOpts,
    ) -> Option<QuadResult> {
        let (lo, hi) = (range.lower, range.upper);
        let guard = self.inner.read();
        let (cuts, [low, high]) =
            crate::transforms::evalf::f64_quadrature_cuts(&guard.arena, body, var, lo, hi, first)?;
        let (&bottom, &top) = (cuts.first()?, cuts.last()?);
        let nodes = std::cell::RefCell::new(Vec::<f64>::new());
        let f = |t: f64| {
            if let Ok(mut nodes) = nodes.try_borrow_mut() {
                nodes.push(t);
            }
            func(t)
        };
        let tails = [(lo, bottom, -1.0, low), (hi, top, 1.0, high)];
        let share = QuadOpts {
            abs_tol: opts.abs_tol / 3.0 / STATED_ERROR,
            rel_tol: opts.rel_tol / STATED_ERROR,
            ..*opts
        };
        let mut total = QuadResult {
            value: 0.0,
            error: 0.0,
        };
        let mut add = |run: Result<(QuadResult, bool), SymplexError>| -> Option<()> {
            let (r, resolved) = run.ok()?;
            total.value += r.value;
            total.error += STATED_ERROR * r.error;
            resolved.then_some(())
        };
        let mut inner = cuts.clone();
        let (mut from, mut to) = (lo, hi);
        for (end, cut, sign, scale) in tails {
            if end.is_finite() {
                continue;
            }
            let unit = f64::from(scale).exp2();
            let tail = |y: f64| unit * f(cut + sign * unit * y);
            add(budget::evaluating(|| {
                definite::quadrature_split(&tail, 0.0, f64::INFINITY, &[], &share)
            }))?;
            if sign < 0.0 {
                from = cut;
            } else {
                to = cut;
            }
        }
        inner.retain(|&c| from < c && c < to);
        if from < to {
            add(budget::evaluating(|| {
                definite::quadrature_split(&f, from, to, &inner, &share)
            }))?;
        }
        let allowed = opts.abs_tol.max(opts.rel_tol * total.value.abs());
        crate::transforms::evalf::f64_quadrature_visited(
            &guard.arena,
            body,
            var,
            range,
            rounding,
            &cuts,
            [low, high],
            &nodes.into_inner(),
            total.value,
            allowed,
        )
        .then_some(total)
    }

    /// `∫_lo^hi self dvar` by the arbitrary-precision quadrature of
    /// [`integrate_numeric_decimal`](Self::integrate_numeric_decimal) to 17
    /// digits, read as an `f64` with an error of two units in its last place
    /// (`2⁻⁶⁰`, the radius `evalf` returns 0 within, for 0); its error when
    /// it fails, [`SymplexError::Unevaluable`] when the value is not real or
    /// lies beyond the `f64` range.  The `f64` is rounded once from the
    /// value (up to 0.57 its 17-digit decimal was parsed, and a real value
    /// beyond `f64::MAX` was reported "not a real number").
    fn certified_quadrature(&self, var: &Ex, lo: &Ex, hi: &Ex) -> Result<QuadResult, SymplexError> {
        self.certified_digits(var, lo, hi, 17)
    }

    /// [`certified_quadrature`](Self::certified_quadrature) to `digits` digits,
    /// with the error that many digits stand for.
    fn certified_digits(
        &self,
        var: &Ex,
        lo: &Ex,
        hi: &Ex,
        digits: u32,
    ) -> Result<QuadResult, SymplexError> {
        let node = self.definite_integral_node(var, lo, hi).eval();
        let certified = {
            let guard = node.inner.read();
            crate::transforms::evalf::const_value_quadrature(
                &guard.arena,
                node.raw_id(),
                digits,
                false,
            )
        }?;
        let Some(value) = certified.to_f64() else {
            return Err(SymplexError::unevaluable(
                "the integral is not a real number: its imaginary part is certified \
                         nonzero",
            ));
        };
        if !value.is_finite() {
            let magnitude = certified.re_decimal().map_or(0, |d| d.magnitude());
            return Err(SymplexError::unevaluable(format!(
                "the integral (about 10^{magnitude} in magnitude) is beyond the f64 range"
            )));
        }
        Ok(QuadResult {
            value,
            error: if digits >= 17 {
                (2.0 * f64::EPSILON * value.abs()).max((-60f64).exp2())
            } else {
                // `evalf` asks for four bits more than the digits; a value
                // read as 0 is within that many bits of it.
                let bits = (-f64::from(digits) * std::f64::consts::LOG2_10).exp2();
                (value.abs() / 8.0).max(if value.abs() > 0.0 { 0.0 } else { 1.0 }) * bits
            },
        })
    }

    /// Numerically integrate `self` in `var` from the first of `points` to
    /// the last, split at the points in between, to `digits` significant
    /// digits — mpmath's `quad(f, [a, p₁, …, b])` with symplex's error
    /// tracking.  The bounds may be expressions or `±∞`.  The value is an
    /// **estimate with a checked error**, not a proof: two successive
    /// quadrature levels agree on its digits, and every place where a term
    /// of the integrand is known to concentrate was sampled.  An integrand
    /// with a narrow feature that its formula does not show can still be
    /// misjudged; give such points explicitly.
    ///
    /// Each piece is an unevaluated definite integral evaluated as
    /// [`eval_decimal`](Self::eval_decimal) evaluates one: by
    /// arbitrary-precision quadrature with `rule` (tanh-sinh by default; see
    /// [`QuadRule`]), its own breakpoints split off, two successive levels
    /// required to agree to the working precision, and only the digits the
    /// resulting bound covers printed.  Supply the points where the
    /// integrand is not smooth when the breakpoint scanner cannot find them.
    ///
    /// # Errors
    ///
    /// * [`SymplexError::InvalidArgument`] — fewer than two points, or `var`
    ///   is not a symbol,
    /// * as [`eval_decimal`](Self::eval_decimal): a free symbol other than
    ///   `var`, [`SymplexError::PrecisionExhausted`] when the digits cannot
    ///   be reached, [`SymplexError::ComputationFailed`] when the
    ///   quadrature does not converge (a divergent integral, an oscillating
    ///   integrand on an infinite range).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::definite::QuadRule;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// // ∫₀¹ x^(−9/10) dx = 10: an endpoint singularity at full precision.
    /// let f = x.pow(&ctx.rational(-9, 10));
    /// let v = f.integrate_numeric_decimal(&x, &[&ctx.int(0), &ctx.int(1)], 30, QuadRule::TanhSinh);
    /// assert_eq!(v.unwrap(), "10");
    /// // ∫₀² |x − 1| dx = 1, the kink supplied.
    /// let g = (&x - 1).abs();
    /// let pts = [&ctx.int(0), &ctx.int(1), &ctx.int(2)];
    /// assert_eq!(g.integrate_numeric_decimal(&x, &pts, 20, QuadRule::default()).unwrap(), "1");
    /// ```
    pub fn integrate_numeric_decimal(
        &self,
        var: &Ex,
        points: &[&Ex],
        digits: u32,
        rule: QuadRule,
    ) -> Result<String, SymplexError> {
        let _span =
            debug_span!("integrate_numeric_decimal", expr = ?self.raw_id(), digits).entered();
        if points.len() < 2 {
            return Err(SymplexError::invalid_argument(
                "integrate_numeric_decimal",
                "at least two points (the bounds) are required",
            ));
        }
        {
            let var_id = self.checked_id(var);
            let inner = self.inner.read();
            if !matches!(inner.arena.node(var_id), ExprNode::Symbol(_)) {
                return Err(SymplexError::invalid_argument(
                    "integrate_numeric_decimal",
                    "integration variable must be a symbol",
                ));
            }
        }
        let mut total: Option<Ex> = None;
        for w in points.windows(2) {
            let piece = self.definite_integral_node(var, w[0], w[1]);
            total = Some(match total {
                None => piece,
                Some(t) => &t + &piece,
            });
        }
        let Some(total) = total else {
            return Err(SymplexError::invalid_argument(
                "integrate_numeric_decimal",
                "at least two points (the bounds) are required",
            ));
        };
        let _call = self.inner.enter();
        budget::numeric("integrate_numeric_decimal", || {
            let evaled = total.eval();
            let guard = evaled.inner.read();
            crate::transforms::evalf::evalf_quadrature(
                &guard.arena,
                evaled.raw_id(),
                digits,
                rule == QuadRule::GaussLegendre,
            )
        })
    }

    /// Residue of `self` at `var = ∞`, defined as
    /// `Res_{z=∞} f(z) = −Res_{t=0} f(1/t)/t²`.
    ///
    /// The sum of all finite residues plus the residue at infinity is
    /// zero for a function meromorphic on the extended plane.  If the
    /// residue cannot be computed, a formal `Residue` node is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let z = ctx.symbol("z");
    /// // f = 1/z has residue 1 at 0, hence −1 at ∞.
    /// let f = &ctx.int(1) / &z;
    /// assert_eq!(format!("{}", f.residue_at_infinity(&z)), "-1");
    /// // Polynomials: Res_{∞} z = −Res_{t=0} 1/t³ = 0.
    /// assert_eq!(format!("{}", z.residue_at_infinity(&z)), "0");
    /// ```
    #[must_use = "returns the residue value; does not modify in place"]
    pub fn residue_at_infinity(&self, var: &Ex) -> Ex {
        let var_id = self.checked_id(var);
        let _span =
            debug_span!("residue_at_infinity", expr = ?self.raw_id(), var = ?var_id).entered();
        let mut inner = self.inner.write();
        match crate::calculus::residue::residue_at_infinity(&mut inner.arena, self.raw_id(), var_id)
        {
            Ok(id) => {
                drop(inner);
                self.wrap(id)
            }
            Err(_) => {
                let inf = inner.arena.infinity();
                let id = inner
                    .arena
                    .intern(ExprNode::Residue(self.raw_id(), var_id, inf));
                drop(inner);
                self.wrap(id)
            }
        }
    }
}
