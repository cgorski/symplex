//! Exact, machine-checkable certificates that a polynomial is non-negative
//! on a box, on a half-line, or on a polyhedron whose facets depend on a
//! parameter — each exportable as a Lean 4 / Mathlib proof.
//!
//! # Parametric polyhedra
//!
//! [`prove_nonnegative_on_polyhedron`] takes hypotheses `h₁, …, hₘ ∈
//! ℚ[j, x]`, a goal `g ∈ ℚ[j, x]` and a parameter bound `j ≥ j₀`, and
//! searches for the identity
//!
//! ```text
//! λ(j) · g  =  Σₖ Σ_{a,b} μ_{k,a,b} · jᵃ (j − j₀)ᵇ · hₖ
//!            + Σ_{k≤l} Σ_{a+b≤1} μ_{k,l,a,b} · jᵃ (j − j₀)ᵇ · hₖ hₗ      (optional)
//!            + Σ_{a+b≥1} μ_{a,b} · jᵃ (j − j₀)ᵇ  +  μ₀ ,
//! λ(j) = 1 + Σ_{a≥1} νₐ jᵃ ,        all μ, ν ≥ 0 .
//! ```
//!
//! Every term on the right is non-negative wherever the hypotheses hold
//! and `j ≥ j₀` (powers of `j` itself are only used when `j₀ ≥ 0`), and
//! `λ(j) > 0`, so the identity proves `g ≥ 0` for **every** admissible
//! `j`.  The polynomial multiplier `λ` on the goal is what makes the
//! parametric case work: the Farkas multipliers of `j`-dependent facets
//! are rational functions of `j`, and clearing their denominators puts a
//! polynomial in front of `g`.  With the goal `−1`
//! ([`prove_polyhedron_empty`]) the same identity proves the polyhedron
//! **empty** for every `j ≥ j₀`.  The search is a sequence of exact LPs
//! staged from the smallest basis upwards ([`PolyhedronOpts`]); every
//! [`PolyhedronCertificate`] is re-verified with exact polynomial
//! arithmetic, exports as a theorem ([`PolyhedronCertificate::to_lean`])
//! or as bare proof steps for an existing skeleton
//! ([`PolyhedronCertificate::lean_steps`]).
//!
//! # Sums of squares
//!
//! [`prove_sos`] proves `g ≥ 0` on all of ℝⁿ by an exact decomposition
//! `g = Σ dₖ pₖ²` ([`SosCertificate`]): the Gram semidefinite program is
//! solved by a built-in interior-point method, rounded, projected back onto
//! the coefficient constraints exactly and checked with a rational `L·D·Lᵀ`;
//! goals with real zeros are handled by numerically guided exact facial
//! reduction.  This is the class the hypothesis-based certificates cannot
//! reach (`(x − 1)² + (y − 1)²`, `x⁴ + y⁴ + z⁴ + 1 − 4xyz`).
//!
//! # Boxes
//!
//! [`prove_nonnegative_on_box`] searches for a **Handelman certificate**: a
//! representation
//!
//! ```text
//! goal(x) = Σₖ λₖ · Πᵢ (xᵢ − lᵢ)^{aₖᵢ} · (uᵢ − xᵢ)^{bₖᵢ},      λₖ ≥ 0
//! ```
//!
//! over the box `lᵢ ≤ xᵢ ≤ uᵢ`, with all products of total degree at most
//! `degree`.  Every factor is non-negative on the box, so the identity is a
//! proof of `goal ≥ 0` there.  Handelman's theorem guarantees such a
//! certificate exists for some degree whenever `goal` is strictly positive
//! on the (compact) box; when `goal` touches zero in the interior none may
//! exist, and the search reports that honestly.
//!
//! The search is an exact rational linear program ([`linprog`](crate::linprog)):
//! the products are expanded with [`Poly`] arithmetic, their coefficient
//! vectors form the columns of a matrix, and `nonneg_combination` finds
//! `λ ≥ 0` exactly or returns a Farkas vector proving that no certificate of
//! that degree exists.  Before a certificate is returned it is
//! **re-verified** by recomputing `Σ λₖ·productₖ` with exact polynomial
//! arithmetic and checking structural equality with `goal` — so a
//! [`BoxCertificate`] can be trusted without trusting the LP solver.
//!
//! [`BoxCertificate::to_lean`] renders the result as a Lean 4 / Mathlib
//! theorem whose proof is `nlinarith` fed with exactly the products that
//! appear with non-zero weight (so it is a linear-arithmetic check, not a
//! search).
//!
//! # Half-lines
//!
//! [`prove_nonnegative_on_halfline`] and [`prove_nonnegative_on_reals`]
//! handle univariate goals on `x ≥ a` / `x ≤ a` / all of ℝ with a shift,
//! a Pólya multiplier `(1 + k)ᴺ` and square factors for interior double
//! zeros ([`HalfLineCertificate`], [`RealLineCertificate`]).
//!
//! # Outcomes and the `BoxCertificate` trait
//!
//! Every prover returns an [`Outcome`]`<C, U>` — `Proved(C)` with a
//! re-verified certificate, `Refuted { point, value, .. }` with an exact
//! counterexample, or `Unknown(U)` with a method-specific account of the
//! search — under the aliases [`BoxOutcome`], [`HalfLineOutcome`],
//! [`PolyhedronOutcome`] and [`SosOutcome`].  All certificate types
//! implement the [`Certificate`] trait (`goal`, `verify`, `to_lean`,
//! `to_json` / `from_json`) so generic code can treat them alike.
//!
//! # Example
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::certificates::{prove_nonnegative_on_box, BoxBound, BoxOutcome};
//!
//! let ctx = Context::new();
//! let (r, f) = (ctx.symbol("r"), ctx.symbol("f"));
//! // 1/4 − (r − f/2)² ≥ 0 on [0, 1/2] × [0, 1]
//! let goal = ctx.rational(1, 4) - (&r - &f / 2).powi(2);
//! let bounds = [
//!     BoxBound { var: r.clone(), lo: ctx.int(0), hi: ctx.rational(1, 2) },
//!     BoxBound { var: f.clone(), lo: ctx.int(0), hi: ctx.int(1) },
//! ];
//! match prove_nonnegative_on_box(&goal, &bounds, 2).unwrap() {
//!     BoxOutcome::Proved(cert) => {
//!         assert!(cert.verify());
//!         assert!(cert.to_lean("quarter_bound").unwrap().contains("nlinarith"));
//!     }
//!     other => panic!("expected a certificate, got {other:?}"),
//! }
//! ```

use std::fmt;

use crate::api::context::Context;
use crate::api::eq::Equation;
use crate::api::expr::Ex;
use crate::api::poly_ex::Poly;
use crate::base::errors::SymplexError;
use crate::base::interval::Interval;
use crate::base::truth::Truth;
use crate::domains::linprog::{Feasibility, LpProblem, LpStatus, nonneg_combination};
use crate::output::lean::{LeanOpts, MATHLIB_LINE_WIDTH, lean_ident, theorem_variables, wrap_lean};
use crate::output::tree::Declarations;

mod outcome;
mod polyhedron;
mod sos;
/// Which limit of a prover's budget ran out (see
/// [`PolyhedronUnknown::budget_exhausted`]); defined by the LP layer.
pub use crate::domains::linprog::BudgetHit;
pub use outcome::{Certificate, Outcome};
pub use polyhedron::{
    ParamBound, ParamBoundTree, PolyhedronCertificate, PolyhedronCertificateData,
    PolyhedronLeanNames, PolyhedronLeanSteps, PolyhedronOpts, PolyhedronOutcome, PolyhedronProver,
    PolyhedronTerm, PolyhedronTermData, PolyhedronUnknown, prove_nonnegative_on_polyhedron,
    prove_polyhedron_empty,
};
pub use sos::{
    SosCertificate, SosCertificateData, SosOpts, SosOutcome, SosUnknown, is_sos, prove_sos,
};

/// What the serialisable forms of the certificates share: exact rationals as
/// `"p/q"` strings, and the JSON document with the declarations of the symbols.
pub(crate) mod serial {
    use super::{Context, Ex, Poly, Q, SymplexError, Truth};
    use crate::num::Integer;
    use crate::output::tree::{Declarations, SavedDocument, read_data};

    /// The JSON document of a certificate: its data, and what is declared
    /// about its symbols as one more field.
    pub(crate) fn document<D: serde::Serialize>(
        data: D,
        declarations: Declarations,
    ) -> SavedDocument<D> {
        SavedDocument { data, declarations }
    }

    /// Read a [`document`]: declare what it declares and `build` the
    /// certificate, which verifies it.
    ///
    /// A document with declarations is built in a context of its own first:
    /// one that does not verify under them declares nothing in `ctx`.
    pub(crate) fn from_document<D: serde::de::DeserializeOwned, C>(
        ctx: &Context,
        json: &str,
        operation: &'static str,
        build: impl Fn(&Context, &D) -> Result<C, SymplexError>,
    ) -> Result<C, SymplexError> {
        let (data, declarations) = read_data::<D>(json).map_err(|e| {
            SymplexError::invalid_argument(operation, format!("malformed JSON: {e}"))
        })?;
        if !declarations.is_empty() {
            let own = Context::new();
            own.declare(&declarations)?;
            build(&own, &data)?;
            ctx.declare(&declarations)?;
        }
        build(ctx, &data)
    }

    /// The largest exponent (of a factor, of a multiplier, of `λ`, of the
    /// Pólya multiplier) with which a certificate is checked: that of the
    /// conversion of an expression to a polynomial, which the half-lines
    /// have always had.  A larger one in a file is refused; it was
    /// multiplied out one factor at a time.
    pub(crate) const MAX_EXPONENT: u32 = 10_000;

    /// Is `polys` what a certificate can speak about: polynomials with
    /// rational coefficients in variables that may be real?  Everything a
    /// checker concludes from "a square is not negative" needs that: with
    /// `g = i·x` the identity `−x² = g²` is right and `−x² ≥ 0` is false,
    /// and a coefficient may hold another symbol, which nobody has asked
    /// whether it is real.
    pub(crate) fn over_the_reals<'a>(polys: impl IntoIterator<Item = &'a Poly>) -> bool {
        polys
            .into_iter()
            .all(|p| p.has_rational_coeffs() && not_real(p.gens()).is_none())
    }

    /// The certificates are about real variables: `x² ≥ 0` is false for an
    /// imaginary `x`.  The first of `vars` that is known not to be real.
    pub(crate) fn not_real(vars: &[Ex]) -> Option<&Ex> {
        vars.iter().find(|v| Truth::from(v.is_real()).is_false())
    }

    /// An error if one of `vars` is known not to be real ([`not_real`]).
    pub(crate) fn require_real(vars: &[Ex], operation: &'static str) -> Result<(), SymplexError> {
        match not_real(vars) {
            None => Ok(()),
            Some(v) => Err(SymplexError::invalid_argument(
                operation,
                format!("`{v}` is not real by what is declared, and the variables have to be"),
            )),
        }
    }

    pub(crate) fn q_to_str(q: &Q) -> String {
        format!("{}/{}", q.numer(), q.denom())
    }

    pub(crate) fn q_from_str(s: &str, operation: &'static str) -> Result<Q, SymplexError> {
        let bad = || {
            SymplexError::invalid_argument(
                operation,
                format!("malformed rational `{s}` (expected `p/q`)"),
            )
        };
        let (n, d) = s.split_once('/').unwrap_or((s, "1"));
        let n: Integer = n.trim().parse().map_err(|_| bad())?;
        let d: Integer = d.trim().parse().map_err(|_| bad())?;
        if d == 0 {
            return Err(bad());
        }
        Ok(Q::from_parts(n, d))
    }
}

/// One side of the box in a [`BoxCertificateData`]: `lo ≤ var ≤ hi` as
/// expression trees (the serialisable form of a [`BoxBound`]).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BoxBoundTree {
    /// The variable.
    pub var: crate::output::tree::ExprTree,
    /// Lower endpoint.
    pub lo: crate::output::tree::ExprTree,
    /// Upper endpoint.
    pub hi: crate::output::tree::ExprTree,
}

/// One Handelman term in a [`BoxCertificateData`]:
/// `weight · Π (xᵢ − lᵢ)^lower_powers[i] · Π (uᵢ − xᵢ)^upper_powers[i]`
/// (the serialisable form of a [`HandelmanTerm`]).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HandelmanTermData {
    /// Exponent of `(xᵢ − lᵢ)`, one per variable.
    pub lower_powers: Vec<u32>,
    /// Exponent of `(uᵢ − xᵢ)`, one per variable.
    pub upper_powers: Vec<u32>,
    /// The positive rational weight as `"p/q"`.
    pub weight: String,
}

/// Serialisable form of a [`BoxCertificate`] (see [`BoxCertificate::to_json`]).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BoxCertificateData {
    /// The goal (a polynomial in the box variables).
    pub goal: crate::output::tree::ExprTree,
    /// The box, one [`BoxBoundTree`] per variable.
    pub bounds: Vec<BoxBoundTree>,
    /// The terms.
    pub terms: Vec<HandelmanTermData>,
    /// The square factor `g`, if any.
    pub square: Option<crate::output::tree::ExprTree>,
}

/// Serialisable form of a [`HalfLineCertificate`] (see
/// [`HalfLineCertificate::to_json`]).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HalfLineCertificateData {
    /// The goal.
    pub goal: crate::output::tree::ExprTree,
    /// The variable.
    pub var: crate::output::tree::ExprTree,
    /// The endpoint `a`.
    pub endpoint: crate::output::tree::ExprTree,
    /// `"at_least"` (`x ≥ a`) or `"at_most"` (`x ≤ a`).
    pub ray: String,
    /// The Pólya power `N`.
    pub polya_power: u32,
    /// Coefficients of `(1 + k)ᴺ·goal / g²` in ascending powers of `k`, as `"p/q"`.
    pub coefficients: Vec<String>,
    /// The square factor `g`, if any.
    pub square: Option<crate::output::tree::ExprTree>,
}

use crate::base::numeric::Q;
use crate::num::{Integer, Rational};

fn invalid(reason: impl Into<String>) -> SymplexError {
    SymplexError::invalid_argument("prove_nonnegative_on_box", reason)
}

/// One variable of the box: `lo ≤ var ≤ hi` with exact rational endpoints.
#[derive(Clone, Debug)]
pub struct BoxBound {
    /// The variable.
    pub var: Ex,
    /// Lower endpoint (a rational literal).
    pub lo: Ex,
    /// Upper endpoint (a rational literal, `> lo`).
    pub hi: Ex,
}

/// One product `Πᵢ (xᵢ − lᵢ)^{aᵢ} (uᵢ − xᵢ)^{bᵢ}` of a Handelman certificate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandelmanTerm {
    /// Exponents `aᵢ` of the lower-bound factors `xᵢ − lᵢ`, one per variable.
    pub lower_powers: Vec<u32>,
    /// Exponents `bᵢ` of the upper-bound factors `uᵢ − xᵢ`, one per variable.
    pub upper_powers: Vec<u32>,
    /// The weight `λₖ > 0`.
    pub weight: Q,
}

impl HandelmanTerm {
    /// Total degree of the product.
    pub fn degree(&self) -> u32 {
        self.lower_powers
            .iter()
            .chain(&self.upper_powers)
            .fold(0, |acc, &e| acc.saturating_add(e))
    }
}

/// The word operations ([`BoxCertificate::product`]) that
/// [`BoxCertificate::verify`] spends on the products: about 7 s in one
/// variable, where the numbers get longest (degree 800 with a bound `1/3`).
/// A certificate of degree 12 in three variables needs under `2²⁰`.
const MAX_EXPANSION_COST: u64 = 1 << 24;

/// A verified Handelman certificate: `goal = square² · Σ weightₖ · productₖ`
/// on the box, every `weightₖ > 0`.  The square factor is `1` unless the
/// goal had even-multiplicity zeros inside the box (see
/// [`prove_nonnegative_on_box`]).
#[derive(Clone, Debug)]
pub struct BoxCertificate {
    goal: Poly,
    bounds: Vec<BoxBound>,
    terms: Vec<HandelmanTerm>,
    /// `g` with `goal = g² · Σ λₖ productₖ`; `None` when `g = 1`.
    square: Option<Poly>,
}

impl BoxCertificate {
    /// The polynomial that was proved non-negative.
    pub fn goal(&self) -> &Poly {
        &self.goal
    }

    /// The box.
    pub fn bounds(&self) -> &[BoxBound] {
        &self.bounds
    }

    /// The weighted products, in the order the search enumerated them.
    pub fn terms(&self) -> &[HandelmanTerm] {
        &self.terms
    }

    /// The square factor `g` in `goal = g² · Σ λₖ productₖ`, if any.  It
    /// collects the even-multiplicity factors of the goal (`(x − 1)²·h`
    /// gives `g = x − 1`), which is what lets a goal with interior zeros be
    /// certified: `h` is strictly positive and gets the Handelman part.
    pub fn square(&self) -> Option<&Poly> {
        self.square.as_ref()
    }

    /// Largest total degree among the products.
    pub fn degree(&self) -> u32 {
        self.terms
            .iter()
            .map(HandelmanTerm::degree)
            .max()
            .unwrap_or(0)
    }

    /// The product `Πᵢ (xᵢ − lᵢ)^{aᵢ} (uᵢ − xᵢ)^{bᵢ}` of one term as a `Poly`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `term` does not have one exponent
    /// per variable for either side, or multiplying it out takes more than
    /// `2²⁴` word operations.
    pub fn product(&self, term: &HandelmanTerm) -> Result<Poly, SymplexError> {
        const OP: &str = "BoxCertificate::product";
        let n = self.bounds.len();
        if term.lower_powers.len() != n || term.upper_powers.len() != n {
            return Err(SymplexError::invalid_argument(
                OP,
                "a term's power vectors must have one entry per variable",
            ));
        }
        if self.expansion_cost(term) > MAX_EXPANSION_COST {
            return Err(SymplexError::invalid_argument(
                OP,
                format!("a product of degree {} is too large", term.degree()),
            ));
        }
        let ctx = self.goal.context();
        let gens: Vec<&Ex> = self.goal.gens().iter().collect();
        let mut acc = Poly::one(&ctx, &gens)?;
        for ((b, &lower), &upper) in self
            .bounds
            .iter()
            .zip(&term.lower_powers)
            .zip(&term.upper_powers)
        {
            for (factor, power) in [(&b.var - &b.lo, lower), (&b.hi - &b.var, upper)] {
                if power > 0 {
                    let factor = Poly::try_new(&factor, &gens)?;
                    for _ in 0..power {
                        acc = acc.mul(&factor)?;
                    }
                }
            }
        }
        Ok(acc)
    }

    /// Word operations of [`product`](Self::product): one factor at a time,
    /// over at most `Πᵢ (aᵢ + bᵢ + 1)` monomials, whose coefficients get as
    /// many bits longer with each factor as the bounds have.
    fn expansion_cost(&self, term: &HandelmanTerm) -> u64 {
        let degree = u64::from(term.degree());
        let bits = self
            .bounds
            .iter()
            .flat_map(|b| [&b.lo, &b.hi])
            .filter_map(Ex::as_rational)
            .map(|q| q.numer().bits().max(q.denom().bits()))
            .max()
            .unwrap_or(0);
        term.lower_powers
            .iter()
            .zip(&term.upper_powers)
            .map(|(&a, &b)| u64::from(a) + u64::from(b) + 1)
            .fold(degree, u64::saturating_mul)
            .saturating_mul(1 + degree.saturating_mul(bits) / 64)
    }

    /// Recompute `Σ weightₖ · productₖ` with exact polynomial arithmetic and
    /// compare it structurally with the goal; also checks that every weight
    /// is positive, and that this proves something: the coefficients and the
    /// bounds are rational numbers, `lo < hi` (on an empty box everything
    /// holds), and no variable is known not to be real.
    /// `prove_nonnegative_on_box` only returns certificates for which this
    /// holds; call it again when the certificate has crossed a trust boundary
    /// (serialisation, another process).
    ///
    /// `false` also for products that take more than `2²⁴` word operations
    /// together (degree 800 in one variable).
    pub fn verify(&self) -> bool {
        let is_interval = |b: &BoxBound| match (b.lo.as_rational(), b.hi.as_rational()) {
            (Some(lo), Some(hi)) => lo < hi,
            _ => false,
        };
        if !serial::over_the_reals([&self.goal].into_iter().chain(&self.square))
            || !self.bounds.iter().map(|b| &b.var).eq(self.goal.gens())
            || !self.bounds.iter().all(is_interval)
            || self.terms.iter().any(|t| t.weight <= Q::zero())
            || self
                .terms
                .iter()
                .map(|t| self.expansion_cost(t))
                .fold(0, u64::saturating_add)
                > MAX_EXPANSION_COST
        {
            return false;
        }
        let ctx = self.goal.context();
        let gens: Vec<&Ex> = self.goal.gens().iter().collect();
        let Ok(mut acc) = Poly::zero(&ctx, &gens) else {
            return false;
        };
        for t in &self.terms {
            let w = ctx.from_rational(t.weight.clone());
            let Ok(sum) = self
                .product(t)
                .and_then(|p| p.scale(&w))
                .and_then(|p| acc.add(&p))
            else {
                return false;
            };
            acc = sum;
        }
        if let Some(g) = &self.square {
            let Ok(prod) = g.mul(g).and_then(|g2| acc.mul(&g2)) else {
                return false;
            };
            acc = prod;
        }
        acc.equals(&self.goal)
    }

    /// The product of one term in factored form, `(x₁ − l₁)^a₁ · (u₁ − x₁)^b₁ · …`
    /// (not expanded; see [`product`](Self::product) for the `Poly`).
    pub fn product_expr(&self, term: &HandelmanTerm) -> Ex {
        let ctx = self.goal.context();
        let mut acc = ctx.one();
        for (i, b) in self.bounds.iter().enumerate() {
            let a = i64::from(term.lower_powers.get(i).copied().unwrap_or(0));
            let e = i64::from(term.upper_powers.get(i).copied().unwrap_or(0));
            if a > 0 {
                acc *= (&b.var - &b.lo).powi(a);
            }
            if e > 0 {
                acc *= (&b.hi - &b.var).powi(e);
            }
        }
        acc
    }

    /// The certificate identity `goal = Σ λₖ·productₖ` as an [`Equation`],
    /// with the products kept in factored form.
    pub fn identity(&self) -> Equation {
        let ctx = self.goal.context();
        let mut rhs = ctx.zero();
        for t in &self.terms {
            rhs += ctx.from_rational(t.weight.clone()) * self.product_expr(t);
        }
        if let Some(g) = &self.square {
            rhs = g.to_ex().powi(2) * rhs;
        }
        Equation::new(self.goal.to_ex(), rhs)
    }

    /// A Lean 4 / Mathlib theorem proving `0 ≤ goal` on the box.
    ///
    /// The statement takes each variable as a real and each bound as a
    /// hypothesis (`h_r_lo : 0 ≤ r`, `h_r_hi : r ≤ 1 / 2`, …); the proof is
    /// `nlinarith` supplied with every product of the certificate as a
    /// `mul_nonneg` hint, so the only search Lean performs is linear
    /// arithmetic over the exact identity.  Degree-1 certificates (no
    /// products) use `linarith`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::NotImplemented`] if the goal cannot be rendered (see
    /// [`Ex::to_lean`]).
    pub fn to_lean(&self, theorem_name: &str) -> Result<String, SymplexError> {
        self.to_lean_with(theorem_name, &LeanOpts::default())
    }

    /// [`to_lean`](Self::to_lean) with explicit rendering options.
    pub fn to_lean_with(
        &self,
        theorem_name: &str,
        opts: &LeanOpts,
    ) -> Result<String, SymplexError> {
        let bound_names = |v: &str| {
            ["_h", "h"].map(|h| {
                [
                    bound_name(h, v, &Ray::AtLeast),
                    bound_name(h, v, &Ray::AtMost),
                ]
            })
        };
        let names: Vec<String> = self.bounds.iter().map(|b| b.var.to_string()).collect();
        let hyp_names: Vec<String> = names.iter().flat_map(|v| bound_names(v).concat()).collect();
        let (vars, opts) =
            theorem_variables(self.goal.gens(), opts, |v| hyp_names.iter().any(|h| h == v))?;
        let opts = &opts;
        let real = &opts.real_type;
        // Which bounds the certificate actually uses (others are named with a
        // leading underscore so Mathlib's unused-variable linter stays quiet).
        let n = self.bounds.len();
        let mut uses_lo = vec![false; n];
        let mut uses_hi = vec![false; n];
        for t in &self.terms {
            for i in 0..n {
                uses_lo[i] |= t.lower_powers.get(i).copied().unwrap_or(0) > 0;
                uses_hi[i] |= t.upper_powers.get(i).copied().unwrap_or(0) > 0;
            }
        }
        // Hypotheses.
        let mut hyps: Vec<String> = Vec::new();
        let mut lo_names: Vec<String> = Vec::new();
        let mut hi_names: Vec<String> = Vec::new();
        for (i, (b, v)) in self.bounds.iter().zip(&vars).enumerate() {
            let lo = b.lo.to_lean_with(opts)?;
            let hi = b.hi.to_lean_with(opts)?;
            let h = |used: bool| if used { "h" } else { "_h" };
            let lo_name = bound_name(h(uses_lo[i]), &names[i], &Ray::AtLeast);
            let hi_name = bound_name(h(uses_hi[i]), &names[i], &Ray::AtMost);
            hyps.push(format!("({lo_name} : {lo} ≤ {v})"));
            hyps.push(format!("({hi_name} : {v} ≤ {hi})"));
            lo_names.push(lo_name);
            hi_names.push(hi_name);
        }
        let goal = self.goal.to_ex().to_lean_with(opts)?;
        let square_hint = match &self.square {
            Some(g) => Some(format!("sq_nonneg ({})", g.to_ex().to_lean_with(opts)?)),
            None => None,
        };

        // Non-negativity of every product with non-zero weight, built from
        // the bound hypotheses with `sub_nonneg.mpr` and `mul_nonneg`; with
        // a square factor each hint becomes `mul_nonneg (sq_nonneg g) (…)`.
        let mut hints: Vec<String> = Vec::new();
        let mut max_factors = 0usize;
        if let Some(sq) = &square_hint
            && self.terms.iter().any(|t| t.degree() == 0)
        {
            // The constant term of Σ λₖ Pₖ contributes λ₀·g².
            hints.push(sq.clone());
            max_factors = max_factors.max(2);
        }
        for t in &self.terms {
            let mut factors: Vec<String> = Vec::new();
            for i in 0..n {
                for _ in 0..t.lower_powers.get(i).copied().unwrap_or(0) {
                    factors.push(format!("sub_nonneg.mpr {}", lo_names[i]));
                }
                for _ in 0..t.upper_powers.get(i).copied().unwrap_or(0) {
                    factors.push(format!("sub_nonneg.mpr {}", hi_names[i]));
                }
            }
            let Some((first, rest)) = factors.split_first() else {
                continue; // the constant term needs no hint
            };
            let mut acc = first.clone();
            for f in rest {
                acc = format!("mul_nonneg ({acc}) ({f})");
            }
            if let Some(sq) = &square_hint {
                acc = format!("mul_nonneg ({sq}) ({acc})");
                max_factors = max_factors.max(factors.len() + 2);
            } else {
                max_factors = max_factors.max(factors.len());
            }
            if !hints.contains(&acc) {
                hints.push(acc);
            }
        }

        let sig = format!(
            "theorem {} ({} : {real}) {} :\n    0 ≤ {goal} := by\n",
            lean_ident(theorem_name),
            vars.join(" "),
            hyps.join(" ")
        );
        // With every product supplied as a hint, the remaining step is linear
        // arithmetic over the exact identity; `nlinarith` is only needed to
        // move the products' atoms into `linarith`'s view.
        let tactic = if hints.is_empty() {
            "  linarith".to_string()
        } else if max_factors <= 1 {
            format!("  linarith [{}]", hints.join(", "))
        } else {
            format!("  nlinarith [{}]", hints.join(", "))
        };
        Ok(wrap_lean(&format!("{sig}{tactic}\n"), MATHLIB_LINE_WIDTH))
    }
}

/// The Lean name of the hypothesis that bounds the variable `var` from below
/// (`h_x_lo`) or from above (`h_x_hi`), with `h` or `_h` in front.
fn bound_name(h: &str, var: &str, side: &Ray) -> String {
    let side = match side {
        Ray::AtLeast => "lo",
        Ray::AtMost => "hi",
    };
    lean_ident(&format!("{h}_{var}_{side}"))
}

impl BoxCertificate {
    /// The certificate as plain data for serialisation with serde.
    ///
    /// The trees hold the names of the symbols and not what is declared about
    /// them: that is in [`declarations`](Self::declarations), and
    /// [`to_json`](Self::to_json) writes both.
    pub fn to_data(&self) -> BoxCertificateData {
        BoxCertificateData {
            goal: self.goal.to_ex().written_out(),
            bounds: self
                .bounds
                .iter()
                .map(|b| BoxBoundTree {
                    var: b.var.written_out(),
                    lo: b.lo.written_out(),
                    hi: b.hi.written_out(),
                })
                .collect(),
            terms: self
                .terms
                .iter()
                .map(|t| HandelmanTermData {
                    lower_powers: t.lower_powers.clone(),
                    upper_powers: t.upper_powers.clone(),
                    weight: serial::q_to_str(&t.weight),
                })
                .collect(),
            square: self.square.as_ref().map(|g| g.to_ex().written_out()),
        }
    }

    /// What is declared about the symbols of the certificate (that `x` is
    /// positive), to be saved beside [`to_data`](Self::to_data) and declared
    /// again with [`Context::declare`] before [`from_data`](Self::from_data).
    pub fn declarations(&self) -> Declarations {
        let mut exprs = vec![self.goal.to_ex()];
        exprs.extend(self.square.as_ref().map(Poly::to_ex));
        let bounds = self.bounds.iter().flat_map(|b| [&b.var, &b.lo, &b.hi]);
        self.goal
            .context()
            .declarations_of(exprs.iter().chain(bounds))
    }

    /// Rebuild from data in `ctx` and **re-verify**; data that does not
    /// verify is rejected.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for malformed data or a failed
    /// verification.
    pub fn from_data(ctx: &Context, data: &BoxCertificateData) -> Result<Self, SymplexError> {
        const OP: &str = "BoxCertificate::from_data";
        let bad = |reason: String| SymplexError::invalid_argument(OP, reason);
        let bounds: Vec<BoxBound> = data
            .bounds
            .iter()
            .map(|b| BoxBound {
                var: ctx.from_tree(&b.var),
                lo: ctx.from_tree(&b.lo).eval(),
                hi: ctx.from_tree(&b.hi).eval(),
            })
            .collect();
        if bounds.is_empty() {
            return Err(bad(
                "a certificate needs at least one bounded variable".into()
            ));
        }
        let gens: Vec<&Ex> = bounds.iter().map(|b| &b.var).collect();
        for b in &bounds {
            serial::require_real(std::slice::from_ref(&b.var), OP)?;
        }
        let goal_ex = ctx.from_tree(&data.goal);
        let goal = Poly::new(&goal_ex, &gens).ok_or_else(|| {
            bad(format!(
                "goal `{goal_ex}` is not a polynomial in the box variables"
            ))
        })?;
        let square = match &data.square {
            Some(t) => {
                let e = ctx.from_tree(t);
                Some(
                    Poly::new(&e, &gens)
                        .ok_or_else(|| bad(format!("square factor `{e}` is not a polynomial")))?,
                )
            }
            None => None,
        };
        let mut terms = Vec::with_capacity(data.terms.len());
        for t in &data.terms {
            if t.lower_powers.len() != bounds.len() || t.upper_powers.len() != bounds.len() {
                return Err(bad(
                    "a term's power vectors must have one entry per variable".into(),
                ));
            }
            terms.push(HandelmanTerm {
                lower_powers: t.lower_powers.clone(),
                upper_powers: t.upper_powers.clone(),
                weight: serial::q_from_str(&t.weight, OP)?,
            });
        }
        let cert = BoxCertificate {
            goal,
            bounds,
            terms,
            square,
        };
        if !cert.verify() {
            return Err(bad("the certificate data does not verify".into()));
        }
        Ok(cert)
    }

    /// JSON form of [`to_data`](Self::to_data) with the
    /// [`declarations`](Self::declarations), for crossing a trust boundary:
    /// [`from_json`](Self::from_json) re-verifies before accepting.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::certificates::{BoxBound, BoxCertificate, prove_nonnegative_on_box};
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let unit = [BoxBound { var: x.clone(), lo: ctx.int(0), hi: ctx.int(1) }];
    /// let out = prove_nonnegative_on_box(&(&x * (1 - &x)), &unit, 2).unwrap();
    /// let json = out.certificate().unwrap().to_json().unwrap();
    /// let back = BoxCertificate::from_json(&Context::new(), &json).unwrap();
    /// assert!(back.verify());
    /// assert_eq!(back.to_string(), out.certificate().unwrap().to_string());
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::ComputationFailed`] if serialisation fails.
    pub fn to_json(&self) -> Result<String, SymplexError> {
        serde_json::to_string(&serial::document(self.to_data(), self.declarations()))
            .map_err(|e| SymplexError::computation_failed("BoxCertificate::to_json", e.to_string()))
    }

    /// Parse [`to_json`](Self::to_json) output in `ctx` and re-verify it.
    ///
    /// What the document declares about its symbols is declared in `ctx`, as
    /// by [`Context::declare`], and the certificate is verified with it.  A
    /// certificate that does not verify on its own declares nothing.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for malformed JSON or data that
    /// does not verify, and the errors of [`Context::declare`].
    pub fn from_json(ctx: &Context, json: &str) -> Result<Self, SymplexError> {
        serial::from_document(ctx, json, "BoxCertificate::from_json", Self::from_data)
    }
}

impl fmt::Display for BoxCertificate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Equation { lhs, rhs } = self.identity();
        write!(f, "{lhs} = {rhs}")?;
        for b in &self.bounds {
            write!(f, ", {} ≤ {} ≤ {}", b.lo, b.var, b.hi)?;
        }
        Ok(())
    }
}

/// Result of [`prove_nonnegative_on_box`]: an [`Outcome`] with a
/// [`BoxCertificate`] or a [`BoxUnknown`].
pub type BoxOutcome = Outcome<BoxCertificate, BoxUnknown>;

/// Why [`prove_nonnegative_on_box`] could not decide: no certificate of
/// the requested degree exists and no counterexample was found on the
/// sampled grid.  Try a higher `degree`; if the goal has a zero in the
/// interior of the box, Handelman certificates may not exist at any degree.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BoxUnknown {
    /// The Farkas vector (one entry per monomial of the coefficient
    /// system) proving that no certificate of this degree exists.
    pub farkas: Option<Vec<Q>>,
    /// The degree that was searched.
    pub degree: u32,
}

impl fmt::Display for BoxUnknown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no Handelman certificate of degree ≤ {}", self.degree)?;
        if self.farkas.is_some() {
            write!(f, " (Farkas vector available)")?;
        }
        Ok(())
    }
}

/// `(variable, value)` pairs for a counterexample, in the prover's
/// variable order.
fn refutation_point(vars: &[&Ex], values: Vec<Q>) -> Vec<(Ex, Q)> {
    vars.iter().map(|v| (*v).clone()).zip(values).collect()
}

/// Enumerate exponent vectors `(a₁..aₙ, b₁..bₙ)` with total degree ≤ `degree`.
fn products_up_to(n: usize, degree: u32) -> Vec<(Vec<u32>, Vec<u32>)> {
    let slots = 2 * n;
    let mut out = Vec::new();
    let mut current = vec![0u32; slots];
    // Iterative odometer over compositions with bounded sum.
    fn rec(
        slot: usize,
        remaining: u32,
        current: &mut Vec<u32>,
        n: usize,
        out: &mut Vec<(Vec<u32>, Vec<u32>)>,
    ) {
        if slot == current.len() {
            out.push((current[..n].to_vec(), current[n..].to_vec()));
            return;
        }
        for e in 0..=remaining {
            current[slot] = e;
            rec(slot + 1, remaining - e, current, n, out);
        }
        current[slot] = 0;
    }
    rec(0, degree, &mut current, n, &mut out);
    // Products containing both (x − l) and (u − x) for the same variable
    // are kept: they are legitimate Handelman terms.
    out
}

/// Exact rational value of `goal` at a point.
fn value_at(goal: &Poly, point: &[Q]) -> Option<Q> {
    let ctx = goal.context();
    let vals: Vec<Ex> = point.iter().map(|q| ctx.from_rational(q.clone())).collect();
    let refs: Vec<&Ex> = vals.iter().collect();
    goal.eval(&refs).ok()?.as_rational()
}

/// Search a grid of `steps + 1` points per axis (endpoints included) for a
/// point where the goal is negative.
fn find_counterexample(goal: &Poly, bounds: &[Interval<Q>], steps: u32) -> Option<(Vec<Q>, Q)> {
    let n = bounds.len();
    let total = (u64::from(steps) + 1).checked_pow(n as u32)?;
    if total > 200_000 {
        return None;
    }
    let mut idx = vec![0u32; n];
    loop {
        let point: Vec<Q> = idx
            .iter()
            .zip(bounds)
            .map(|(&k, iv)| {
                &iv.lower
                    + (&iv.upper - &iv.lower)
                        * Q::from_parts(Integer::from(k), Integer::from(steps))
            })
            .collect();
        if let Some(v) = value_at(goal, &point)
            && v < Q::zero()
        {
            return Some((point, v));
        }
        // Increment the odometer.
        let mut pos = 0;
        loop {
            if pos == n {
                return None;
            }
            if idx[pos] < steps {
                idx[pos] += 1;
                break;
            }
            idx[pos] = 0;
            pos += 1;
        }
    }
}

/// `nonneg_combination` with the objective `min Σ (1 + degₖ)·λₖ`, so the
/// certificate uses as few and as low-degree products as the exact LP can
/// find.  Falls back to plain feasibility if the weighted problem is
/// (numerically impossible here, but defensively) not `Optimal`.
fn sparse_nonneg_combination(
    columns: &[Vec<Q>],
    target: &[Q],
    exponents: &[(Vec<u32>, Vec<u32>)],
) -> Result<Feasibility, SymplexError> {
    let m = target.len();
    let cost: Vec<Q> = exponents
        .iter()
        .map(|(a, b)| {
            let deg: u32 = a.iter().sum::<u32>() + b.iter().sum::<u32>();
            Q::from(1 + u64::from(deg))
        })
        .collect();
    let mut lp = LpProblem::minimize(cost);
    for i in 0..m {
        let row: Vec<Q> = columns.iter().map(|c| c[i].clone()).collect();
        lp = lp.eq(row, target[i].clone());
    }
    let sol = lp.solve()?;
    match sol.status {
        LpStatus::Optimal => Ok(Feasibility::Feasible(sol.x)),
        LpStatus::Infeasible => Ok(Feasibility::Infeasible { farkas: sol.farkas }),
        // No budget is set on this LP, so `BudgetExhausted` cannot occur;
        // the plain feasibility question is the right fallback either way.
        LpStatus::Unbounded | LpStatus::BudgetExhausted => nonneg_combination(columns, target),
    }
}

/// Prove `goal ≥ 0` on the box `bounds` (one [`BoxBound`] per variable, with
/// rational literal endpoints) by a Handelman certificate of total degree at
/// most `degree`, or refute it with an exact counterexample.
///
/// `goal` must be a polynomial with rational coefficients in exactly the
/// box variables; the statement is about every real point of the box,
/// whatever is declared about the symbols.  The search cost grows with `C(2n + degree, degree)`
/// products; `degree ≤ 4` with a handful of variables is instantaneous,
/// `degree = 6` in three variables is a few hundred columns.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if `bounds` is empty, an endpoint is
/// not a rational literal, `lo ≥ hi`, a variable repeats, or `goal` is not a
/// rational-coefficient polynomial in the box variables.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::certificates::{prove_nonnegative_on_box, BoxBound, BoxOutcome};
/// use symplex::num::Rational;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let bounds = [BoxBound { var: x.clone(), lo: ctx.int(0), hi: ctx.int(1) }];
/// // x(1 − x) ≥ 0 on [0, 1]: the certificate is the single product itself.
/// let out = prove_nonnegative_on_box(&(&x * (1 - &x)), &bounds, 2).unwrap();
/// assert!(out.is_proved());
/// // x − 1/2 is negative near 0: refuted with an exact witness.
/// match prove_nonnegative_on_box(&(&x - ctx.rational(1, 2)), &bounds, 2).unwrap() {
///     BoxOutcome::Refuted { value, .. } => assert!(value < Rational::zero()),
///     other => panic!("{other:?}"),
/// }
/// ```
pub fn prove_nonnegative_on_box(
    goal: &Ex,
    bounds: &[BoxBound],
    degree: u32,
) -> Result<BoxOutcome, SymplexError> {
    if bounds.is_empty() {
        return Err(invalid("at least one bounded variable is required"));
    }
    let mut vars: Vec<&Ex> = Vec::with_capacity(bounds.len());
    let mut q_bounds: Vec<Interval<Q>> = Vec::with_capacity(bounds.len());
    let mut box_bounds: Vec<BoxBound> = Vec::with_capacity(bounds.len());
    for BoxBound { var, lo, hi } in bounds {
        if vars.contains(&var) {
            return Err(invalid(format!("variable `{var}` is bounded twice")));
        }
        serial::require_real(std::slice::from_ref(var), "prove_nonnegative_on_box")?;
        let (Some(l), Some(h)) = (lo.eval().as_rational(), hi.eval().as_rational()) else {
            return Err(invalid(format!(
                "bounds of `{var}` must be rational literals, got [{lo}, {hi}]"
            )));
        };
        if l >= h {
            return Err(invalid(format!(
                "bounds of `{var}` must satisfy lo < hi, got [{lo}, {hi}]"
            )));
        }
        vars.push(var);
        q_bounds.push(Interval::closed(l, h));
        box_bounds.push(BoxBound {
            var: var.clone(),
            lo: lo.eval(),
            hi: hi.eval(),
        });
    }
    let goal_poly = Poly::new(goal, &vars).ok_or_else(|| {
        invalid("goal must be a polynomial in the box variables (other symbols or non-polynomial operations found)")
    })?;
    if !goal_poly.has_rational_coeffs() {
        return Err(invalid(
            "goal must have rational coefficients (parameters are not supported)",
        ));
    }

    // 1. Cheap exact refutation on a grid.
    if let Some((point, value)) = find_counterexample(&goal_poly, &q_bounds, 8) {
        return Ok(Outcome::Refuted {
            point: refutation_point(&vars, point),
            value,
            param_value: None,
        });
    }

    // 2. Plain Handelman search; on failure, split off the even-multiplicity
    //    factors (`goal = g²·h`) and certify `h`, which has no interior
    //    zeros of even order left.
    match handelman_search(&goal_poly, &vars, &box_bounds, degree, None)? {
        Ok(cert) => Ok(BoxOutcome::Proved(cert)),
        Err(farkas) => {
            if let Some((g, h)) = split_square_factor(&goal_poly, &vars)
                && let Ok(cert) = handelman_search(&h, &vars, &box_bounds, degree, Some(&g))?
            {
                let cert = BoxCertificate {
                    goal: goal_poly.clone(),
                    ..cert
                };
                if cert.verify() {
                    return Ok(BoxOutcome::Proved(cert));
                }
            }
            // A finer grid before giving up.
            if let Some((point, value)) = find_counterexample(&goal_poly, &q_bounds, 32) {
                return Ok(Outcome::Refuted {
                    point: refutation_point(&vars, point),
                    value,
                    param_value: None,
                });
            }
            Ok(Outcome::Unknown(BoxUnknown { farkas, degree }))
        }
    }
}

/// `goal = g² · h` with `g` the product of the even-multiplicity factors
/// (`f^(m div 2)` for each factor `f^m`) and `h` the remaining part
/// (`content · Π f^(m mod 2)`), when the goal has at least one repeated
/// factor.  Uses exact factoring over ℤ (univariate) or the multivariate
/// factoring of `factor_list_all`.
fn split_square_factor(goal: &Poly, vars: &[&Ex]) -> Option<(Poly, Poly)> {
    let e = goal.to_ex();
    let (content, factors) = if vars.len() == 1 {
        e.factor_list(vars[0])
    } else {
        e.factor_list_all()
    };
    if factors.iter().all(|(_, m)| *m < 2) {
        return None;
    }
    let ctx = goal.context();
    let mut g = ctx.one();
    let mut h = content;
    for (f, m) in &factors {
        if *m >= 2 {
            g *= f.powi(i64::from(*m / 2));
        }
        if *m % 2 == 1 {
            h *= f;
        }
    }
    let g = Poly::new(&g, vars)?;
    let h = Poly::new(&h, vars)?;
    // Sanity: g²·h must reproduce the goal exactly.
    let back = g.mul(&g).ok()?.mul(&h).ok()?;
    if !back.equals(goal) {
        return None;
    }
    Some((g, h))
}

/// The Handelman LP for `goal = Σ λₖ Pₖ` over `bounds` up to `degree`.
/// `Ok(Ok(cert))` with a verified certificate (carrying `square`),
/// `Ok(Err(farkas))` when no certificate of that degree exists.
fn handelman_search(
    goal_poly: &Poly,
    vars: &[&Ex],
    box_bounds: &[BoxBound],
    degree: u32,
    square: Option<&Poly>,
) -> Result<Result<BoxCertificate, Option<Vec<Q>>>, SymplexError> {
    let ctx = goal_poly.context();
    let n = vars.len();
    let lower: Vec<Poly> = box_bounds
        .iter()
        .map(|b| {
            Poly::new(&(&b.var - &b.lo), vars).ok_or_else(|| invalid("internal: bound factor"))
        })
        .collect::<Result<_, _>>()?;
    let upper: Vec<Poly> = box_bounds
        .iter()
        .map(|b| {
            Poly::new(&(&b.hi - &b.var), vars).ok_or_else(|| invalid("internal: bound factor"))
        })
        .collect::<Result<_, _>>()?;
    let exponents = products_up_to(n, degree);
    let one = Poly::one(&ctx, vars)?;
    let mut products: Vec<Poly> = Vec::with_capacity(exponents.len());
    for (a, b) in &exponents {
        let mut acc = one.clone();
        for i in 0..n {
            for _ in 0..a[i] {
                acc = acc.mul(&lower[i])?;
            }
            for _ in 0..b[i] {
                acc = acc.mul(&upper[i])?;
            }
        }
        products.push(acc);
    }
    let mut all: Vec<&Poly> = products.iter().collect();
    all.push(goal_poly);
    let monos = Poly::monomial_basis(&all)?;
    let coeff_vec = |p: &Poly| -> Result<Vec<Q>, SymplexError> {
        monos
            .iter()
            .map(|m| {
                p.coeff_monomial(m)?
                    .as_rational()
                    .ok_or_else(|| invalid("internal: non-rational coefficient"))
            })
            .collect()
    };
    let columns: Vec<Vec<Q>> = products.iter().map(coeff_vec).collect::<Result<_, _>>()?;
    let target = coeff_vec(goal_poly)?;

    // Minimising Σ (1 + degₖ)·λₖ prefers sparse, low-degree certificates
    // (shorter Lean proofs) over an arbitrary feasible vertex.
    match sparse_nonneg_combination(&columns, &target, &exponents)? {
        Feasibility::Feasible(lambda) => {
            let terms: Vec<HandelmanTerm> = exponents
                .iter()
                .zip(&lambda)
                .filter(|(_, w)| **w > Q::zero())
                .map(|((a, b), w)| HandelmanTerm {
                    lower_powers: a.clone(),
                    upper_powers: b.clone(),
                    weight: w.clone(),
                })
                .collect();
            // With a square factor the certified polynomial is `square²·goal_poly`;
            // the caller substitutes the original goal.
            let certified = match square {
                Some(g) => g.mul(g)?.mul(goal_poly)?,
                None => goal_poly.clone(),
            };
            let cert = BoxCertificate {
                goal: certified,
                bounds: box_bounds.to_vec(),
                terms,
                square: square.cloned(),
            };
            if !cert.verify() {
                return Err(SymplexError::computation_failed(
                    "prove_nonnegative_on_box",
                    "the LP solution did not reproduce the goal under exact re-verification",
                ));
            }
            Ok(Ok(cert))
        }
        Feasibility::Infeasible { farkas } => Ok(Err(farkas)),
    }
}

/// Convenience: is `goal ≥ 0` on the box?  `Some(true)` with a verified
/// certificate up to `max_degree`, `Some(false)` with an exact
/// counterexample, `None` when undecided.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::certificates::{is_nonnegative_on_box, BoxBound};
///
/// let ctx = Context::new();
/// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
/// let bounds = [
///     BoxBound { var: x.clone(), lo: ctx.int(0), hi: ctx.int(1) },
///     BoxBound { var: y.clone(), lo: ctx.int(0), hi: ctx.int(1) },
/// ];
/// assert_eq!(is_nonnegative_on_box(&(1 - &x * &y), &bounds, 4), Some(true));
/// assert_eq!(is_nonnegative_on_box(&(&x * &y - 1), &bounds, 4), Some(false));
/// ```
pub fn is_nonnegative_on_box(goal: &Ex, bounds: &[BoxBound], max_degree: u32) -> Option<bool> {
    for d in 1..=max_degree.max(1) {
        match prove_nonnegative_on_box(goal, bounds, d) {
            Ok(Outcome::Proved(_)) => return Some(true),
            Ok(Outcome::Refuted { .. }) => return Some(false),
            Ok(Outcome::Unknown(_)) => continue,
            Err(_) => return None,
        }
    }
    None
}

impl Poly {
    /// Express this polynomial as a non-negative combination `Σ λⱼ bⱼ` of
    /// `basis` (same generators), exactly: [`Feasibility::Feasible`] with the
    /// weights, or [`Feasibility::Infeasible`] with a Farkas vector over the
    /// monomials.  Coefficients must be rational.
    ///
    /// This is the linear-algebra core of a Positivstellensatz / Handelman
    /// search; [`prove_nonnegative_on_box`] builds the basis for you.
    ///
    /// # Errors
    ///
    /// `InvalidArgument` if `basis` is empty, generators differ, or a
    /// coefficient is not rational.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::linprog::Feasibility;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let goal = (&x + 1).powi(2).as_poly(&[&x]).unwrap();
    /// let b1 = (&x + 1).as_poly(&[&x]).unwrap();
    /// let b2 = (&x.powi(2) - 1).as_poly(&[&x]).unwrap();
    /// // (x + 1)² = 2(x + 1) + 1·(x² − 1)
    /// match goal.express_as_nonneg_combination(&[&b1, &b2]).unwrap() {
    ///     Feasibility::Feasible(w) => assert_eq!(w.iter().map(ToString::to_string).collect::<Vec<_>>(), ["2", "1"]),
    ///     other => panic!("{other:?}"),
    /// }
    /// ```
    pub fn express_as_nonneg_combination(
        &self,
        basis: &[&Poly],
    ) -> Result<Feasibility, SymplexError> {
        const OP: &str = "Poly::express_as_nonneg_combination";
        let bad = |reason: &str| SymplexError::invalid_argument(OP, reason);
        if basis.is_empty() {
            return Err(bad("basis must not be empty"));
        }
        let mut all: Vec<&Poly> = basis.to_vec();
        all.push(self);
        let monos = Poly::monomial_basis(&all).map_err(|_| bad("generators differ"))?;
        let coeff_vec = |p: &Poly| -> Result<Vec<Q>, SymplexError> {
            monos
                .iter()
                .map(|m| {
                    p.coeff_monomial(m)?
                        .as_rational()
                        .ok_or_else(|| bad("coefficients must be rational"))
                })
                .collect()
        };
        let columns: Vec<Vec<Q>> = basis
            .iter()
            .map(|p| coeff_vec(p))
            .collect::<Result<_, _>>()?;
        let target = coeff_vec(self)?;
        nonneg_combination(&columns, &target)
    }
}

impl Ex {
    /// [`prove_nonnegative_on_box`] as a method.
    pub fn prove_nonnegative_on_box(
        &self,
        bounds: &[BoxBound],
        degree: u32,
    ) -> Result<BoxOutcome, SymplexError> {
        prove_nonnegative_on_box(self, bounds, degree)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Half-lines and the real line (univariate)
// ═══════════════════════════════════════════════════════════════════════════

/// Which unbounded domain a [`HalfLineCertificate`] covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ray {
    /// `x ≥ a`.
    AtLeast,
    /// `x ≤ a`.
    AtMost,
}

/// A verified certificate that a univariate polynomial is non-negative on
/// a half-line.
///
/// With `k = x − a` (or `k = a − x` for [`Ray::AtMost`]) the identity is
///
/// ```text
/// (1 + k)^N · goal(x) = square(x)² · Σᵢ cᵢ kⁱ,      cᵢ ≥ 0,
/// ```
///
/// which proves `goal ≥ 0` for `k ≥ 0`.  `N = 0` is the plain
/// *shift-and-read-off-the-coefficients* certificate (the same sufficient
/// condition `linarith` re-derives in Lean); `N > 0` is a Pólya multiplier,
/// which by Pólya's theorem always exists when `goal` is strictly positive
/// on the closed half-line and has positive leading coefficient.  The
/// square factor collects even-multiplicity zeros, exactly as for the box
/// certificates.
#[derive(Clone, Debug)]
pub struct HalfLineCertificate {
    goal: Poly,
    var: Ex,
    endpoint: Ex,
    ray: Ray,
    polya_power: u32,
    coefficients: Vec<Q>,
    square: Option<Poly>,
}

impl HalfLineCertificate {
    /// The polynomial that was proved non-negative.
    pub fn goal(&self) -> &Poly {
        &self.goal
    }

    /// The variable.
    pub fn var(&self) -> &Ex {
        &self.var
    }

    /// The finite endpoint `a`.
    pub fn endpoint(&self) -> &Ex {
        &self.endpoint
    }

    /// Whether the domain is `x ≥ a` or `x ≤ a`.
    pub fn ray(&self) -> &Ray {
        &self.ray
    }

    /// The Pólya exponent `N` (`0` for a pure shift certificate).
    pub fn polya_power(&self) -> u32 {
        self.polya_power
    }

    /// The non-negative coefficients `cᵢ` of `(1 + k)^N · goal / square²` in
    /// powers of `k`, ascending.
    pub fn coefficients(&self) -> &[Q] {
        &self.coefficients
    }

    /// The square factor `g`, if any.
    pub fn square(&self) -> Option<&Poly> {
        self.square.as_ref()
    }

    /// `k` as an expression: `x − a` or `a − x`.
    pub fn shift_expr(&self) -> Ex {
        match self.ray {
            Ray::AtLeast => &self.var - &self.endpoint,
            Ray::AtMost => &self.endpoint - &self.var,
        }
    }

    /// The certificate as plain data for serialisation with serde.
    ///
    /// The trees hold the names of the symbols and not what is declared about
    /// them: that is in [`declarations`](Self::declarations), and
    /// [`to_json`](Self::to_json) writes both.
    pub fn to_data(&self) -> HalfLineCertificateData {
        HalfLineCertificateData {
            goal: self.goal.to_ex().written_out(),
            var: self.var.written_out(),
            endpoint: self.endpoint.written_out(),
            ray: match self.ray {
                Ray::AtLeast => "at_least".to_string(),
                Ray::AtMost => "at_most".to_string(),
            },
            polya_power: self.polya_power,
            coefficients: self.coefficients.iter().map(serial::q_to_str).collect(),
            square: self.square.as_ref().map(|g| g.to_ex().written_out()),
        }
    }

    /// What is declared about the symbols of the certificate (that `x` is
    /// positive), to be saved beside [`to_data`](Self::to_data) and declared
    /// again with [`Context::declare`] before [`from_data`](Self::from_data).
    pub fn declarations(&self) -> Declarations {
        let mut exprs = vec![self.goal.to_ex()];
        exprs.extend(self.square.as_ref().map(Poly::to_ex));
        self.goal
            .context()
            .declarations_of(exprs.iter().chain([&self.var, &self.endpoint]))
    }

    /// Rebuild from data in `ctx` and **re-verify**; data that does not
    /// verify is rejected.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for malformed data or a failed
    /// verification.
    pub fn from_data(ctx: &Context, data: &HalfLineCertificateData) -> Result<Self, SymplexError> {
        const OP: &str = "HalfLineCertificate::from_data";
        let bad = |reason: String| SymplexError::invalid_argument(OP, reason);
        let var = ctx.from_tree(&data.var);
        serial::require_real(std::slice::from_ref(&var), OP)?;
        let goal_ex = ctx.from_tree(&data.goal);
        let goal = Poly::new(&goal_ex, &[&var])
            .ok_or_else(|| bad(format!("goal `{goal_ex}` is not a polynomial in `{var}`")))?;
        let square = match &data.square {
            Some(t) => {
                let e = ctx.from_tree(t);
                Some(
                    Poly::new(&e, &[&var])
                        .ok_or_else(|| bad(format!("square factor `{e}` is not a polynomial")))?,
                )
            }
            None => None,
        };
        let ray = match data.ray.as_str() {
            "at_least" => Ray::AtLeast,
            "at_most" => Ray::AtMost,
            other => {
                return Err(bad(format!(
                    "unknown ray `{other}` (expected `at_least` or `at_most`)"
                )));
            }
        };
        let cert = HalfLineCertificate {
            goal,
            var,
            endpoint: ctx.from_tree(&data.endpoint).eval(),
            ray,
            polya_power: data.polya_power,
            coefficients: data
                .coefficients
                .iter()
                .map(|s| serial::q_from_str(s, OP))
                .collect::<Result<_, _>>()?,
            square,
        };
        if !cert.verify() {
            return Err(bad("the certificate data does not verify".into()));
        }
        Ok(cert)
    }

    /// JSON form of [`to_data`](Self::to_data) with the
    /// [`declarations`](Self::declarations); [`from_json`](Self::from_json)
    /// re-verifies before accepting.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::certificates::{HalfLineCertificate, Ray, prove_nonnegative_on_halfline};
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let out = prove_nonnegative_on_halfline(&(&x.powi(2) - &x + 1), &x, &ctx.int(0), Ray::AtLeast, 4).unwrap();
    /// let json = out.certificate().unwrap().to_json().unwrap();
    /// let back = HalfLineCertificate::from_json(&Context::new(), &json).unwrap();
    /// assert_eq!(back.polya_power(), out.certificate().unwrap().polya_power());
    /// assert!(back.verify());
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::ComputationFailed`] if serialisation fails.
    pub fn to_json(&self) -> Result<String, SymplexError> {
        let document = serial::document(self.to_data(), self.declarations());
        serde_json::to_string(&document).map_err(|e| {
            SymplexError::computation_failed("HalfLineCertificate::to_json", e.to_string())
        })
    }

    /// Parse [`to_json`](Self::to_json) output in `ctx` and re-verify it.
    ///
    /// What the document declares about its symbols is declared in `ctx`, as
    /// by [`Context::declare`], and the certificate is verified with it.  A
    /// certificate that does not verify on its own declares nothing.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for malformed JSON or data that
    /// does not verify, and the errors of [`Context::declare`].
    pub fn from_json(ctx: &Context, json: &str) -> Result<Self, SymplexError> {
        serial::from_document(ctx, json, "HalfLineCertificate::from_json", Self::from_data)
    }

    /// Recompute `(1 + k)^N · goal` and `square² · Σ cᵢ kⁱ` exactly and
    /// compare them; also checks every `cᵢ ≥ 0`, that the endpoint and the
    /// coefficients of the goal and of the square are rational numbers, and
    /// that the variable is not known not to be real.
    ///
    /// `false` also for a power above 10,000.
    pub fn verify(&self) -> bool {
        if !serial::over_the_reals([&self.goal].into_iter().chain(&self.square))
            || self.goal.gens() != std::slice::from_ref(&self.var)
            || self.endpoint.as_rational().is_none()
            || self.polya_power > serial::MAX_EXPONENT
            || self.coefficients.len() > serial::MAX_EXPONENT as usize + 1
            || self.coefficients.iter().any(|c| *c < Q::zero())
        {
            return false;
        }
        let ctx = self.goal.context();
        let k = self.shift_expr();
        let mut rhs = ctx.zero();
        for (i, c) in self.coefficients.iter().enumerate() {
            rhs += ctx.from_rational(c.clone()) * k.powi(i as i64);
        }
        if let Some(g) = &self.square {
            rhs = g.to_ex().powi(2) * rhs;
        }
        let lhs = (1 + &k).powi(i64::from(self.polya_power)) * self.goal.to_ex();
        let vars = [&self.var];
        match (Poly::new(&lhs, &vars), Poly::new(&rhs, &vars)) {
            (Some(l), Some(r)) => l.equals(&r),
            _ => false,
        }
    }

    /// The identity `(1 + k)^N · goal = square² · Σ cᵢ kⁱ` as an
    /// [`Equation`].
    pub fn identity(&self) -> Equation {
        let ctx = self.goal.context();
        let k = self.shift_expr();
        let mut rhs = ctx.zero();
        for (i, c) in self.coefficients.iter().enumerate() {
            rhs += ctx.from_rational(c.clone()) * k.powi(i as i64);
        }
        if let Some(g) = &self.square {
            rhs = g.to_ex().powi(2) * rhs;
        }
        let lhs = if self.polya_power == 0 {
            self.goal.to_ex()
        } else {
            (1 + &k).powi(i64::from(self.polya_power)) * self.goal.to_ex()
        };
        Equation::new(lhs, rhs)
    }

    /// The hint terms of the Lean proof, for an existing proof skeleton:
    /// one entry per power of `k = x − a` (or `a − x`) with a positive
    /// coefficient, given the caller's name `hk` of the hypothesis
    /// `0 ≤ k` — `hk` itself for the first power, `pow_nonneg hk n` above,
    /// each wrapped in `mul_nonneg (sq_nonneg g) (…)` when the certificate
    /// has a square factor.  The constant term needs no hint.
    ///
    /// With a Pólya power `N > 0` the identity proves
    /// `0 ≤ (1 + k) ^ N * goal`; the caller then divides by
    /// `pow_pos (by linarith) N` as [`to_lean`](Self::to_lean) does.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::certificates::{prove_nonnegative_on_halfline, Ray};
    /// use symplex::lean::LeanOpts;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// // x² − 2x + 3 = (x − 1)² + 2 on x ≥ 1: coefficients [2, 0, 1] in k = x − 1.
    /// let out = prove_nonnegative_on_halfline(&(&x.powi(2) - &x * 2 + 3), &x, &ctx.int(1), Ray::AtLeast, 0).unwrap();
    /// let cert = out.certificate().unwrap();
    /// assert_eq!(cert.lean_hints("hk", &LeanOpts::default()).unwrap(), vec!["pow_nonneg hk 2"]);
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::NotImplemented`] if the square factor cannot be
    /// rendered.
    pub fn lean_hints(&self, hk: &str, opts: &LeanOpts) -> Result<Vec<String>, SymplexError> {
        let square_hint = match &self.square {
            Some(g) => Some(format!("sq_nonneg ({})", g.to_ex().to_lean_with(opts)?)),
            None => None,
        };
        let mut hints: Vec<String> = Vec::new();
        for (i, c) in self.coefficients.iter().enumerate() {
            if *c <= Q::zero() {
                continue;
            }
            let h = match i {
                0 => None,
                1 => Some(hk.to_string()),
                _ => Some(format!("pow_nonneg {hk} {i}")),
            };
            let h = match (&square_hint, h) {
                (Some(sq), Some(h)) => format!("mul_nonneg ({sq}) ({h})"),
                (Some(sq), None) => sq.clone(),
                (None, Some(h)) => h,
                (None, None) => continue,
            };
            hints.push(h);
        }
        Ok(hints)
    }

    /// The variable in the binder of the theorem, and the options to render
    /// with: another name than that of the variable if the proof uses that.
    fn theorem_variable(&self, opts: &LeanOpts) -> Result<(String, LeanOpts), SymplexError> {
        let var = std::slice::from_ref(&self.var);
        let (vars, opts) = theorem_variables(var, opts, |v| matches!(v, "hk" | "hpos" | "hprod"))?;
        Ok((vars.concat(), opts))
    }

    /// A Lean 4 / Mathlib theorem `0 ≤ goal` for `a ≤ x` (or `x ≤ a`).
    ///
    /// Shape for `N = 0`:
    /// ```text
    /// theorem name (x : ℝ) (h_x_lo : a ≤ x) : 0 ≤ goal := by
    ///   have hk : 0 ≤ x - a := sub_nonneg.mpr h_x_lo
    ///   nlinarith [pow_nonneg hk 2, pow_nonneg hk 3]
    /// ```
    /// and for a Pólya multiplier the product `(1 + (x - a)) ^ N * goal` is
    /// shown non-negative the same way and divided out with
    /// `nonneg_of_mul_nonneg_right`.  A square factor turns every hint into
    /// `mul_nonneg (sq_nonneg g) (…)`.
    pub fn to_lean(&self, theorem_name: &str) -> Result<String, SymplexError> {
        self.to_lean_with(theorem_name, &LeanOpts::default())
    }

    /// [`to_lean`](Self::to_lean) with explicit rendering options.
    pub fn to_lean_with(
        &self,
        theorem_name: &str,
        opts: &LeanOpts,
    ) -> Result<String, SymplexError> {
        let (vars, opts) = self.theorem_variable(opts)?;
        let (v, opts) = (&vars, &opts);
        let real = &opts.real_type;
        let hyp_name = bound_name("h", &self.var.to_string(), &self.ray);
        let a = self.endpoint.to_lean_with(opts)?;
        let goal = self.goal.to_ex().to_lean_with(opts)?;
        let (hyp, k) = match self.ray {
            Ray::AtLeast => (format!("{a} ≤ {v}"), format!("{v} - {a}")),
            Ray::AtMost => (format!("{v} ≤ {a}"), format!("{a} - {v}")),
        };
        let square_hint = self.square.is_some();
        // One hint per power of k that carries a positive coefficient.
        let hints = self.lean_hints("hk", opts)?;
        let tactic_name = if square_hint || self.coefficients.len() > 2 {
            "nlinarith"
        } else {
            "linarith"
        };
        let hint_list = if hints.is_empty() {
            String::new()
        } else {
            format!(" [{}]", hints.join(", "))
        };
        let mut out = format!(
            "theorem {} ({v} : {real}) ({hyp_name} : {hyp}) :\n    0 ≤ {goal} := by\n  have hk : 0 ≤ {k} := sub_nonneg.mpr {hyp_name}\n",
            lean_ident(theorem_name),
        );
        if self.polya_power == 0 {
            out.push_str(&format!("  {tactic_name}{hint_list}\n"));
        } else {
            let n = self.polya_power;
            out.push_str(&format!(
                "  have hpos : 0 < (1 + ({k})) ^ {n} := pow_pos (by linarith) {n}\n  have hprod : 0 ≤ (1 + ({k})) ^ {n} * ({goal}) := by nlinarith{hint_list}\n  exact nonneg_of_mul_nonneg_right hprod hpos\n"
            ));
        }
        Ok(wrap_lean(&out, MATHLIB_LINE_WIDTH))
    }
}

impl fmt::Display for HalfLineCertificate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Equation { lhs, rhs } = self.identity();
        write!(f, "{lhs} = {rhs}")?;
        match self.ray {
            Ray::AtLeast => write!(f, ", {} ≥ {}", self.var, self.endpoint),
            Ray::AtMost => write!(f, ", {} ≤ {}", self.var, self.endpoint),
        }
    }
}

/// Result of [`prove_nonnegative_on_halfline`]: an [`Outcome`] with a
/// [`HalfLineCertificate`] or a [`HalfLineUnknown`].  A refutation's
/// `point` has the single entry `(var, value)`.
pub type HalfLineOutcome = Outcome<HalfLineCertificate, HalfLineUnknown>;

/// Why [`prove_nonnegative_on_halfline`] gave neither a certificate nor a
/// counterexample.  As a rule the goal is non-negative on the half-line
/// (decided exactly by Sturm's theorem) but no certificate was found within
/// the Pólya budget — this happens when the goal has an interior zero that is
/// not an even-multiplicity factor over ℚ (an irreducible sum of squares with
/// an irrational double root); [`nonnegative`](Self::nonnegative) says so.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HalfLineUnknown {
    /// The largest Pólya exponent tried.
    pub max_polya_power: u32,
    /// Is the goal non-negative on the half-line by Sturm's theorem?
    /// `None` for a goal of a degree above 10,000, for which that is not
    /// computed; `Some(false)` if it is negative between two roots that are
    /// too close for a rational point between them to be found.
    pub nonnegative: Option<bool>,
}

impl fmt::Display for HalfLineUnknown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.nonnegative {
            Some(true) => write!(f, "non-negative by Sturm's theorem, but ")?,
            Some(false) => write!(
                f,
                "negative somewhere by Sturm's theorem, but no point found; "
            )?,
            None => {}
        }
        write!(
            f,
            "no certificate up to Pólya power {}",
            self.max_polya_power
        )
    }
}

/// Coefficients (ascending in `k`) of `p(x)` rewritten in `k` where
/// `x = a + k` (`AtLeast`) or `x = a − k` (`AtMost`).
fn shifted_coefficients(p: &Poly, var: &Ex, a: &Ex, ray: &Ray) -> Option<Vec<Q>> {
    let ctx = p.context();
    let k = ctx.symbol("__k");
    let x_of_k = match ray {
        Ray::AtLeast => a + &k,
        Ray::AtMost => a - &k,
    };
    let q = p.to_ex().subs(var, &x_of_k);
    let qp = Poly::new(&q, &[&k])?;
    let coeffs = qp.all_coeffs()?; // highest first
    let mut asc: Vec<Q> = coeffs
        .iter()
        .rev()
        .map(|c| c.as_rational())
        .collect::<Option<_>>()?;
    while asc.len() > 1 && asc.last().is_some_and(Rational::is_zero) {
        asc.pop();
    }
    Some(asc)
}

/// Multiply the coefficient list by `(1 + k)`.
fn times_one_plus_k(c: &[Integer]) -> Vec<Integer> {
    let mut out = vec![Integer::zero(); c.len() + 1];
    for (i, ci) in c.iter().enumerate() {
        out[i] += ci;
        out[i + 1] += ci;
    }
    out
}

/// Find a point of the half-line where `p < 0`.
///
/// Between two neighbouring roots `p` has one sign, so a point of every gap
/// decides.  The isolating intervals are disjoint, hold one root each, and
/// end at no root of their own: their ends, the middles between neighbours
/// and a point beyond all roots are such points.
fn halfline_counterexample(p: &Poly, var: &Ex, a: &Q, ray: &Ray) -> Option<(Q, Q)> {
    let ctx = p.context();
    let e = p.to_ex();
    let eval = |x: &Q| -> Option<Q> {
        e.subs(var, &ctx.from_rational(x.clone()))
            .eval()
            .as_rational()
    };
    let one = Q::one();
    let inside = |x: &Q| match ray {
        Ray::AtLeast => x >= a,
        Ray::AtMost => x <= a,
    };
    // Candidate points: the endpoint, midpoints and outer points of the root
    // isolating intervals, and a point beyond all roots.
    let mut candidates: Vec<Q> = vec![a.clone()];
    let iv = e.real_roots_isolate(var);
    for interval in &iv {
        if let (Some(l), Some(h)) = (interval.lower.as_rational(), interval.upper.as_rational()) {
            candidates.push((&l + &h) / Q::from(2));
            candidates.push(&l - &one);
            candidates.push(&h + &one);
            candidates.push((&l + a) / Q::from(2));
        }
    }
    let far = match ray {
        Ray::AtLeast => a + Q::from(1000),
        Ray::AtMost => a - Q::from(1000),
    };
    candidates.push(far);
    // Up to 0.65 the list ended here, and a goal that is negative only
    // between two roots less than 1 apart was called non-negative.
    let half = |x: Q, y: &Q| (x + y) / Q::from(2);
    let mut cells: Vec<(Q, Q)> = iv
        .iter()
        .filter_map(|i| Some((i.lower.as_rational()?, i.upper.as_rational()?)))
        .collect();
    cells.push((a.clone(), a.clone()));
    cells.sort();
    candidates.extend(cells.windows(2).map(|w| half(w[0].1.clone(), &w[1].0)));
    candidates.extend(cells.iter().flat_map(|(l, h)| [l.clone(), h.clone()]));
    let negative_at = |x: &Q| eval(x).filter(|v| inside(x) && *v < Q::zero());
    for x in candidates {
        if let Some(v) = negative_at(&x) {
            return Some((x, v));
        }
    }
    // Two roots within the width of an interval (1/1024), the first of them
    // rational and the lower end of the second's interval: halve towards it.
    // Integer polynomials of degree n with coefficients of b bits have roots
    // at least 2^(−n·(b + log₂ n)) apart (Mahler); 4096 steps are enough for
    // degree 20 with numbers of 60 digits.
    let is_root = |x: &Q| eval(x).is_some_and(|v| v.is_zero());
    for w in cells.windows(2) {
        let root = &w[0].1;
        if *root != w[1].0 || !is_root(root) {
            continue;
        }
        let mut x = half(w[1].1.clone(), root);
        for _ in 0..4096 {
            if let Some(v) = negative_at(&x) {
                return Some((x, v));
            }
            x = half(x, root);
        }
    }
    None
}

/// Prove `goal ≥ 0` for `var ≥ a` ([`Ray::AtLeast`]) or `var ≤ a`
/// ([`Ray::AtMost`]) with a [`HalfLineCertificate`], or refute it exactly.
///
/// The search: shift to `k ≥ 0`; if every coefficient of the shifted
/// polynomial is non-negative that is the certificate (`N = 0`); otherwise
/// multiply by `(1 + k)` up to `max_polya_power` times (at most 10,000, which
/// take about 8 s); if that fails, split
/// off even-multiplicity factors (`goal = g²·h`) and retry on `h`.  A goal
/// that is negative somewhere on the half-line is refuted with an exact
/// point; a goal that is non-negative (by Sturm's theorem) but has no
/// certificate of this form is reported as [`HalfLineOutcome::Unknown`].
///
/// The statement is about every real `var` of the half-line, whatever is
/// declared about the symbol: `x ≥ 0` is refuted on `x ≥ −1`, also for an `x`
/// declared positive.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if `a` is not a rational literal, or
/// `goal` is not a univariate polynomial in `var` with rational
/// coefficients.
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::certificates::{prove_nonnegative_on_halfline, HalfLineOutcome, Ray};
///
/// let ctx = Context::new();
/// let j = ctx.symbol("j");
/// // (j − 1)(j − 3) ≥ 0 for j ≥ 3:  p(3 + k) = k² + 2k, all coefficients ≥ 0.
/// let p = (&j - 1) * (&j - 3);
/// let out = prove_nonnegative_on_halfline(&p, &j, &ctx.int(3), Ray::AtLeast, 10).unwrap();
/// let cert = out.certificate().unwrap();
/// assert_eq!(cert.polya_power(), 0);
/// assert!(cert.verify());
/// // For j ≥ 2 the claim is false (p(5/2) < 0).
/// assert!(matches!(
///     prove_nonnegative_on_halfline(&p, &j, &ctx.int(2), Ray::AtLeast, 10).unwrap(),
///     HalfLineOutcome::Refuted { .. }
/// ));
/// ```
pub fn prove_nonnegative_on_halfline(
    goal: &Ex,
    var: &Ex,
    a: &Ex,
    ray: Ray,
    max_polya_power: u32,
) -> Result<HalfLineOutcome, SymplexError> {
    let bad =
        |reason: &str| SymplexError::invalid_argument("prove_nonnegative_on_halfline", reason);
    serial::require_real(std::slice::from_ref(var), "prove_nonnegative_on_halfline")?;
    // No certificate with a larger power verifies.
    let max_polya_power = max_polya_power.min(serial::MAX_EXPONENT);
    let a_ex = a.eval();
    let a_q = a_ex
        .as_rational()
        .ok_or_else(|| bad("the endpoint must be a rational literal"))?;
    let goal_poly =
        Poly::new(goal, &[var]).ok_or_else(|| bad("goal must be a polynomial in the variable"))?;
    if !goal_poly.has_rational_coeffs() {
        return Err(bad("goal must have rational coefficients"));
    }
    let ctx: Context = goal.context();

    // Exact decision first, so a false claim is refuted with a point and a
    // true one never gets a spurious Unknown from a failed search.
    let (lo, hi) = match ray {
        Ray::AtLeast => (a_ex.clone(), ctx.infinity()),
        Ray::AtMost => (ctx.neg_infinity(), a_ex.clone()),
    };
    let nonnegative = goal_poly.is_nonnegative_on(&lo, &hi);
    if Truth::from(nonnegative).is_false() {
        return Ok(match halfline_counterexample(&goal_poly, var, &a_q, &ray) {
            Some((point, value)) => Outcome::Refuted {
                point: vec![(var.clone(), point)],
                value,
                param_value: None,
            },
            None => Outcome::Unknown(HalfLineUnknown {
                max_polya_power,
                nonnegative,
            }),
        });
    }

    let try_certify = |p: &Poly, square: Option<&Poly>| -> Option<HalfLineCertificate> {
        // Over the integers: a sum of two fractions costs a gcd, and 2,000
        // steps took 37 s.
        let rational = shifted_coefficients(p, var, &a_ex, &ray)?;
        let scale = rational
            .iter()
            .fold(Integer::one(), |l, c| l.lcm(c.denom()));
        let mut coeffs: Vec<Integer> = rational
            .iter()
            .map(|c| c.numer() * (&scale / c.denom()))
            .collect();
        for n in 0..=max_polya_power {
            if coeffs.iter().all(|c| !c.is_negative()) {
                let cert = HalfLineCertificate {
                    goal: goal_poly.clone(),
                    var: var.clone(),
                    endpoint: a_ex.clone(),
                    ray: ray.clone(),
                    polya_power: n,
                    coefficients: coeffs
                        .into_iter()
                        .map(|c| Q::from_parts(c, scale.clone()))
                        .collect(),
                    square: square.cloned(),
                };
                return cert.verify().then_some(cert);
            }
            coeffs = times_one_plus_k(&coeffs);
        }
        None
    };

    if let Some(c) = try_certify(&goal_poly, None) {
        return Ok(HalfLineOutcome::Proved(c));
    }
    if let Some((g, h)) = split_square_factor(&goal_poly, &[var])
        && let Some(c) = try_certify(&h, Some(&g))
    {
        return Ok(HalfLineOutcome::Proved(c));
    }
    // Undecided by Sturm's theorem (degree above 10,000): the sample points
    // may still show that the goal is false.
    if nonnegative.is_none()
        && let Some((point, value)) = halfline_counterexample(&goal_poly, var, &a_q, &ray)
    {
        return Ok(Outcome::Refuted {
            point: vec![(var.clone(), point)],
            value,
            param_value: None,
        });
    }
    Ok(Outcome::Unknown(HalfLineUnknown {
        max_polya_power,
        nonnegative,
    }))
}

/// A verified proof that a univariate polynomial is non-negative on all of
/// ℝ: a pair of half-line certificates meeting at `split`.
#[derive(Clone, Debug)]
pub struct RealLineCertificate {
    /// Certificate for `x ≥ split`.
    pub upper: HalfLineCertificate,
    /// Certificate for `x ≤ split`.
    pub lower: HalfLineCertificate,
}

/// Serialisable form of a [`RealLineCertificate`]: its two halves.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RealLineCertificateData {
    /// The `x ≥ split` half.
    pub upper: HalfLineCertificateData,
    /// The `x ≤ split` half.
    pub lower: HalfLineCertificateData,
}

impl RealLineCertificate {
    /// The goal (shared by both halves).
    pub fn goal(&self) -> &Poly {
        &self.upper.goal
    }

    /// Both halves re-verified.
    pub fn verify(&self) -> bool {
        let (upper, lower) = (&self.upper, &self.lower);
        // One goal in one variable, on both sides of one point: each half
        // alone says nothing about the other's.
        upper.ray == Ray::AtLeast
            && lower.ray == Ray::AtMost
            && upper.endpoint == lower.endpoint
            && upper.var == lower.var
            && upper.goal.equals(&lower.goal)
            && upper.verify()
            && lower.verify()
    }

    /// The serialisable form.
    ///
    /// The trees hold the names of the symbols and not what is declared about
    /// them: that is in [`declarations`](Self::declarations), and
    /// [`to_json`](Self::to_json) writes both.
    pub fn to_data(&self) -> RealLineCertificateData {
        RealLineCertificateData {
            upper: self.upper.to_data(),
            lower: self.lower.to_data(),
        }
    }

    /// What is declared about the symbols of the certificate (that `x` is
    /// positive), to be saved beside [`to_data`](Self::to_data) and declared
    /// again with [`Context::declare`] before [`from_data`](Self::from_data).
    pub fn declarations(&self) -> Declarations {
        // Two halves of one goal in one variable.
        self.upper.declarations()
    }

    /// Rebuild from the serialisable form into `ctx`, re-verifying.
    ///
    /// # Errors
    ///
    /// As [`HalfLineCertificate::from_data`]; also if the halves are not
    /// about one goal or do not meet at the same point.
    pub fn from_data(ctx: &Context, data: &RealLineCertificateData) -> Result<Self, SymplexError> {
        let cert = RealLineCertificate {
            upper: HalfLineCertificate::from_data(ctx, &data.upper)?,
            lower: HalfLineCertificate::from_data(ctx, &data.lower)?,
        };
        if !cert.verify() {
            return Err(SymplexError::invalid_argument(
                "RealLineCertificate::from_data",
                "the two halves do not verify as one certificate",
            ));
        }
        Ok(cert)
    }

    /// The certificate as JSON, with its [`declarations`](Self::declarations).
    ///
    /// # Errors
    ///
    /// [`SymplexError::ComputationFailed`] if serialisation fails.
    pub fn to_json(&self) -> Result<String, SymplexError> {
        let document = serial::document(self.to_data(), self.declarations());
        serde_json::to_string_pretty(&document).map_err(|e| {
            SymplexError::computation_failed("RealLineCertificate::to_json", e.to_string())
        })
    }

    /// Parse [`to_json`](Self::to_json) output into `ctx`, re-verifying.
    ///
    /// What the document declares about its symbols is declared in `ctx`, as
    /// by [`Context::declare`], and the certificate is verified with it.  A
    /// certificate that does not verify on its own declares nothing.
    ///
    /// # Errors
    ///
    /// As [`from_data`](Self::from_data) and [`Context::declare`];
    /// `InvalidArgument` for malformed JSON.
    pub fn from_json(ctx: &Context, json: &str) -> Result<Self, SymplexError> {
        serial::from_document(ctx, json, "RealLineCertificate::from_json", Self::from_data)
    }

    /// A Lean theorem with no hypotheses, by cases on `le_total split x`.
    pub fn to_lean(&self, theorem_name: &str) -> Result<String, SymplexError> {
        self.to_lean_with(theorem_name, &LeanOpts::default())
    }

    /// [`to_lean`](Self::to_lean) with explicit rendering options.
    pub fn to_lean_with(
        &self,
        theorem_name: &str,
        opts: &LeanOpts,
    ) -> Result<String, SymplexError> {
        let up = self.upper.to_lean_with("_", opts)?;
        let lo = self.lower.to_lean_with("_", opts)?;
        // Take the tactic blocks (everything after the `:= by` line).
        let body = |text: &str| -> String {
            text.split_once(":= by\n")
                .map(|(_, b)| b.to_string())
                .unwrap_or_default()
        };
        let (v, opts) = self.upper.theorem_variable(opts)?;
        let opts = &opts;
        let var = self.upper.var.to_string();
        let [lo_name, hi_name] =
            [Ray::AtLeast, Ray::AtMost].map(|side| bound_name("h", &var, &side));
        let a = self.upper.endpoint.to_lean_with(opts)?;
        let goal = self.upper.goal.to_ex().to_lean_with(opts)?;
        let indent = |b: String| -> String {
            b.lines()
                .map(|l| format!("  {l}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let text = format!(
            "theorem {} ({v} : {}) : 0 ≤ {goal} := by\n  rcases le_total {a} {v} with {lo_name} | {hi_name}\n  · -- {a} ≤ {v}\n{}\n  · -- {v} ≤ {a}\n{}\n",
            lean_ident(theorem_name),
            opts.real_type,
            indent(body(&up)),
            indent(body(&lo)),
        );
        Ok(wrap_lean(&text, MATHLIB_LINE_WIDTH))
    }
}

impl fmt::Display for RealLineCertificate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}; {}", self.upper, self.lower)
    }
}

// ── The `Certificate` trait, delegating to the inherent methods ────────────

impl Certificate for BoxCertificate {
    fn goal(&self) -> &Poly {
        BoxCertificate::goal(self)
    }
    fn verify(&self) -> bool {
        BoxCertificate::verify(self)
    }
    fn to_lean_with(&self, theorem_name: &str, opts: &LeanOpts) -> Result<String, SymplexError> {
        BoxCertificate::to_lean_with(self, theorem_name, opts)
    }
    fn to_json(&self) -> Result<String, SymplexError> {
        BoxCertificate::to_json(self)
    }
    fn from_json(ctx: &Context, json: &str) -> Result<Self, SymplexError> {
        BoxCertificate::from_json(ctx, json)
    }
}

impl Certificate for HalfLineCertificate {
    fn goal(&self) -> &Poly {
        HalfLineCertificate::goal(self)
    }
    fn verify(&self) -> bool {
        HalfLineCertificate::verify(self)
    }
    fn to_lean_with(&self, theorem_name: &str, opts: &LeanOpts) -> Result<String, SymplexError> {
        HalfLineCertificate::to_lean_with(self, theorem_name, opts)
    }
    fn to_json(&self) -> Result<String, SymplexError> {
        HalfLineCertificate::to_json(self)
    }
    fn from_json(ctx: &Context, json: &str) -> Result<Self, SymplexError> {
        HalfLineCertificate::from_json(ctx, json)
    }
}

impl Certificate for RealLineCertificate {
    fn goal(&self) -> &Poly {
        RealLineCertificate::goal(self)
    }
    fn verify(&self) -> bool {
        RealLineCertificate::verify(self)
    }
    fn to_lean_with(&self, theorem_name: &str, opts: &LeanOpts) -> Result<String, SymplexError> {
        RealLineCertificate::to_lean_with(self, theorem_name, opts)
    }
    fn to_json(&self) -> Result<String, SymplexError> {
        RealLineCertificate::to_json(self)
    }
    fn from_json(ctx: &Context, json: &str) -> Result<Self, SymplexError> {
        RealLineCertificate::from_json(ctx, json)
    }
}

/// Prove `goal ≥ 0` on all of ℝ (univariate) by splitting at `split` into
/// two half-line certificates.
///
/// Returns `Ok(None)` when one side could not be certified (the goal is
/// negative somewhere, or has a zero that is not an even-multiplicity
/// rational factor).
///
/// ```
/// use symplex::prelude::*;
/// use symplex::certificates::prove_nonnegative_on_reals;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let cert = prove_nonnegative_on_reals(&(&x.powi(2) - &x + 1), &x, &ctx.int(0), 10).unwrap().unwrap();
/// assert!(cert.verify());
/// assert!(cert.to_lean("pos_quadratic").unwrap().contains("rcases le_total"));
/// ```
pub fn prove_nonnegative_on_reals(
    goal: &Ex,
    var: &Ex,
    split: &Ex,
    max_polya_power: u32,
) -> Result<Option<RealLineCertificate>, SymplexError> {
    let upper = prove_nonnegative_on_halfline(goal, var, split, Ray::AtLeast, max_polya_power)?;
    let lower = prove_nonnegative_on_halfline(goal, var, split, Ray::AtMost, max_polya_power)?;
    match (upper, lower) {
        (HalfLineOutcome::Proved(upper), HalfLineOutcome::Proved(lower)) => {
            Ok(Some(RealLineCertificate { upper, lower }))
        }
        _ => Ok(None),
    }
}
