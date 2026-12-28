//! Univariate factorization over ℤ via Berlekamp–Zassenhaus (mod-p factoring, Hensel lifting, recombination).
//!
//! This module implements the classical Zassenhaus algorithm for factoring a
//! square-free primitive polynomial `f ∈ ℤ[x]` into irreducibles:
//!
//! 1. **Choose primes.**  Small odd primes `p` with `p ∤ lc(f)` and `f mod p`
//!    square-free are tried; the one producing the fewest modular factors is
//!    kept.  The sets of achievable factor degrees are intersected across all
//!    tried primes, which often proves irreducibility outright.
//! 2. **Factor mod p** with Cantor–Zassenhaus (distinct-degree splitting
//!    followed by equal-degree splitting).  Arithmetic in `GF(p)[x]` is
//!    the value-level ring [`PolyIn<Fp64>`](modpoly::PolyIn) (`u64`
//!    coefficients, `p < 2³¹`); the integer side is `GenPoly<BigInt>`.
//! 3. **Hensel lift** the modular factorization to `p^k` where
//!    `p^k > 2 · 2ⁿ · ‖f‖₂ · |lc(f)|` (the Mignotte bound) using linear
//!    multifactor lifting.
//! 4. **Recombine** by trying subsets of the lifted factors of increasing
//!    size.  Each candidate is `lc · ∏ gᵢ` reduced to symmetric residues,
//!    made primitive, and tested by exact trial division.  Cheap filters
//!    (achievable degree, constant-term divisibility) reject almost all
//!    spurious subsets without a division.
//! 5. **Verify** the final factorization by multiplying back.  If anything
//!    is inconsistent the input is returned unfactored — the result is
//!    never wrong, at worst incomplete.
//!
//! The subset search is exponential in the number of modular factors, so
//! it is bounded by [`MAX_RECOMBINATION_SUBSETS`].  When the budget is
//! exhausted the remaining (possibly reducible) cofactor is returned as a
//! single factor and a `tracing::warn!` is emitted.  Callers inside the
//! crate that need to know whether every returned factor is certified
//! irreducible use `factor_zassenhaus_checked`, which reports that as a
//! flag; the public functions keep their signatures.
//!
//! # Examples
//!
//! ```
//! use symplex::factor_zassenhaus::{factor_zassenhaus, Poly};
//! use num_bigint::BigInt;
//! use num_rational::Ratio;
//!
//! let c = |n: i64| Ratio::from_integer(BigInt::from(n));
//! // x^4 + 4 = (x^2 - 2x + 2)(x^2 + 2x + 2)   (Sophie Germain identity)
//! let f = Poly::from_coeffs(vec![c(4), c(0), c(0), c(0), c(1)]);
//! let factors = factor_zassenhaus(&f);
//! assert_eq!(factors.len(), 2);
//! assert!(factors.iter().all(|(g, m)| g.degree() == Some(2) && *m == 1));
//! ```

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::Ratio;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::modpoly::{Fp64, PolyIn, RingOps};
use super::multipoly::{MonomialOrd, MultiPoly};

// The dense polynomial types live in crate-private modules; re-export them
// (and the coefficient traits their documentation refers to) so that callers
// of this public module can construct inputs.
pub use super::dense::Poly;
pub use super::generic::GenPoly;

/// Coefficient-ring traits used by [`GenPoly`] (re-exported so that the
/// polynomial types above are fully documented and usable generically).
pub mod traits {
    pub use crate::poly::traits::{
        BindingStrength, CoeffDisplay, EuclideanDomain, Field, IntegralCoeff, Ring,
    };
}

/// The value-level polynomial ring `𝔽ₚ[x]` behind [`factor_mod_p`] and the
/// modular steps of the Zassenhaus algorithm: [`DensePoly`](modpoly::DensePoly)
/// (also named `PolyIn`) over [`Fp64`] or any other
/// [`CoeffDomain`](domain::CoeffDomain).
pub mod modpoly {
    pub use crate::poly::modpoly::{DensePoly, DivRem, ExtendedGcd, Fp64, PolyIn, RingOps};
}

/// Coefficient domains as values ([`CoeffDomain`](domain::CoeffDomain)):
/// `ℚ`, `ℤ`, `ℚ(i)` and any element-level field, for
/// [`DensePoly`](modpoly::DensePoly).
pub mod domain {
    pub use crate::poly::domain::{CoeffDomain, FieldOf, GaussQ, GaussQQ, QQ, ZZ};
}

// ═══════════════════════════════════════════════════════════════════════════
// Tunables
// ═══════════════════════════════════════════════════════════════════════════

/// A factorization over `GF(p)`: the leading coefficient and the monic
/// irreducible factors (ascending coefficients in `[0, p)`) with
/// multiplicities.  Returned by [`factor_mod_p`].
pub type ModPFactorization = (u64, Vec<(Vec<u64>, u32)>);

/// A factorization over ℤ of a multivariate polynomial: rational content
/// and `(factor, multiplicity)` pairs.  Returned by [`factor_multivariate`].
pub type MultiFactorization<O> = (Ratio<BigInt>, Vec<(MultiPoly<O>, u32)>);

/// Number of usable primes whose modular factorizations are compared; the
/// one with the fewest factors is used for lifting.
pub const PRIMES_TO_TRY: usize = 5;

/// Upper bound on the number of factor subsets examined during
/// recombination.  Beyond this the remaining cofactor is returned as-is.
pub const MAX_RECOMBINATION_SUBSETS: usize = 400_000;

/// Upper bound on the work of the products and trial divisions of the
/// recombination, in coefficient products times the 64-bit words of the
/// modulus: about ten seconds.  The number of subsets does not bound it: the
/// 32 factors of `x¹⁰⁰⁰ + … + x + 1` modulo 5 come in reciprocal pairs, each
/// union of pairs passes the test of the constant term, and up to 0.60 its
/// recombination took more than a minute.  Beyond it the remaining cofactor
/// is returned as with the bound on the subsets.
const MAX_RECOMBINATION_WORK: u64 = 400_000_000;

/// Maximum number of candidate primes examined before giving up on finding
/// one for which `f mod p` is square-free.
const MAX_PRIMES_EXAMINED: usize = 600;

/// Largest prime allowed for the `u64` finite-field arithmetic
/// (products of two residues must fit in `u64`).  [`factor_mod_p`] accepts
/// odd primes strictly below this bound.
pub const MAX_PRIME: u64 = 1 << 31;

/// Largest univariate degree the Kronecker substitution in
/// [`factor_multivariate`] is allowed to produce.
pub const MAX_KRONECKER_SUBSTITUTION_DEGREE: usize = 96;

/// Upper bound on the factor subsets examined when regrouping the
/// univariate factors of a Kronecker image back into multivariate factors.
const MAX_MULTIVARIATE_SUBSETS: usize = 20_000;

// ═══════════════════════════════════════════════════════════════════════════
// Public API
// ═══════════════════════════════════════════════════════════════════════════

/// Factor a polynomial over ℤ into primitive irreducible factors with
/// multiplicities.
///
/// The rational content (GCD of the coefficients, with sign) is removed and
/// **not** returned; use [`factor_zassenhaus_with_content`] to get it.  Each
/// returned factor is primitive with positive leading coefficient, and the
/// list is sorted by degree, then coefficients.  The zero polynomial and
/// constants produce an empty list.
///
/// # Examples
///
/// ```
/// use symplex::factor_zassenhaus::{factor_zassenhaus, Poly};
/// use num_bigint::BigInt;
/// use num_rational::Ratio;
///
/// let c = |n: i64| Ratio::from_integer(BigInt::from(n));
/// // 2·(x − 1)²·(x + 1) = 2x³ − 2x² − 2x + 2
/// let f = Poly::from_coeffs(vec![c(2), c(-2), c(-2), c(2)]);
/// let factors = factor_zassenhaus(&f);
/// let x_plus_1 = Poly::from_coeffs(vec![c(1), c(1)]);
/// let x_minus_1 = Poly::from_coeffs(vec![c(-1), c(1)]);
/// assert_eq!(factors, vec![(x_minus_1, 2), (x_plus_1, 1)]);
/// ```
#[must_use]
pub fn factor_zassenhaus(f: &Poly) -> Vec<(Poly, u32)> {
    factor_zassenhaus_with_content(f).1
}

/// Factor a polynomial over ℤ, returning `(content, factors)`.
///
/// `content` is the rational GCD of the coefficients with sign chosen so
/// that every factor has a positive leading coefficient, and
/// `f = content · ∏ factorᵢ^multᵢ` exactly.  Constants return
/// `(c, [])`; the zero polynomial returns `(0, [])`.
///
/// # Examples
///
/// ```
/// use symplex::factor_zassenhaus::{factor_zassenhaus_with_content, Poly};
/// use num_bigint::BigInt;
/// use num_rational::Ratio;
///
/// let c = |n: i64| Ratio::from_integer(BigInt::from(n));
/// // -3x² + 3 = -3·(x − 1)(x + 1)
/// let f = Poly::from_coeffs(vec![c(3), c(0), c(-3)]);
/// let (content, factors) = factor_zassenhaus_with_content(&f);
/// assert_eq!(content, c(-3));
/// assert_eq!(factors.len(), 2);
/// ```
#[must_use]
pub fn factor_zassenhaus_with_content(f: &Poly) -> (Ratio<BigInt>, Vec<(Poly, u32)>) {
    let (content, factors, _complete) = factor_zassenhaus_checked(f);
    (content, factors)
}

/// [`factor_zassenhaus_with_content`] that also reports whether the
/// factorization is *complete*: `true` when every returned factor is
/// certified irreducible over ℤ, `false` when some factor may still be
/// reducible because the recombination budget was exhausted, no usable
/// prime was found, or the multiply-back verification failed and the
/// input was returned unfactored.  The product identity
/// `f = content · ∏ factorᵢ^multᵢ` holds in either case.
pub(crate) fn factor_zassenhaus_checked(f: &Poly) -> (Ratio<BigInt>, Vec<(Poly, u32)>, bool) {
    if f.is_zero() {
        return (Ratio::zero(), vec![], true);
    }
    if f.is_constant() {
        return (f.coeff(0), vec![], true);
    }

    let mut content = f.content();
    let mut prim = f.primitive_part();
    if prim.leading_coeff().is_some_and(|lc| lc.is_negative()) {
        content = -content;
        prim = -&prim;
    }

    let mut all: Vec<(Poly, u32)> = Vec::new();
    let mut complete = true;
    // The power of `x` first: it is read off the coefficients, and left in,
    // the square-free decomposition divided polynomials of the full degree
    // (`x^N + x^(N−1)`: 0.8 s at `N = 4000`, 25 s at 20,000 up to 0.58).
    let low = prim.coeffs.iter().take_while(|c| c.is_zero()).count();
    let body = match u32::try_from(low) {
        Ok(m) if m > 0 => {
            all.push((Poly::x(), m));
            Poly::from_coeffs(prim.coeffs[low..].to_vec())
        }
        _ => prim.clone(),
    };
    for (sf, mult) in super::dense::square_free_decomposition(&body) {
        let (factors, part_complete) = factor_squarefree_z_checked(&poly_to_z(&sf));
        complete &= part_complete;
        for g in factors {
            all.push((z_to_poly(&g), mult));
        }
    }

    // Verify by multiplying back; fall back to the unfactored primitive part
    // if anything went wrong (this should never happen, but the contract is
    // "never wrong").  The factor `x` is a shift of the coefficients: up to
    // 0.58 it was multiplied in once per unit of its multiplicity, each a
    // copy of the product.
    let mut check = Poly::from_int(1);
    let mut shift = 0usize;
    for (g, m) in &all {
        if g.coeffs.len() == 2 && g.coeffs[0].is_zero() && g.coeffs[1].is_one() {
            shift = shift.saturating_add(*m as usize);
            continue;
        }
        for _ in 0..*m {
            check = &check * g;
        }
    }
    let verified = prim.coeffs.len() == check.coeffs.len().saturating_add(shift)
        && prim.coeffs.iter().take(shift).all(Zero::is_zero)
        && prim.coeffs.iter().skip(shift).eq(check.coeffs.iter());
    if !verified {
        tracing::error!(
            "factor_zassenhaus: verification failed (product of factors ≠ input); returning unfactored"
        );
        let complete = prim.degree() == Some(1);
        return (content, vec![(prim, 1)], complete);
    }

    all.sort_by(|a, b| cmp_poly(&a.0, &b.0));
    (content, all, complete)
}

/// Factor a square-free primitive polynomial `f ∈ ℤ[x]` (coefficients in
/// ascending degree order) into irreducible integer factors.
///
/// Each factor is primitive with positive leading coefficient; the list is
/// sorted by degree then coefficients, and the product of the factors
/// equals `±f` (the sign is the sign of `lc(f)`).  Inputs that are not
/// square-free are still handled correctly (repeated factors simply appear
/// multiple times), though the caller should prefer a square-free
/// decomposition first for speed.
///
/// Constants (including zero) return an empty list.
///
/// # Examples
///
/// ```
/// use symplex::factor_zassenhaus::factor_squarefree_z;
/// use num_bigint::BigInt;
///
/// let b = |n: i64| BigInt::from(n);
/// // 6x⁴ − 7x³ − 8x² + 7x + 2 = (x − 1)(x + 1)(6x² − 7x − 2)
/// let f = vec![b(2), b(7), b(-8), b(-7), b(6)];
/// let factors = factor_squarefree_z(&f);
/// assert_eq!(factors, vec![
///     vec![b(-1), b(1)],
///     vec![b(1), b(1)],
///     vec![b(-2), b(-7), b(6)],
/// ]);
/// ```
#[must_use]
pub fn factor_squarefree_z(f: &[BigInt]) -> Vec<Vec<BigInt>> {
    factor_squarefree_z_checked(&GenPoly::from_coeffs(f.to_vec()))
        .0
        .into_iter()
        .map(|g| g.coeffs)
        .collect()
}

/// [`factor_squarefree_z`] on a `GenPoly<BigInt>` that also reports whether
/// every returned factor is certified irreducible (see
/// [`factor_zassenhaus_checked`]).
fn factor_squarefree_z_checked(f: &ZPoly) -> (Vec<ZPoly>, bool) {
    let Some(n) = f.degree() else {
        return (vec![], true);
    };
    if n == 0 {
        return (vec![], true);
    }
    let mut f = positive_lc(f.primitive_part());

    let mut factors: Vec<ZPoly> = Vec::new();

    // Powers of x.
    let low_zeros = f.coeffs.iter().take_while(|c| c.is_zero()).count();
    if low_zeros > 0 {
        for _ in 0..low_zeros {
            factors.push(ZPoly::x());
        }
        f.coeffs.drain(..low_zeros);
    }

    if f.degree().unwrap_or(0) == 0 {
        factors.sort_by(cmp_z);
        return (factors, true);
    }

    // Not square-free?  Decompose first (Berlekamp–Zassenhaus needs a
    // square-free image mod p) and expand multiplicities into repeats.
    let fq = z_to_poly(&f);
    if fq.is_squarefree() == Some(false) {
        let mut complete = true;
        for (part, mult) in super::dense::square_free_decomposition(&fq) {
            let (sub, sub_complete) = factor_squarefree_z_checked(&poly_to_z(&part));
            complete &= sub_complete;
            for _ in 0..mult {
                factors.extend(sub.iter().cloned());
            }
        }
        factors.sort_by(cmp_z);
        return (factors, complete);
    }

    // Cheap pre-pass: rational roots (linear factors) via the Rational Root
    // Theorem.  Capped internally, so this never dominates.
    let (remaining, linear) = super::dense::extract_rational_roots(&fq);
    for l in linear {
        factors.push(poly_to_z(&l));
    }
    let remaining = positive_lc(poly_to_z(&remaining));

    let mut complete = true;
    match remaining.degree() {
        None | Some(0) => {}
        Some(1) => factors.push(remaining),
        Some(_) => match zassenhaus_core(&remaining) {
            Some((fs, core_complete)) => {
                complete = core_complete;
                factors.extend(fs);
            }
            None => {
                tracing::warn!(
                    "factor_squarefree_z: no usable prime found; returning cofactor unfactored"
                );
                complete = false;
                factors.push(remaining);
            }
        },
    }

    factors.sort_by(cmp_z);
    (factors, complete)
}

/// Decide whether a non-constant polynomial with rational coefficients is
/// irreducible over ℚ.
///
/// Returns `None` for the zero polynomial and for constants (irreducibility
/// is undefined there), and when irreducibility cannot be certified: the
/// recombination budget of Berlekamp–Zassenhaus ran out before every
/// subset of the modular factors was excluded (before, the unsplit
/// polynomial was reported irreducible: `SD₅(x)·SD₅(x + 1)`, the product
/// of two Swinnerton-Dyer polynomials of degree 32, which splits into 32
/// quadratics modulo every prime, was `Some(true)`).  A polynomial that
/// is not primitive is judged by its primitive part, so `2x + 2` counts as
/// irreducible.
///
/// # Examples
///
/// ```
/// use symplex::factor_zassenhaus::{is_irreducible_z, Poly};
/// use num_bigint::BigInt;
/// use num_rational::Ratio;
///
/// let c = |n: i64| Ratio::from_integer(BigInt::from(n));
/// let x2_plus_1 = Poly::from_coeffs(vec![c(1), c(0), c(1)]);
/// let x2_minus_1 = Poly::from_coeffs(vec![c(-1), c(0), c(1)]);
/// assert_eq!(is_irreducible_z(&x2_plus_1), Some(true));
/// assert_eq!(is_irreducible_z(&x2_minus_1), Some(false));
/// assert_eq!(is_irreducible_z(&Poly::from_int(7)), None);
/// ```
#[must_use]
pub fn is_irreducible_z(f: &Poly) -> Option<bool> {
    if f.is_zero() || f.is_constant() {
        return None;
    }
    let (_, factors, complete) = factor_zassenhaus_checked(f);
    let single = factors.len() == 1 && factors[0].1 == 1;
    if single && !complete {
        return None;
    }
    Some(single)
}

/// Factor a polynomial over the prime field `GF(p)`.
///
/// Returns `Some((lc, factors))` where `lc` is the leading coefficient of
/// `f mod p` and `factors` lists monic irreducible polynomials (coefficients
/// in ascending degree order, each in `[0, p)`) with multiplicities, so that
/// `f ≡ lc · ∏ gᵢ^mᵢ (mod p)`.  Constants return `(c, [])`; a polynomial
/// that vanishes identically mod `p` returns `(0, [])`.
///
/// Returns `None` if `p` is not an odd prime below `2³¹`, or if some
/// coefficient of `f` has a denominator divisible by `p`.
///
/// # Examples
///
/// ```
/// use symplex::factor_zassenhaus::{factor_mod_p, Poly};
/// use num_bigint::BigInt;
/// use num_rational::Ratio;
///
/// let c = |n: i64| Ratio::from_integer(BigInt::from(n));
/// // x² + 1 ≡ (x + 2)(x + 3) (mod 5)
/// let f = Poly::from_coeffs(vec![c(1), c(0), c(1)]);
/// let (lc, factors) = factor_mod_p(&f, 5).unwrap();
/// assert_eq!(lc, 1);
/// assert_eq!(factors, vec![(vec![2, 1], 1), (vec![3, 1], 1)]);
///
/// // x² + 1 is irreducible mod 3.
/// let (_, factors) = factor_mod_p(&f, 3).unwrap();
/// assert_eq!(factors, vec![(vec![1, 0, 1], 1)]);
/// ```
#[must_use]
pub fn factor_mod_p(f: &Poly, p: u64) -> Option<ModPFactorization> {
    if !is_small_odd_prime(p) {
        return None;
    }
    let ring = Fp64::new(p);
    let pb = BigInt::from(p);
    let mut coeffs: Vec<u64> = Vec::with_capacity(f.coeffs().len());
    for c in f.coeffs() {
        let d = c.denom().mod_floor(&pb).to_u64()?;
        let d_inv = ring.inv(&d)?;
        let nmod = c.numer().mod_floor(&pb).to_u64()?;
        coeffs.push(ring.mul(&nmod, &d_inv));
    }
    let fp = FpPoly::from_coeffs(ring, coeffs);
    let Some(lc) = fp.leading_coeff().copied() else {
        return Some((0, vec![]));
    };
    if fp.degree() == Some(0) {
        return Some((lc, vec![]));
    }
    let monic = fp.monic();
    let mut out: Vec<(FpPoly, u32)> = Vec::new();
    for (g, m) in fp_squarefree_factorization(&monic) {
        for h in fp_factor_squarefree_monic(&g) {
            out.push((h, m));
        }
    }
    out.sort_by(|a, b| cmp_fp(&a.0, &b.0).then(a.1.cmp(&b.1)));
    Some((
        lc,
        out.into_iter().map(|(h, m)| (h.into_coeffs(), m)).collect(),
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// Multivariate factorization via Kronecker substitution
// ═══════════════════════════════════════════════════════════════════════════

/// Factor a multivariate polynomial over ℤ by Kronecker substitution, or
/// by evaluation and Hensel lifting when the Kronecker image is too large.
///
/// Returns `Some((content, factors))` with `f = content · ∏ gᵢ^mᵢ`, every
/// `gᵢ` a primitive integer polynomial with positive leading coefficient
/// (in the monomial order `O`), sorted for determinism.  Returns `None` if
/// both methods give up (the Hensel route bounds its evaluation points and
/// recombination subsets) or if the result could not be verified — a
/// result is never returned without being multiplied back.  Before 0.39
/// every polynomial whose Kronecker image exceeded
/// [`MAX_KRONECKER_SUBSTITUTION_DEGREE`] gave `None`.
///
/// # Algorithm
///
/// 1. Remove rational and monomial content.
/// 2. If only one variable remains, factor with [`factor_zassenhaus`].
/// 3. Otherwise substitute `xⱼ → t^{Dⱼ}` with mixed radices
///    `Dⱼ₊₁ = Dⱼ · (deg_{xⱼ} f + 1)`, which is injective on the monomials
///    of `f`, factor the univariate image, and regroup its irreducible
///    factors (with multiplicity) into subsets whose products map back to
///    genuine divisors of `f` (checked by exact multivariate division).
///    All variable orderings are tried, cheapest first.
/// 4. Beyond that degree: content and square-free decomposition in a main
///    variable, a univariate image at an integer point, Hensel lifting of
///    its factors over ℚ in the ideal of the point, and recombination of
///    the lifted factors (Musser 1975, Wang 1978; see SymPy's
///    `dmp_zz_wang`).  The same route refines a Kronecker cofactor left
///    by an exhausted regrouping budget.
///
/// # Examples
///
/// ```
/// use symplex::factor_zassenhaus::factor_multivariate;
/// use symplex::multipoly::MultiPoly;
///
/// let [x, y]: [MultiPoly; 2] = [MultiPoly::var(2, 0), MultiPoly::var(2, 1)];
/// // x³ − y³ = (x − y)(x² + xy + y²)
/// let f = x.mul(&x).mul(&x).sub(&y.mul(&y).mul(&y));
/// let (content, factors) = factor_multivariate(&f).unwrap();
/// assert!(content.is_integer());
/// assert_eq!(factors.len(), 2);
/// let mut back = MultiPoly::constant(2, content);
/// for (g, m) in &factors {
///     for _ in 0..*m { back = back.mul(g); }
/// }
/// assert_eq!(back, f);
/// ```
#[must_use]
pub fn factor_multivariate<O: MonomialOrd>(f: &MultiPoly<O>) -> Option<MultiFactorization<O>> {
    factor_multivariate_route(f, true)
}

/// Most variables for which [`factor_multivariate_many`] tries the
/// Kronecker substitution (it tries every order of the variables).
pub(crate) const MAX_KRONECKER_VARIABLES: usize = 4;

/// Largest number of terms of an input to [`factor_multivariate_many`]
/// with more than [`MAX_KRONECKER_VARIABLES`] variables.
const MAX_MANY_VARIABLE_TERMS: usize = 2_000;

/// Largest total degree of such an input.
const MAX_MANY_VARIABLE_DEGREE: u32 = 40;

/// Largest number of variables of such an input.
const MAX_MANY_VARIABLES: usize = 16;

/// [`factor_multivariate`] for any number of variables: up to
/// [`MAX_KRONECKER_VARIABLES`] variables present it is that function;
/// beyond, the Kronecker substitution (all orders of the variables) is
/// skipped and the polynomial goes to evaluation and Hensel lifting
/// directly, within a cost budget on the input (at most 2,000 terms,
/// total degree 40, 16 variables; `None` beyond, or when the lifting gives
/// up).  The result is verified by multiplying back, as there.
#[must_use]
pub(crate) fn factor_multivariate_many<O: MonomialOrd>(
    f: &MultiPoly<O>,
) -> Option<MultiFactorization<O>> {
    let present = f.variables_present().len();
    if present <= MAX_KRONECKER_VARIABLES {
        return factor_multivariate_route(f, true);
    }
    if present > MAX_MANY_VARIABLES
        || f.num_terms() > MAX_MANY_VARIABLE_TERMS
        || f.total_degree().unwrap_or(0) > MAX_MANY_VARIABLE_DEGREE
    {
        return None;
    }
    factor_multivariate_route(f, false)
}

/// The body of [`factor_multivariate`]; `kronecker`: try the Kronecker
/// substitution before Hensel lifting.
fn factor_multivariate_route<O: MonomialOrd>(
    f: &MultiPoly<O>,
    kronecker: bool,
) -> Option<MultiFactorization<O>> {
    let nv = f.num_vars();
    if f.is_zero() {
        return Some((Ratio::zero(), vec![]));
    }

    // 1. Rational content and sign.
    let mut prim = f.primitive_part_q();
    let mut content = f.leading_coeff()? / prim.leading_coeff()?;
    if prim.leading_coeff().is_some_and(|c| c.is_negative()) {
        prim = prim.neg();
        content = -content;
    }

    let mut factors: Vec<(MultiPoly<O>, u32)> = Vec::new();

    // Monomial content.
    let mono = prim.monomial_content();
    if mono.iter().any(|&e| e > 0) {
        let mut stripped = MultiPoly::zero(nv);
        for (exp, c) in prim.terms() {
            let new_exp: Vec<u32> = exp.iter().zip(&mono).map(|(e, m)| e - m).collect();
            stripped = stripped.add(&MultiPoly::monomial(c.clone(), new_exp));
        }
        for (i, &e) in mono.iter().enumerate() {
            if e > 0 {
                factors.push((MultiPoly::var(nv, i), e));
            }
        }
        prim = stripped;
    }

    let present = prim.variables_present();
    match present.len() {
        0 => {
            // Constant left over after stripping monomials.
            if let Some(c) = prim.leading_coeff() {
                content *= c;
            }
        }
        1 => {
            let v = present[0];
            let uni = multipoly_to_uni(&prim, v)?;
            let (c, fs) = factor_zassenhaus_with_content(&uni);
            content *= c;
            for (g, m) in fs {
                factors.push((uni_to_multipoly(&g, v, nv), m));
            }
        }
        _ => {
            // Kronecker substitution while its univariate image is small;
            // evaluation and Hensel lifting beyond (before, such inputs were
            // not factored at all: `factor_list` of `(x²z + 5xz + 8z − 4)·
            // (7x²y + 8yz − z − 9)²·…` was the input as one factor).
            let kron = if kronecker {
                kronecker_factor_all_orders(&prim)
            } else {
                None
            };
            let found = match kron {
                Some(found) => found,
                None => super::factor_hensel::factor_primitive(&prim)?,
            };
            for (g, k) in found {
                match factors.iter_mut().find(|(h, _)| *h == g) {
                    Some(entry) => entry.1 = entry.1.checked_add(k)?,
                    None => factors.push((g, k)),
                }
            }
        }
    }

    // Verify by multiplying back: a power for each factor, and for the
    // monomial ones (the variables of the monomial content) one addition of
    // exponents whatever the multiplicity.  Up to 0.58 the product was
    // multiplied by a factor once per unit of its multiplicity:
    // `x^N·y + x^N` (the factor `x`, `N` times) took 6.5 s at `N = 2²⁴` and
    // a quarter of an hour at `2³¹`.
    let mut back = MultiPoly::constant(nv, content.clone());
    let mut monomial = vec![0u32; nv];
    for (g, m) in &factors {
        if let Some(exp) = as_unit_monomial(g) {
            for (total, e) in monomial.iter_mut().zip(exp) {
                *total = e.checked_mul(*m).and_then(|k| total.checked_add(k))?;
            }
        } else if *m == 1 {
            back = back.try_mul(g)?;
        } else {
            back = back.try_mul(&g.try_pow(*m)?)?;
        }
    }
    let back = back.try_mul_monomial(&Ratio::one(), &monomial)?;
    if back != *f {
        tracing::error!("factor_multivariate: verification failed; returning None");
        return None;
    }

    factors.sort_by(|a, b| cmp_multipoly(&a.0, &b.0));
    Some((content, factors))
}

/// The exponents of `g` when it is a monomial with the coefficient 1 (a
/// variable, a product of powers of variables).
fn as_unit_monomial<O: MonomialOrd>(g: &MultiPoly<O>) -> Option<&[u32]> {
    if g.num_terms() != 1 {
        return None;
    }
    let (exp, c) = g.terms().next()?;
    c.is_one().then_some(exp)
}

/// Try Kronecker substitution over all orderings of the variables present
/// in `f`, cheapest (lowest univariate degree) first.
///
/// Every complete ordering gives the same image degree `Π(dᵢ + 1) − 1`, so
/// the first one is the one used.  The variables are put in order of
/// decreasing degree first (ties: the caller's order), so that the choice
/// depends on `f` more than on how the caller listed its variables: with
/// symbols listed by name (0.49), `a·e² + c·d²` took 57 ms in the order
/// `a, c, d, e` and takes 30 ms in the order `d, e, a, c`.
fn kronecker_factor_all_orders<O: MonomialOrd>(
    f: &MultiPoly<O>,
) -> Option<Vec<(MultiPoly<O>, u32)>> {
    let mut present = f.variables_present();
    present.sort_by_key(|&v| std::cmp::Reverse(f.degree_in(v)));
    let mut orders: Vec<(usize, Vec<usize>)> = Vec::new();
    for perm in permutations(&present) {
        let mut radix = 1usize;
        let mut total = 0usize;
        let mut ok = true;
        for &v in &perm {
            let d = f.degree_in(v) as usize;
            total = total.saturating_add(d.saturating_mul(radix));
            radix = radix.saturating_mul(d + 1);
            if total > MAX_KRONECKER_SUBSTITUTION_DEGREE {
                ok = false;
                break;
            }
        }
        if ok {
            orders.push((total, perm));
        }
    }
    orders.sort_by_key(|o| o.0);
    for (_, order) in orders {
        if let Some(result) = kronecker_factor_with_order(f, &order) {
            return Some(result);
        }
    }
    None
}

/// All permutations of a small slice.
fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut out = Vec::new();
    for i in 0..items.len() {
        let mut rest = items.to_vec();
        let head = rest.remove(i);
        for mut tail in permutations(&rest) {
            tail.insert(0, head);
            out.push(tail);
        }
    }
    out
}

/// Kronecker substitution with a fixed variable ordering.  `f` must be a
/// primitive integer polynomial involving at least two variables.  The
/// factors come with multiplicities; one may be listed more than once.
fn kronecker_factor_with_order<O: MonomialOrd>(
    f: &MultiPoly<O>,
    order: &[usize],
) -> Option<Vec<(MultiPoly<O>, u32)>> {
    let nv = f.num_vars();
    let mut radices = Vec::with_capacity(order.len());
    let mut radix = 1usize;
    for &v in order {
        radices.push(radix);
        radix *= f.degree_in(v) as usize + 1;
    }
    let total_slots = radix;

    // Univariate image.
    let mut coeffs = vec![Ratio::zero(); total_slots];
    for (exp, c) in f.terms() {
        let k: usize = order
            .iter()
            .zip(&radices)
            .map(|(&v, &r)| exp[v] as usize * r)
            .sum();
        coeffs[k] = c.clone();
    }
    let image = Poly::from_coeffs(coeffs);
    let (_content, ufactors) = factor_zassenhaus_with_content(&image);

    // Multiset of univariate irreducibles.
    let mut pool: Vec<Poly> = Vec::new();
    for (g, m) in ufactors {
        for _ in 0..m {
            pool.push(g.clone());
        }
    }

    let mut remaining = f.clone();
    let mut found: Vec<(MultiPoly<O>, u32)> = Vec::new();
    let mut budget = MAX_MULTIVARIATE_SUBSETS;
    let mut s = 1usize;
    'outer: while s <= pool.len() {
        let r = pool.len();
        let mut idx: Vec<usize> = (0..s).collect();
        loop {
            if budget == 0 {
                break 'outer;
            }
            budget -= 1;
            let mut prod = Poly::from_int(1);
            for &i in &idx {
                prod = &prod * &pool[i];
            }
            let cand = normalize_sign(map_back(&prod, order, &radices, nv));
            if !cand.is_zero()
                && cand.total_degree().unwrap_or(0) > 0
                && let Some(q) = remaining.div_exact(&cand)
            {
                found.push((cand, 1));
                remaining = q;
                for &i in idx.iter().rev() {
                    pool.remove(i);
                }
                continue 'outer;
            }
            if !next_combination(&mut idx, r) {
                break;
            }
        }
        s += 1;
    }

    if remaining.total_degree().unwrap_or(0) > 0 {
        // Could not be regrouped completely (budget): the cofactor may be
        // reducible, so it is factored by Hensel lifting (kept whole only
        // if that gives up too).
        let cofactor = normalize_sign(remaining.primitive_part_q());
        match super::factor_hensel::factor_primitive(&cofactor) {
            Some(parts) => found.extend(parts),
            None => found.push((cofactor, 1)),
        }
    }
    Some(found)
}

/// Inverse Kronecker map: exponent `k` of `t` becomes the mixed-radix
/// digits placed at `order[j]`.
fn map_back<O: MonomialOrd>(
    p: &Poly,
    order: &[usize],
    radices: &[usize],
    num_vars: usize,
) -> MultiPoly<O> {
    let mut out = MultiPoly::zero(num_vars);
    for (k, c) in p.coeffs().iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let mut exp = vec![0u32; num_vars];
        let mut rest = k;
        for j in (0..order.len()).rev() {
            let digit = rest / radices[j];
            rest %= radices[j];
            exp[order[j]] = digit as u32;
        }
        out = out.add(&MultiPoly::monomial(c.clone(), exp));
    }
    out
}

/// Make the leading coefficient positive.
fn normalize_sign<O: MonomialOrd>(p: MultiPoly<O>) -> MultiPoly<O> {
    if p.leading_coeff().is_some_and(|c| c.is_negative()) {
        p.neg()
    } else {
        p
    }
}

/// View a polynomial that only involves variable `v` as a univariate `Poly`;
/// `None` beyond degree
/// [`MAX_DENSE_LIST`](crate::base::cast::MAX_DENSE_LIST) (up to 0.57 the
/// vector was sized by the `u32` degree).
fn multipoly_to_uni<O: MonomialOrd>(p: &MultiPoly<O>, v: usize) -> Option<Poly> {
    let deg = crate::base::cast::bounded_len(p.degree_in(v), crate::base::cast::MAX_DENSE_LIST)?;
    let mut coeffs = vec![Ratio::zero(); deg + 1];
    for (exp, c) in p.terms() {
        coeffs[exp[v] as usize] += c;
    }
    Some(Poly::from_coeffs(coeffs))
}

/// Embed a univariate polynomial as a `MultiPoly` in variable `v`.
fn uni_to_multipoly<O: MonomialOrd>(p: &Poly, v: usize, num_vars: usize) -> MultiPoly<O> {
    let mut out = MultiPoly::zero(num_vars);
    for (k, c) in p.coeffs().iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let mut exp = vec![0u32; num_vars];
        exp[v] = k as u32;
        out = out.add(&MultiPoly::monomial(c.clone(), exp));
    }
    out
}

fn cmp_multipoly<O: MonomialOrd>(a: &MultiPoly<O>, b: &MultiPoly<O>) -> std::cmp::Ordering {
    let ta: Vec<(Vec<u32>, Ratio<BigInt>)> =
        a.terms().map(|(e, c)| (e.to_vec(), c.clone())).collect();
    let tb: Vec<(Vec<u32>, Ratio<BigInt>)> =
        b.terms().map(|(e, c)| (e.to_vec(), c.clone())).collect();
    a.total_degree()
        .cmp(&b.total_degree())
        .then_with(|| ta.len().cmp(&tb.len()))
        .then_with(|| ta.cmp(&tb))
}

// ═══════════════════════════════════════════════════════════════════════════
// Core algorithm
// ═══════════════════════════════════════════════════════════════════════════

/// Integer polynomial: dense `ℤ[x]`, ascending degree order, normalized.
type ZPoly = GenPoly<BigInt>;
/// Polynomial over `GF(p)`: the value-level ring [`PolyIn<Fp64>`], with
/// coefficients in `[0, p)`.
type FpPoly = PolyIn<Fp64>;

/// Berlekamp–Zassenhaus on a square-free primitive `f` of degree ≥ 2 with
/// positive leading coefficient and `f(0) ≠ 0`.
///
/// Returns the factors and whether each of them is certified irreducible
/// (`false` once the recombination budget is exhausted and the Kronecker
/// fallback leaves a cofactor of degree ≥ 2 unsplit); `None` if no usable
/// prime could be found.
fn zassenhaus_core(f: &ZPoly) -> Option<(Vec<ZPoly>, bool)> {
    let n = f.degree()?;
    let lc = f.coeffs[n].clone();

    // ── 1. Choose a prime ──────────────────────────────────────────────────────
    let mut degree_mask = vec![true; n + 1];
    let mut best: Option<(u64, Vec<FpPoly>)> = None;
    let mut usable = 0usize;
    let mut examined = 0usize;

    for p in odd_primes() {
        examined += 1;
        if examined > MAX_PRIMES_EXAMINED {
            break;
        }
        if (&lc % p).is_zero() {
            continue;
        }
        let fp = z_to_fp(f, p);
        if fp.degree() != Some(n) || !fp.is_squarefree() {
            continue;
        }
        let factors = fp_factor_squarefree_monic(&fp.monic());
        if factors.len() <= 1 {
            return Some((vec![f.clone()], true));
        }

        // Intersect the achievable degree set.
        let degs: Vec<usize> = factors.iter().map(|g| g.degree().unwrap_or(0)).collect();
        let achievable = subset_sums(&degs, n);
        for (m, a) in degree_mask.iter_mut().zip(achievable.iter()) {
            *m &= *a;
        }
        if degree_mask
            .iter()
            .enumerate()
            .all(|(d, &ok)| !ok || d == 0 || d == n)
        {
            tracing::debug!("factor_zassenhaus: degree analysis proves irreducibility");
            return Some((vec![f.clone()], true));
        }

        let better = match &best {
            None => true,
            Some((bp, bf)) => factors.len() < bf.len() || (factors.len() == bf.len() && p > *bp),
        };
        if better {
            best = Some((p, factors));
        }
        usable += 1;
        if usable >= PRIMES_TO_TRY {
            break;
        }
    }

    let (p, modular_factors) = best?;
    let r = modular_factors.len();
    tracing::debug!(
        prime = p,
        modular_factors = r,
        degree = n,
        "factor_zassenhaus: selected prime"
    );

    // ── 2. Lifting target from the Mignotte bound ──────────────────────
    let bound = mignotte_bound(f);
    let two_bound = &bound * 2;
    let pb = BigInt::from(p);
    let mut pk = pb.clone();
    let mut k = 1u32;
    while pk <= two_bound {
        pk *= &pb;
        k += 1;
    }

    // ── 3. Hensel lift ─────────────────────────────────────────────────
    let lifted = hensel_lift(f, p, &modular_factors, k);
    debug_assert_eq!(lifted.len(), r);

    // ── 4. Recombine ───────────────────────────────────────────────────
    // ── 4. Recombine ──────────────────────────────────────────────────────────────────
    let (mut found, remainder, complete) = recombine(f, &pk, lifted, &degree_mask);

    let mut certified = true;
    if let Some(rem) = remainder {
        if complete {
            found.push(rem);
        } else {
            tracing::warn!(
                degree = rem.degree().unwrap_or(0),
                "factor_zassenhaus: recombination budget exhausted; trying Kronecker fallback on cofactor"
            );
            let (pieces, pieces_certified) = kronecker_fallback(&rem);
            certified = pieces_certified;
            found.extend(pieces);
        }
    }

    Some((found, certified))
}

/// Fallback used when the recombination budget is exhausted: Kronecker's
/// method for factors of small degree.  Whatever cannot be split is
/// returned as a single (possibly reducible) factor; the flag is `true`
/// only when every returned piece is certified irreducible, i.e. the
/// unsplit remainder has degree at most one.
fn kronecker_fallback(f: &ZPoly) -> (Vec<ZPoly>, bool) {
    let mut remaining = z_to_poly(f);
    let mut out: Vec<ZPoly> = Vec::new();
    let mut certified = true;
    let max_trial = (remaining.degree().unwrap_or(0) / 2).min(super::MAX_KRONECKER_DEGREE);
    for trial_deg in 2..=max_trial {
        loop {
            let rem_deg = remaining.degree().unwrap_or(0);
            if rem_deg < 2 * trial_deg {
                break;
            }
            match super::dense::kronecker_find_factor(&remaining, trial_deg) {
                Some((fac, quot)) => {
                    let (sub, sub_certified) = factor_squarefree_z_checked(&poly_to_z(&fac));
                    certified &= sub_certified;
                    out.extend(sub);
                    remaining = quot;
                }
                None => break,
            }
        }
    }
    let rem_deg = remaining.degree().unwrap_or(0);
    if rem_deg >= 1 {
        out.push(positive_lc(poly_to_z(&remaining)));
    }
    if rem_deg >= 2 {
        certified = false;
    }
    (out, certified)
}

/// Mignotte-style bound `2ⁿ · ⌈‖f‖₂⌉ · |lc(f)|` on the coefficients of
/// `lc(f) · g` for any monic-scaled factor `g` of `f`.
fn mignotte_bound(f: &ZPoly) -> BigInt {
    let n = f.degree().unwrap_or(0);
    let sum_sq: BigInt = f.coeffs.iter().map(|c| c * c).sum();
    let norm = isqrt_ceil(&sum_sq);
    let lc_abs = f.coeffs[n].abs();
    (BigInt::one() << n) * norm * lc_abs
}

/// Smallest integer `s` with `s² ≥ n` (for `n ≥ 0`).
fn isqrt_ceil(n: &BigInt) -> BigInt {
    if n.is_zero() {
        return BigInt::zero();
    }
    let s = n.sqrt();
    if &s * &s < *n { s + 1 } else { s }
}

/// Bitset of achievable subset sums of `degs`, capped at `n`.
fn subset_sums(degs: &[usize], n: usize) -> Vec<bool> {
    let mut reach = vec![false; n + 1];
    reach[0] = true;
    for &d in degs {
        for s in (d..=n).rev() {
            if reach[s - d] {
                reach[s] = true;
            }
        }
    }
    reach
}

// ═══════════════════════════════════════════════════════════════════════════
// Hensel lifting (quadratic, multifactor)
// ═══════════════════════════════════════════════════════════════════════════

/// Lift `f ≡ lc(f) · ∏ gᵢ (mod p)` (with `gᵢ` monic and pairwise coprime
/// mod `p`) to a factorization modulo `p^k`.
///
/// Returns the lifted monic factors with coefficients in `[0, p^k)` — the
/// unique monic factors modulo `p^k` lifting the `gᵢ` (Hensel's lemma).
///
/// Quadratic multifactor lifting, SymPy's `dup_zz_hensel_lift`
/// (`sympy/polys/factortools.py`, BSD-3; von zur Gathen & Gerhard, *Modern
/// Computer Algebra*, Algorithms 15.10 and 15.17): the factors are split
/// into two halves, the two products are lifted together with their Bézout
/// cofactors from `m` to at most `m²` until `p^k` is reached, and each half is
/// lifted recursively (depth `⌈log₂ r⌉`).  Until 0.35 this was linear
/// lifting, one step per power of `p`: the Mignotte bound of a quartic with
/// 5,000-digit coefficients needs `3^{21000}`, and the 21,000 steps (each
/// a product of all factors at full size) took 3.8 s.
fn hensel_lift(f: &ZPoly, p: u64, factors: &[FpPoly], k: u32) -> Vec<ZPoly> {
    let pk = BigInt::from(p).pow(k);
    lift_tree(&f.coeffs, p, factors, k)
        .into_iter()
        .map(|g| GenPoly::from_coeffs(g.iter().map(|c| c.mod_floor(&pk)).collect()))
        .collect()
}

/// The multifactor lift of [`hensel_lift`] on coefficient vectors: monic
/// factors modulo `p^k` (any representatives) of `f`, which is congruent
/// to `lc(f)·∏ factors` modulo `p^j` for some `j ≥ k`.
fn lift_tree(f: &[BigInt], p: u64, factors: &[FpPoly], k: u32) -> Vec<Vec<BigInt>> {
    let pk = BigInt::from(p).pow(k);
    let Some(lc) = f.last() else {
        return Vec::new();
    };
    if factors.len() <= 1 {
        // The single monic factor: f · lc⁻¹ mod p^k.
        let inv = inverse_mod_prime_power(lc, p, k);
        return vec![f.iter().map(|c| (c * &inv).mod_floor(&pk)).collect()];
    }
    let ring = Fp64::new(p);
    let half = factors.len() / 2;
    let lc_p = residue(lc, p);
    let mut g = FpPoly::constant(ring, lc_p);
    for fi in &factors[..half] {
        g = g.mul(fi);
    }
    let mut h = factors[half].clone();
    for fi in &factors[half + 1..] {
        h = h.mul(fi);
    }
    let eg = g.extended_gcd(&h);
    let to_z =
        |a: &FpPoly| -> Vec<BigInt> { a.coeffs().iter().map(|&c| BigInt::from(c)).collect() };
    let mut lift = HenselPair {
        g: to_z(&g),
        h: to_z(&h),
        s: to_z(&eg.u),
        t: to_z(&eg.v),
    };
    // The exponents `1 = e₀ < e₁ < … = k` with `eᵢ₊₁ ≤ 2eᵢ` that end at `k`:
    // doubled from 1, as up to 0.60, the last one is up to `2k`, and the last
    // step, the largest, costs up to four times as much.
    let mut exponents: Vec<u32> = Vec::new();
    let mut e = k;
    while e > 1 {
        exponents.push(e);
        e = e.div_ceil(2);
    }
    for &e in exponents.iter().rev() {
        lift = hensel_step(&BigInt::from(p).pow(e), f, &lift, e == k);
    }
    let mut out = lift_tree(&lift.g, p, &factors[..half], k);
    out.extend(lift_tree(&lift.h, p, &factors[half..], k));
    out
}

/// `f ≡ g·h` and `s·g + t·h ≡ 1` modulo the current modulus, `h` monic,
/// `deg s < deg h`, `deg t < deg g` (coefficient vectors).
struct HenselPair {
    g: Vec<BigInt>,
    h: Vec<BigInt>,
    s: Vec<BigInt>,
    t: Vec<BigInt>,
}

/// One quadratic Hensel step (SymPy's `dup_zz_hensel_step`, von zur Gathen
/// & Gerhard Algorithm 15.10): the [`HenselPair`] relations modulo `p^d`
/// lifted to `mm = p^e`, `e ≤ 2d` (symmetric representatives).  The Bézout
/// cofactors serve the next step only: the last one leaves them.
fn hensel_step(mm: &BigInt, f: &[BigInt], lift: &HenselPair, last: bool) -> HenselPair {
    let HenselPair { g, h, s, t } = lift;
    let tr = |a: Vec<BigInt>| trunc_symmetric(a, mm);
    let e = tr(vz_sub(f, &vz_mul(g, h)));
    let (q, r) = vz_div_rem_monic(&vz_mul(s, &e), h, mm);
    let u = vz_add(&vz_mul(t, &e), &vz_mul(&q, g));
    let gg = tr(vz_add(g, &u));
    let hh = tr(vz_add(h, &r));
    if last {
        return HenselPair {
            g: gg,
            h: hh,
            s: Vec::new(),
            t: Vec::new(),
        };
    }
    let u = vz_add(&vz_mul(s, &gg), &vz_mul(t, &hh));
    let b = tr(vz_sub(&u, &[BigInt::one()]));
    let (c, d) = vz_div_rem_monic(&vz_mul(s, &b), &hh, mm);
    let u = vz_add(&vz_mul(t, &b), &vz_mul(&c, &gg));
    HenselPair {
        s: tr(vz_sub(s, &d)),
        t: tr(vz_sub(t, &u)),
        g: gg,
        h: hh,
    }
}

/// `c mod p` in `[0, p)`.
fn residue(c: &BigInt, p: u64) -> u64 {
    c.mod_floor(&BigInt::from(p)).to_u64().unwrap_or(0)
}

/// `a⁻¹ mod p^k` for `p ∤ a` (Newton's iteration `x ← x(2 − a·x)` from
/// the inverse modulo `p`, doubling the precision each step).
fn inverse_mod_prime_power(a: &BigInt, p: u64, k: u32) -> BigInt {
    let ring = Fp64::new(p);
    let mut x = BigInt::from(ring.inv(&residue(a, p)).unwrap_or(0));
    let pb = BigInt::from(p);
    let mut e = 1u32;
    while e < k {
        e = e.saturating_mul(2).min(k);
        let m = pb.pow(e);
        let two = BigInt::from(2);
        x = (&x * (two - (a * &x).mod_floor(&m))).mod_floor(&m);
    }
    x
}

/// Coefficients reduced into `(−m/2, m/2]`, trailing zeros dropped.
fn trunc_symmetric(mut a: Vec<BigInt>, m: &BigInt) -> Vec<BigInt> {
    for c in &mut a {
        let r = c.mod_floor(m);
        *c = symmetric(r, m);
    }
    vz_trim(a)
}

fn vz_trim(mut a: Vec<BigInt>) -> Vec<BigInt> {
    while a.last().is_some_and(Zero::is_zero) {
        a.pop();
    }
    a
}

fn vz_add(a: &[BigInt], b: &[BigInt]) -> Vec<BigInt> {
    vz_trim(
        (0..a.len().max(b.len()))
            .map(|i| match (a.get(i), b.get(i)) {
                (Some(x), Some(y)) => x + y,
                (Some(x), None) | (None, Some(x)) => x.clone(),
                (None, None) => BigInt::zero(),
            })
            .collect(),
    )
}

fn vz_sub(a: &[BigInt], b: &[BigInt]) -> Vec<BigInt> {
    vz_trim(
        (0..a.len().max(b.len()))
            .map(|i| match (a.get(i), b.get(i)) {
                (Some(x), Some(y)) => x - y,
                (Some(x), None) => x.clone(),
                (None, Some(y)) => -y,
                (None, None) => BigInt::zero(),
            })
            .collect(),
    )
}

fn vz_mul(a: &[BigInt], b: &[BigInt]) -> Vec<BigInt> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![BigInt::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        if x.is_zero() {
            continue;
        }
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    vz_trim(out)
}

/// `(q, r)` with `a ≡ q·h + r (mod m)`, `deg r < deg h`, for a monic `h`, in
/// symmetric representatives.  Each coefficient of the quotient is reduced
/// when it is found: divided in `ℤ[x]` and reduced at the end, as up to
/// 0.60, the coefficients grow by the size of `m` at every step, to `deg q`
/// times its bits — the factorization of `x⁶⁰⁰ + x + 1` spent more than a
/// minute in the lift of its four factors modulo 11.
fn vz_div_rem_monic(a: &[BigInt], h: &[BigInt], m: &BigInt) -> (Vec<BigInt>, Vec<BigInt>) {
    let mut r = vz_trim(a.to_vec());
    if h.is_empty() || r.len() < h.len() {
        return (Vec::new(), trunc_symmetric(r, m));
    }
    let d = h.len() - 1;
    let mut q = vec![BigInt::zero(); r.len() - d];
    while r.len() > d {
        let k = r.len() - 1;
        let Some(top) = r.pop() else {
            break;
        };
        let qk = symmetric(top.mod_floor(m), m);
        let s = k - d;
        if !qk.is_zero() {
            for (rj, hj) in r[s..].iter_mut().zip(&h[..d]) {
                *rj -= &qk * hj;
            }
        }
        q[s] = qk;
    }
    (vz_trim(q), trunc_symmetric(r, m))
}

/// The linear multifactor lift of 0.35 and before: the reference that
/// [`hensel_lift`] is checked against.
#[cfg(test)]
fn hensel_lift_linear(f: &ZPoly, p: u64, factors: &[FpPoly], k: u32) -> Vec<ZPoly> {
    let ring = Fp64::new(p);
    let n = f.degree().unwrap_or(0);
    let lc_p = f.coeffs[n]
        .mod_floor(&BigInt::from(p))
        .to_u64()
        .unwrap_or(0);
    let lc_inv = ring.inv(&lc_p).unwrap_or(0);
    let r = factors.len();

    // Bezout coefficients: sᵢ with Σ sᵢ · ∏_{j≠i} gⱼ ≡ 1 (mod p), deg sᵢ < deg gᵢ.
    let mut s_coeffs: Vec<FpPoly> = Vec::with_capacity(r);
    for i in 0..r {
        let mut others = FpPoly::one(ring);
        for (j, g) in factors.iter().enumerate() {
            if j != i {
                others = others.mul(g);
            }
        }
        let u = others.extended_gcd(&factors[i]).u;
        s_coeffs.push(u.rem(&factors[i]));
    }

    let pb = BigInt::from(p);
    let mut lifted: Vec<ZPoly> = factors
        .iter()
        .map(|g| GenPoly::from_coeffs(g.coeffs().iter().map(|&c| BigInt::from(c)).collect()))
        .collect();
    let mut modulus = pb.clone();

    for _step in 1..k {
        let next = &modulus * &pb;

        // prod = lc · ∏ gᵢ  (mod next)
        let mut prod = ZPoly::constant(f.coeffs[n].mod_floor(&next));
        for g in &lifted {
            prod = prod.mul_mod(g, &next);
        }

        // e = (f − prod) / modulus, reduced mod p.
        let mut e_p: Vec<u64> = vec![0; n.max(1)];
        let mut any = false;
        for (i, slot) in e_p.iter_mut().enumerate().take(n) {
            let fi = f.coeff(i);
            let pi = prod.coeff(i);
            let diff = (fi - pi).mod_floor(&next);
            debug_assert!((&diff % &modulus).is_zero());
            let q = diff / &modulus;
            let c = q.mod_floor(&pb).to_u64().unwrap_or(0);
            if c != 0 {
                any = true;
            }
            *slot = c;
        }
        if any {
            let e_scaled = FpPoly::from_coeffs(ring, e_p).scale(&lc_inv);
            for (i, g) in lifted.iter_mut().enumerate() {
                let delta = s_coeffs[i].mul(&e_scaled).rem(&factors[i]);
                // deg delta < deg gᵢ, so the leading coefficient (and the
                // normalization invariant) is untouched.
                for (j, &d) in delta.coeffs().iter().enumerate() {
                    if d != 0 {
                        g.coeffs[j] += &modulus * BigInt::from(d);
                    }
                }
            }
        }
        modulus = next;
    }

    lifted
}

// ═══════════════════════════════════════════════════════════════════════════
// Recombination
// ═══════════════════════════════════════════════════════════════════════════

/// Try subsets of the lifted factors to find true factors of `f`.
///
/// Returns `(found_factors, remaining_cofactor, complete)`.  When `complete`
/// is `true` the remaining cofactor (if any) is irreducible; otherwise the
/// search budget was exhausted and it may still be reducible.
fn recombine(
    f: &ZPoly,
    pk: &BigInt,
    mut g: Vec<ZPoly>,
    degree_mask: &[bool],
) -> (Vec<ZPoly>, Option<ZPoly>, bool) {
    let mut f_cur = f.clone();
    let mut found: Vec<ZPoly> = Vec::new();
    let mut budget = MAX_RECOMBINATION_SUBSETS;
    let words = pk.bits().div_ceil(64);
    let mut work = 0u64;
    let mut s = 1usize;

    'outer: while 2 * s <= g.len() {
        let r = g.len();
        let n_cur = f_cur.degree().unwrap_or(0);
        let lc_cur = f_cur.coeffs[n_cur].clone();
        let lc_f0 = &lc_cur * &f_cur.coeffs[0];
        let norm = isqrt_ceil(&f_cur.coeffs.iter().map(|c| c * c).sum());
        let degs: Vec<usize> = g.iter().map(|gi| gi.degree().unwrap_or(0)).collect();

        let mut idx: Vec<usize> = (0..s).collect();
        loop {
            if budget == 0 {
                break 'outer;
            }
            budget -= 1;

            let deg_sum: usize = idx.iter().map(|&i| degs[i]).sum();
            let degree_ok = deg_sum <= n_cur && degree_mask.get(deg_sum).copied().unwrap_or(false);

            if degree_ok {
                // Constant-term filter.
                let mut c = lc_cur.mod_floor(pk);
                for &i in &idx {
                    c = (&c * &g[i].coeffs[0]).mod_floor(pk);
                }
                let c = symmetric(c, pk);
                if !c.is_zero() && (&lc_f0 % &c).is_zero() {
                    // Full candidate.
                    let products = (deg_sum as u64).saturating_mul(n_cur as u64);
                    work = work.saturating_add(products.saturating_mul(words));
                    if work > MAX_RECOMBINATION_WORK {
                        break 'outer;
                    }
                    let mut cand = ZPoly::constant(lc_cur.mod_floor(pk));
                    for &i in &idx {
                        cand = cand.mul_mod(&g[i], pk);
                    }
                    for coeff in &mut cand.coeffs {
                        *coeff = symmetric(std::mem::take(coeff), pk);
                    }
                    cand.normalize();
                    let cand = cand.primitive_part();
                    // A factor of degree `d` has coefficients of at most
                    // `2^d·‖f‖₂` (Mignotte); those of a wrong candidate have
                    // the size of the modulus, and its trial division would
                    // let the quotient grow by that size at each step.
                    let bound = &norm << deg_sum;
                    if cand.coeffs.iter().all(|c| c.abs() <= bound)
                        && cand.degree().is_some_and(|d| d >= 1)
                        && let Some(quot) = f_cur.div_exact(&cand)
                    {
                        found.push(cand);
                        f_cur = quot;
                        for &i in idx.iter().rev() {
                            g.remove(i);
                        }
                        continue 'outer;
                    }
                }
            }

            if !next_combination(&mut idx, r) {
                break;
            }
        }
        s += 1;
    }

    let complete = 2 * s > g.len() || g.is_empty();
    let remainder = if f_cur.degree().is_some_and(|d| d >= 1) {
        Some(positive_lc(f_cur.primitive_part()))
    } else {
        None
    };
    (found, remainder, complete)
}

/// Advance `idx` to the next `k`-combination of `0..n` in lexicographic
/// order.  Returns `false` when exhausted.
fn next_combination(idx: &mut [usize], n: usize) -> bool {
    let k = idx.len();
    if k == 0 {
        return false;
    }
    let mut i = k;
    while i > 0 {
        i -= 1;
        if idx[i] < n - k + i {
            idx[i] += 1;
            for j in i + 1..k {
                idx[j] = idx[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// Symmetric residue of `x ∈ [0, m)` in `(−m/2, m/2]`.
fn symmetric(x: BigInt, m: &BigInt) -> BigInt {
    if &x * 2 > *m { x - m } else { x }
}

// ═══════════════════════════════════════════════════════════════════════════
// ℤ[x] ↔ ℚ[x] ↔ GF(p)[x] conversions and orderings
// ═══════════════════════════════════════════════════════════════════════════

/// `f` or `−f`, whichever has a positive leading coefficient.
fn positive_lc(f: ZPoly) -> ZPoly {
    if f.leading_coeff().is_some_and(|lc| lc.is_negative()) {
        f.neg()
    } else {
        f
    }
}

fn z_to_fp(f: &ZPoly, p: u64) -> FpPoly {
    let pb = BigInt::from(p);
    FpPoly::from_coeffs(
        Fp64::new(p),
        f.coeffs
            .iter()
            .map(|c| c.mod_floor(&pb).to_u64().unwrap_or(0))
            .collect(),
    )
}

fn poly_to_z(p: &Poly) -> ZPoly {
    // Callers pass polynomials that are already primitive integer
    // polynomials; clear any stray denominators defensively.
    let mut denom = BigInt::one();
    for c in p.coeffs() {
        denom = denom.lcm(c.denom());
    }
    GenPoly::from_coeffs(
        p.coeffs()
            .iter()
            .map(|c| c.numer() * (&denom / c.denom()))
            .collect(),
    )
}

fn z_to_poly(f: &ZPoly) -> Poly {
    Poly::from_coeffs(f.coeffs.iter().cloned().map(Ratio::from_integer).collect())
}

/// Degree, then coefficients lexicographically (ascending order).
fn cmp_z(a: &ZPoly, b: &ZPoly) -> std::cmp::Ordering {
    a.coeffs
        .len()
        .cmp(&b.coeffs.len())
        .then_with(|| a.coeffs.cmp(&b.coeffs))
}

fn cmp_poly(a: &Poly, b: &Poly) -> std::cmp::Ordering {
    a.coeffs()
        .len()
        .cmp(&b.coeffs().len())
        .then_with(|| a.coeffs().cmp(b.coeffs()))
}

fn cmp_fp(a: &FpPoly, b: &FpPoly) -> std::cmp::Ordering {
    a.coeffs()
        .len()
        .cmp(&b.coeffs().len())
        .then_with(|| a.coeffs().cmp(b.coeffs()))
}

// ═══════════════════════════════════════════════════════════════════════════
// Primes
// ═══════════════════════════════════════════════════════════════════════════

/// Deterministic primality test for odd `p < 2³¹` by trial division.
fn is_small_odd_prime(p: u64) -> bool {
    if !(3..MAX_PRIME).contains(&p) || p.is_multiple_of(2) {
        return false;
    }
    let mut d = 3u64;
    while d * d <= p {
        if p.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Iterator over odd primes `3, 5, 7, 11, …` (below [`MAX_PRIME`]).
fn odd_primes() -> impl Iterator<Item = u64> {
    (3u64..MAX_PRIME)
        .step_by(2)
        .filter(|&p| is_small_odd_prime(p))
}

/// The deterministic generator for Cantor–Zassenhaus splitting: which
/// split is found first depends on its stream, so it is the shared,
/// pinned xorshift64*.
use crate::base::rng::XorShift64Star as XorShift;

// ═══════════════════════════════════════════════════════════════════════════
// Factoring over GF(p): square-free, distinct-degree, equal-degree
// ═══════════════════════════════════════════════════════════════════════════
//
// The ring arithmetic (`add`, `mul`, `div_rem`, `gcd`, `extended_gcd`,
// `derivative`, `is_squarefree`, `powmod`, `pth_root`) is `PolyIn<Fp64>`
// in `poly::modpoly`; only the factoring algorithms live here.

/// Square-free factorization of a monic polynomial over `GF(p)`.
///
/// Returns `[(g₁, m₁), …]` with `a = ∏ gᵢ^mᵢ`, each `gᵢ` monic square-free
/// and pairwise coprime.  Recursion depth is bounded by `log_p(deg a)`.
fn fp_squarefree_factorization(a: &FpPoly) -> Vec<(FpPoly, u32)> {
    let p = a.modulus();
    let mut result: Vec<(FpPoly, u32)> = Vec::new();
    let Some(d) = a.degree() else {
        return result;
    };
    if d == 0 {
        return result;
    }

    let da = a.derivative();
    if da.is_zero() {
        // a = b(x^p) = b(x)^p.
        for (g, m) in fp_squarefree_factorization(&a.pth_root()) {
            result.push((g, m * (p as u32)));
        }
        return result;
    }

    let mut c = a.gcd(&da);
    let mut w = a.div(&c);
    let mut i = 1u32;
    while w.degree().unwrap_or(0) > 0 {
        let y = w.gcd(&c);
        let z = w.div(&y);
        if z.degree().unwrap_or(0) > 0 {
            result.push((z.monic(), i));
        }
        i += 1;
        w = y;
        c = c.div(&w);
    }
    if c.degree().unwrap_or(0) > 0 {
        for (g, m) in fp_squarefree_factorization(&c.pth_root()) {
            result.push((g, m * (p as u32)));
        }
    }
    result
}

/// Factor a monic square-free polynomial over `GF(p)` into monic
/// irreducibles (Cantor–Zassenhaus).  Sorted by degree, then coefficients.
fn fp_factor_squarefree_monic(a: &FpPoly) -> Vec<FpPoly> {
    let mut out: Vec<FpPoly> = Vec::new();
    let Some(d) = a.degree() else {
        return out;
    };
    if d == 0 {
        return out;
    }
    let mut rng = XorShift::new(a.modulus() ^ ((d as u64) << 32));
    for (g, deg) in fp_distinct_degree(a) {
        fp_equal_degree(&g, deg, &mut rng, &mut out);
    }
    out.sort_by(cmp_fp);
    out
}

/// Arithmetic modulo a monic `f` of degree `n ≥ 1` over `GF(p)` for a small
/// `p`: sums of products are collected in 64 bits and reduced once, where
/// [`FpPoly`] reduces every product (some six times as slow; the powers
/// modulo `f` are nearly all of the time of a factorization of high degree).
struct SmallModulus<'a> {
    p: u64,
    /// `⌊(2⁶⁴ − 1)/p⌋`.
    inverse: u64,
    f: &'a [u64],
}

impl<'a> SmallModulus<'a> {
    /// `None` when `f` is not monic of positive degree, or `2(n + 1)·p²` is
    /// beyond 64 bits.
    fn new(f: &'a FpPoly) -> Option<Self> {
        let p = f.modulus();
        let f = f.coeffs();
        let terms = u64::try_from(f.len()).ok()?;
        let fits = p
            .checked_mul(p)
            .and_then(|s| s.checked_mul(terms))
            .and_then(|s| s.checked_mul(2))
            .is_some();
        (fits && f.len() >= 2 && f.last() == Some(&1)).then_some(SmallModulus {
            p,
            inverse: u64::MAX / p,
            f,
        })
    }

    /// `x mod p`: the estimated quotient is at most 1 too small.
    #[inline]
    fn reduce(&self, x: u64) -> u64 {
        let q = ((u128::from(x) * u128::from(self.inverse)) >> 64) as u64;
        let r = x - q * self.p;
        if r >= self.p { r - self.p } else { r }
    }

    /// `a·b mod f` for reduced `a`, `b` of degree below `n` (coefficients
    /// ascending, trailing zeros allowed).
    fn mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let n = self.f.len() - 1;
        let mut out = vec![0u64; (a.len() + b.len()).max(n + 1) - 1];
        // At most `n` products below `p²` meet in a coefficient …
        for (i, &x) in a.iter().enumerate() {
            if x != 0 {
                for (o, &y) in out[i..].iter_mut().zip(b) {
                    *o += x * y;
                }
            }
        }
        // … and at most `n` more here.
        for k in (n..out.len()).rev() {
            let c = self.reduce(out[k]);
            if c != 0 {
                let c = self.p - c;
                for (o, &y) in out[k - n..k].iter_mut().zip(self.f) {
                    *o += c * y;
                }
            }
        }
        out.truncate(n);
        for o in &mut out {
            *o = self.reduce(*o);
        }
        out
    }

    /// `a^exp mod f`.
    fn pow(&self, a: &FpPoly, exp: &BigUint) -> FpPoly {
        let ring = *a.ring();
        let base = a.rem(&FpPoly::from_coeffs(ring, self.f.to_vec()));
        let base = base.coeffs();
        let mut result = vec![1u64];
        for bit in (0..exp.bits()).rev() {
            result = self.mul(&result, &result);
            if exp.bit(bit) {
                result = self.mul(&result, base);
            }
        }
        FpPoly::from_coeffs(ring, result)
    }
}

/// `a^exp mod f`, by [`SmallModulus`] where it applies.
fn fp_powmod(a: &FpPoly, exp: &BigUint, f: &FpPoly) -> FpPoly {
    match SmallModulus::new(f) {
        Some(m) => m.pow(a, exp),
        None => a.powmod_big(exp, f),
    }
}

/// Distinct-degree factorization: returns `[(g, d)]` where every irreducible
/// factor of `g` has degree exactly `d`.
fn fp_distinct_degree(a: &FpPoly) -> Vec<(FpPoly, usize)> {
    let frobenius = BigUint::from(a.modulus());
    let mut result = Vec::new();
    let mut f = a.clone();
    let x = FpPoly::x(*a.ring());
    let mut h = x.clone();
    let mut i = 1usize;
    while f.degree().unwrap_or(0) >= 2 * i {
        h = fp_powmod(&h, &frobenius, &f);
        let g = h.sub(&x).gcd(&f);
        if g.degree().unwrap_or(0) > 0 {
            f = f.div(&g);
            h = h.rem(&f);
            result.push((g, i));
        }
        i += 1;
    }
    if let Some(d) = f.degree()
        && d > 0
    {
        result.push((f, d));
    }
    result
}

/// Equal-degree splitting (Cantor–Zassenhaus) of a monic `g` all of whose
/// irreducible factors have degree `d`.  Appends the factors to `out`.
fn fp_equal_degree(g: &FpPoly, d: usize, rng: &mut XorShift, out: &mut Vec<FpPoly>) {
    let ring = *g.ring();
    let p = ring.modulus();
    // Explicit work stack instead of recursion.
    let mut stack: Vec<FpPoly> = vec![g.clone()];
    // (p^d − 1) / 2
    let exp = (BigUint::from(p).pow(d as u32) - BigUint::one()) / BigUint::from(2u32);
    let one = FpPoly::one(ring);

    while let Some(cur) = stack.pop() {
        let deg = cur.degree().unwrap_or(0);
        if deg == 0 {
            continue;
        }
        if deg == d {
            out.push(cur.monic());
            continue;
        }
        // Try random splitting polynomials until a proper divisor appears.
        let mut split: Option<FpPoly> = None;
        for _attempt in 0..256 {
            let a = FpPoly::from_coeffs(ring, (0..deg).map(|_| rng.next_u64() % p).collect());
            if a.degree().unwrap_or(0) == 0 {
                continue;
            }
            let g1 = a.gcd(&cur);
            let dg1 = g1.degree().unwrap_or(0);
            if dg1 > 0 && dg1 < deg {
                split = Some(g1);
                break;
            }
            let b = fp_powmod(&a, &exp, &cur);
            let h = b.sub(&one).gcd(&cur);
            let dh = h.degree().unwrap_or(0);
            if dh > 0 && dh < deg {
                split = Some(h);
                break;
            }
        }
        match split {
            Some(h) => {
                let q = cur.div(&h);
                stack.push(h);
                stack.push(q);
            }
            None => {
                // Astronomically unlikely (each attempt succeeds with
                // probability ≥ 1/2); keep the block unsplit rather than loop.
                tracing::error!("factor_mod_p: equal-degree splitting failed to split a block");
                out.push(cur.monic());
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn zp(c: &[i64]) -> ZPoly {
        GenPoly::from_coeffs(c.iter().map(|&x| BigInt::from(x)).collect())
    }

    fn qp(c: &[i64]) -> Poly {
        Poly::from_coeffs(
            c.iter()
                .map(|&x| Ratio::from_integer(BigInt::from(x)))
                .collect(),
        )
    }

    fn fp(p: u64, c: &[u64]) -> FpPoly {
        FpPoly::over_prime(p, c.to_vec())
    }

    fn z_mul(a: &ZPoly, b: &ZPoly) -> ZPoly {
        a.mul(b)
    }

    fn product(fs: &[ZPoly]) -> ZPoly {
        let mut acc = ZPoly::one();
        for f in fs {
            acc = z_mul(&acc, f);
        }
        acc
    }

    /// `x^n − 1`
    fn xn_minus_1(n: usize) -> ZPoly {
        let mut v = vec![BigInt::zero(); n + 1];
        v[0] = BigInt::from(-1);
        v[n] = BigInt::one();
        GenPoly::from_coeffs(v)
    }

    // ── GF(p) factoring ─────────────────────────────────────────────────

    #[test]
    fn fp_factor_x4_minus_1_mod_5_splits_fully() {
        let f = fp(5, &[4, 0, 0, 0, 1]); // x^4 − 1 ≡ x^4 + 4
        let fs = fp_factor_squarefree_monic(&f);
        assert_eq!(fs.len(), 4);
        for g in &fs {
            assert_eq!(g.degree(), Some(1));
        }
        // sympy: gf_factor([1,0,0,0,4], 5, ZZ) → (x+1)(x+2)(x+3)(x+4)
        let coeffs: Vec<Vec<u64>> = fs.iter().map(|g| g.coeffs().to_vec()).collect();
        assert_eq!(coeffs, vec![vec![1, 1], vec![2, 1], vec![3, 1], vec![4, 1]]);
    }

    #[test]
    fn fp_factor_matches_sympy_gf_factor() {
        // sympy: gf_factor(x^8 + x^4 + 1, 7) → (x+2)(x+3)(x+4)(x+5)(x²+2)(x²+4)
        let fs = fp_factor_squarefree_monic(&fp(7, &[1, 0, 0, 0, 1, 0, 0, 0, 1]));
        let coeffs: Vec<Vec<u64>> = fs.iter().map(|g| g.coeffs().to_vec()).collect();
        assert_eq!(
            coeffs,
            vec![
                vec![2, 1],
                vec![3, 1],
                vec![4, 1],
                vec![5, 1],
                vec![2, 0, 1],
                vec![4, 0, 1]
            ]
        );
        // sympy: gf_factor(x^6 - 1, 13) → (x+1)(x+3)(x+4)(x+9)(x+10)(x+12)
        let fs = fp_factor_squarefree_monic(&fp(13, &[12, 0, 0, 0, 0, 0, 1]));
        let coeffs: Vec<Vec<u64>> = fs.iter().map(|g| g.coeffs().to_vec()).collect();
        assert_eq!(
            coeffs,
            vec![
                vec![1, 1],
                vec![3, 1],
                vec![4, 1],
                vec![9, 1],
                vec![10, 1],
                vec![12, 1]
            ]
        );
    }

    #[test]
    fn fp_squarefree_factorization_with_pth_power() {
        // (x+1)^3 (x+2) mod 3: (x+1)^3 = x^3 + 1 (mod 3).  Times (x+2): x^4 + 2x^3 + x + 2
        let f = fp(3, &[2, 1, 0, 2, 1]);
        let sqf = fp_squarefree_factorization(&f);
        // Reconstruct.
        let mut acc = FpPoly::one(*f.ring());
        for (g, m) in &sqf {
            for _ in 0..*m {
                acc = acc.mul(g);
            }
        }
        assert_eq!(acc, f);
        assert!(sqf.iter().any(|(_, m)| *m == 3));
    }

    #[test]
    fn factor_mod_p_public_api() {
        let f = qp(&[1, 0, 1]);
        let (lc, fs) = factor_mod_p(&f, 5).unwrap();
        assert_eq!(lc, 1);
        assert_eq!(fs, vec![(vec![2, 1], 1), (vec![3, 1], 1)]);
        assert!(factor_mod_p(&f, 4).is_none());
        assert!(factor_mod_p(&f, 2).is_none());
        // Denominator divisible by p → None.
        let half = Poly::from_coeffs(vec![
            Ratio::new(BigInt::from(1), BigInt::from(5)),
            Ratio::one(),
        ]);
        assert!(factor_mod_p(&half, 5).is_none());
        assert!(factor_mod_p(&half, 7).is_some());
    }

    #[test]
    fn factor_mod_p_with_multiplicity() {
        // (x+1)^2 (x+2) = x^3 + 4x^2 + 5x + 2 mod 7
        let f = qp(&[2, 5, 4, 1]);
        let (_, fs) = factor_mod_p(&f, 7).unwrap();
        assert_eq!(fs, vec![(vec![1, 1], 2), (vec![2, 1], 1)]);
    }

    // ── ℤ[x] helpers ────────────────────────────────────────────────────

    #[test]
    fn z_div_exact_works_and_rejects() {
        let f = z_mul(&zp(&[1, 1]), &zp(&[-2, 3]));
        assert_eq!(f.div_exact(&zp(&[1, 1])), Some(zp(&[-2, 3])));
        assert_eq!(f.div_exact(&zp(&[-2, 3])), Some(zp(&[1, 1])));
        assert_eq!(f.div_exact(&zp(&[1, 2])), None);
        assert_eq!(f.div_exact(&zp(&[5, 1])), None);
    }

    #[test]
    fn positive_lc_flips_only_negative() {
        assert_eq!(positive_lc(zp(&[1, 0, -1])), zp(&[-1, 0, 1]));
        assert_eq!(positive_lc(zp(&[-1, 0, 1])), zp(&[-1, 0, 1]));
        assert_eq!(positive_lc(ZPoly::zero()), ZPoly::zero());
    }

    #[test]
    fn next_combination_enumerates_all() {
        let mut idx = vec![0, 1];
        let mut count = 1;
        while next_combination(&mut idx, 5) {
            count += 1;
        }
        assert_eq!(count, 10);
    }

    // ── Hensel lifting ──────────────────────────────────────────────

    #[test]
    fn hensel_lift_reconstructs_mod_pk() {
        // f = (x − 1)(x + 2)(2x + 3) = 2x^3 + 5x^2 − 4x − 6 ... compute
        let f = product(&[zp(&[-1, 1]), zp(&[2, 1]), zp(&[3, 2])]);
        let p = 7;
        let fp = z_to_fp(&f, p).monic();
        let factors = fp_factor_squarefree_monic(&fp);
        assert_eq!(factors.len(), 3);
        let k = 6;
        let lifted = hensel_lift(&f, p, &factors, k);
        let pk = BigInt::from(p).pow(k);
        let n = f.degree().unwrap();
        let mut prod = ZPoly::constant(f.coeffs()[n].mod_floor(&pk));
        for g in &lifted {
            prod = prod.mul_mod(g, &pk);
        }
        let f_mod = GenPoly::from_coeffs(f.coeffs().iter().map(|c| c.mod_floor(&pk)).collect());
        assert_eq!(prod, f_mod);
        assert_eq!(lifted, hensel_lift_linear(&f, p, &factors, k));
    }

    #[test]
    fn quadratic_hensel_lift_matches_linear() {
        // Products of 2..6 factors with mixed degrees and a non-trivial
        // leading coefficient, lifted to various powers (odd k included):
        // the monic lifts are unique, so both methods agree exactly.
        let pool = [
            zp(&[-1, 1]),
            zp(&[2, 1]),
            zp(&[3, 2]),
            zp(&[1, 0, 1]),
            zp(&[-5, 3, 0, 7]),
            zp(&[11, -4, 1]),
        ];
        for r in 2..=pool.len() {
            let f = product(&pool[..r]);
            let n = f.degree().unwrap();
            for p in [5u64, 13, 101, 65_537] {
                if (&f.coeffs()[n] % p).is_zero() {
                    continue;
                }
                let fp = z_to_fp(&f, p);
                if fp.degree() != Some(n) || !fp.is_squarefree() {
                    continue;
                }
                let factors = fp_factor_squarefree_monic(&fp.monic());
                for k in [1u32, 2, 3, 5, 8, 13, 40] {
                    assert_eq!(
                        hensel_lift(&f, p, &factors, k),
                        hensel_lift_linear(&f, p, &factors, k),
                        "r = {r}, p = {p}, k = {k}"
                    );
                }
            }
        }
    }

    // ── Full factorization ──────────────────────────────────────────

    /// `factor_squarefree_z` on a `GenPoly<BigInt>`, factors as polynomials.
    fn factor_z(f: &ZPoly) -> Vec<ZPoly> {
        factor_squarefree_z(f.coeffs())
            .into_iter()
            .map(GenPoly::from_coeffs)
            .collect()
    }

    fn check_factorization(f: &ZPoly, expected_degrees: &[usize]) -> Vec<ZPoly> {
        let fs = factor_z(f);
        let mut degs: Vec<usize> = fs.iter().map(|g| g.degree().unwrap()).collect();
        degs.sort_unstable();
        let mut exp = expected_degrees.to_vec();
        exp.sort_unstable();
        assert_eq!(degs, exp, "degrees for {f:?}: got {fs:?}");
        let back = product(&fs);
        let f_pos = positive_lc(f.clone());
        assert_eq!(back, f_pos, "product of factors must equal input");
        fs
    }

    #[test]
    fn factor_x2_minus_1() {
        check_factorization(&zp(&[-1, 0, 1]), &[1, 1]);
    }

    #[test]
    fn factor_x2_plus_1_irreducible() {
        check_factorization(&zp(&[1, 0, 1]), &[2]);
    }

    #[test]
    fn factor_x4_plus_1_irreducible() {
        // x^4 + 1 is reducible mod every prime but irreducible over ℤ.
        check_factorization(&zp(&[1, 0, 0, 0, 1]), &[4]);
    }

    #[test]
    fn factor_x4_plus_4_sophie_germain() {
        let fs = check_factorization(&zp(&[4, 0, 0, 0, 1]), &[2, 2]);
        assert!(fs.contains(&zp(&[2, -2, 1])));
        assert!(fs.contains(&zp(&[2, 2, 1])));
    }

    #[test]
    fn factor_6x4_minus_7x3_minus_8x2_plus_7x_plus_2() {
        // 6x^4 − 7x^3 − 8x^2 + 7x + 2 = (x − 1)(x + 1)(6x² − 7x − 2)
        let f = zp(&[2, 7, -8, -7, 6]);
        let fs = factor_z(&f);
        assert_eq!(product(&fs), f);
        assert_eq!(fs, vec![zp(&[-1, 1]), zp(&[1, 1]), zp(&[-2, -7, 6])]);
    }

    #[test]
    fn factor_x8_plus_x4_plus_1() {
        // = (x^2+x+1)(x^2−x+1)(x^4−x^2+1)
        check_factorization(&zp(&[1, 0, 0, 0, 1, 0, 0, 0, 1]), &[2, 2, 4]);
    }

    #[test]
    fn factor_x12_minus_1() {
        // Φ1 Φ2 Φ3 Φ4 Φ6 Φ12 → degrees 1,1,2,2,2,4
        check_factorization(&xn_minus_1(12), &[1, 1, 2, 2, 2, 4]);
    }

    #[test]
    fn factor_x_n_minus_1_for_n_up_to_30() {
        for n in 2..=30usize {
            let fs = factor_z(&xn_minus_1(n));
            assert_eq!(product(&fs), xn_minus_1(n), "x^{n} - 1");
            // Number of factors = number of divisors of n.
            let divisors = (1..=n).filter(|d| n % d == 0).count();
            assert_eq!(fs.len(), divisors, "x^{n} - 1 should have τ(n) factors");
        }
    }

    #[test]
    fn factor_x60_minus_1() {
        let n = 60;
        let fs = factor_z(&xn_minus_1(n));
        assert_eq!(product(&fs), xn_minus_1(n));
        assert_eq!(fs.len(), 12); // τ(60) = 12
    }

    #[test]
    fn factor_x105_minus_1() {
        let n = 105;
        let (fs, elapsed) = crate::base::perf_assert::cpu_time(|| factor_z(&xn_minus_1(n)));
        assert_eq!(product(&fs), xn_minus_1(n));
        assert_eq!(fs.len(), 8); // τ(105) = 8
        // Φ_105 has degree 48 and is famous for having a coefficient −2.
        let phi105 = fs.iter().find(|g| g.degree() == Some(48)).unwrap();
        assert!(phi105.coeffs().iter().any(|c| *c == BigInt::from(-2)));
        eprintln!("x^105 - 1 factored in {elapsed:?}");
    }

    #[test]
    fn factor_swinnerton_dyer_degree_8_irreducible() {
        // ∏ (x ± √2 ± √3 ± √5) = x^8 − 40x^6 + 352x^4 − 960x^2 + 576
        let f = zp(&[576, 0, -960, 0, 352, 0, -40, 0, 1]);
        check_factorization(&f, &[8]);
    }

    #[test]
    fn factor_swinnerton_dyer_degree_4_irreducible() {
        // ∏ (x ± √2 ± √3) = x^4 − 10x^2 + 1
        check_factorization(&zp(&[1, 0, -10, 0, 1]), &[4]);
    }

    #[test]
    fn factor_random_products_of_irreducibles() {
        // Products of 3–4 irreducibles of degree 2–5 with non-unit leading coefficients.
        let irreducibles: Vec<ZPoly> = vec![
            zp(&[1, 0, 1]),            // x^2 + 1
            zp(&[3, 1, 2]),            // 2x^2 + x + 3
            zp(&[-2, 0, 1]),           // x^2 − 2
            zp(&[1, 1, 0, 1]),         // x^3 + x + 1
            zp(&[-3, 0, 0, 2]),        // 2x^3 − 3
            zp(&[1, 0, 0, 0, 1]),      // x^4 + 1
            zp(&[2, -1, 0, 1, 3]),     // 3x^4 + x^3 − x + 2
            zp(&[-1, -1, 0, 0, 0, 1]), // x^5 − x − 1
            zp(&[7, 0, 0, 1, 0, 5]),   // 5x^5 + x^3 + 7
        ];
        let combos: [&[usize]; 5] = [
            &[0, 1, 3],
            &[2, 4, 5],
            &[1, 3, 6, 7],
            &[0, 2, 5, 8],
            &[3, 4, 6, 8],
        ];
        for combo in combos {
            let parts: Vec<ZPoly> = combo.iter().map(|&i| irreducibles[i].clone()).collect();
            let f = product(&parts);
            let fs = factor_z(&f);
            assert_eq!(fs.len(), combo.len(), "combo {combo:?}: got {fs:?}");
            assert_eq!(product(&fs), f);
            for part in &parts {
                assert!(fs.contains(part), "missing factor {part:?} in {fs:?}");
            }
        }
    }

    #[test]
    fn factor_with_x_factor_and_content_via_poly_api() {
        // 4x^3 − 4x = 4·x·(x−1)(x+1)
        let f = qp(&[0, -4, 0, 4]);
        let (content, fs) = factor_zassenhaus_with_content(&f);
        assert_eq!(content, Ratio::from_integer(BigInt::from(4)));
        assert_eq!(fs.len(), 3);
        assert!(fs.iter().all(|(_, m)| *m == 1));
    }

    #[test]
    fn factor_repeated_factors_multiplicities() {
        // (x+1)^3 (x^2+1)^2
        let f =
            &(&(&qp(&[1, 1]) * &qp(&[1, 1])) * &qp(&[1, 1])) * &(&qp(&[1, 0, 1]) * &qp(&[1, 0, 1]));
        let fs = factor_zassenhaus(&f);
        assert_eq!(fs, vec![(qp(&[1, 1]), 3), (qp(&[1, 0, 1]), 2)]);
    }

    #[test]
    fn factor_rational_coefficients() {
        // (1/2)x^2 − 1/2 = (1/2)(x−1)(x+1)
        let half = Ratio::new(BigInt::from(1), BigInt::from(2));
        let f = Poly::from_coeffs(vec![-half.clone(), Ratio::zero(), half.clone()]);
        let (content, fs) = factor_zassenhaus_with_content(&f);
        assert_eq!(content, half);
        assert_eq!(fs.len(), 2);
    }

    #[test]
    fn irreducibility_predicate() {
        assert_eq!(is_irreducible_z(&qp(&[1, 0, 1])), Some(true));
        assert_eq!(is_irreducible_z(&qp(&[-1, 0, 1])), Some(false));
        assert_eq!(is_irreducible_z(&qp(&[1, 2, 1])), Some(false));
        assert_eq!(is_irreducible_z(&qp(&[2, 2])), Some(true));
        assert_eq!(is_irreducible_z(&qp(&[5])), None);
        assert_eq!(is_irreducible_z(&Poly::zero()), None);
    }

    #[test]
    fn factor_large_coefficients() {
        // (10^12 x + 1)(x − 10^12)
        let big = BigInt::from(1_000_000_000_000i64);
        let a = GenPoly::from_coeffs(vec![BigInt::one(), big.clone()]);
        let b = GenPoly::from_coeffs(vec![-big.clone(), BigInt::one()]);
        let f = z_mul(&a, &b);
        let fs = factor_z(&f);
        assert_eq!(fs.len(), 2);
        assert_eq!(product(&fs), f);
    }

    #[test]
    fn factor_squarefree_z_handles_repeated_factors() {
        // (x + 1)^2 (x^2 + 1) passed directly to the "square-free" entry point.
        let f = product(&[zp(&[1, 1]), zp(&[1, 1]), zp(&[1, 0, 1])]);
        let fs = factor_z(&f);
        assert_eq!(fs, vec![zp(&[1, 1]), zp(&[1, 1]), zp(&[1, 0, 1])]);
        assert_eq!(product(&fs), f);
    }

    #[test]
    fn factor_negative_leading_coefficient() {
        // −(x^2 − 1) → factors have positive lc
        let fs = factor_z(&zp(&[1, 0, -1]));
        assert_eq!(fs, vec![zp(&[-1, 1]), zp(&[1, 1])]);
    }

    #[test]
    fn factor_constant_and_zero() {
        assert!(factor_z(&zp(&[5])).is_empty());
        assert!(factor_squarefree_z(&[]).is_empty());
        assert_eq!(
            factor_zassenhaus_with_content(&Poly::zero()).0,
            Ratio::zero()
        );
        assert!(factor_zassenhaus(&qp(&[3])).is_empty());
    }

    // ── Multivariate ──────────────────────────────────────────────────────

    type MP = MultiPoly<super::super::multipoly::GrevLex>;

    fn mv_vars(n: usize) -> Vec<MP> {
        (0..n).map(|i| MultiPoly::var(n, i)).collect()
    }

    fn mv_check(f: &MP, expected_count: usize) -> Vec<(MP, u32)> {
        let (content, fs) = factor_multivariate(f).expect("factorable");
        let mut back = MultiPoly::constant(f.num_vars(), content);
        for (g, m) in &fs {
            for _ in 0..*m {
                back = back.mul(g);
            }
        }
        assert_eq!(&back, f, "product must reconstruct input");
        assert_eq!(fs.len(), expected_count, "factors: {fs:?}");
        fs
    }

    #[test]
    fn mv_x2_minus_y2() {
        let v = mv_vars(2);
        let f = v[0].mul(&v[0]).sub(&v[1].mul(&v[1]));
        let fs = mv_check(&f, 2);
        assert!(fs.contains(&(v[0].sub(&v[1]), 1)));
        assert!(fs.contains(&(v[0].add(&v[1]), 1)));
    }

    #[test]
    fn mv_x3_minus_y3() {
        let v = mv_vars(2);
        let x3 = v[0].mul(&v[0]).mul(&v[0]);
        let y3 = v[1].mul(&v[1]).mul(&v[1]);
        let fs = mv_check(&x3.sub(&y3), 2);
        assert!(fs.iter().any(|(g, _)| g.total_degree() == Some(1)));
        assert!(fs.iter().any(|(g, _)| g.total_degree() == Some(2)));
    }

    #[test]
    fn mv_perfect_square() {
        let v = mv_vars(2);
        // x² + 2xy + y² = (x + y)²
        let s = v[0].add(&v[1]);
        let f = s.mul(&s);
        let fs = mv_check(&f, 1);
        assert_eq!(fs[0], (s, 2));
    }

    #[test]
    fn mv_monomial_content() {
        let v = mv_vars(2);
        // x²y − y = y (x − 1)(x + 1)
        let f = v[0].mul(&v[0]).mul(&v[1]).sub(&v[1]);
        let fs = mv_check(&f, 3);
        assert!(fs.contains(&(v[1].clone(), 1)));
    }

    #[test]
    fn mv_polynomial_content_in_other_variable() {
        let v = mv_vars(2);
        // (y + 1) x² − (y + 1) = (y + 1)(x − 1)(x + 1)
        let one = MP::from_int(2, 1);
        let yp1 = v[1].add(&one);
        let f = yp1.mul(&v[0]).mul(&v[0]).sub(&yp1);
        let fs = mv_check(&f, 3);
        assert!(fs.contains(&(yp1, 1)));
        assert!(fs.contains(&(v[0].sub(&one), 1)));
        assert!(fs.contains(&(v[0].add(&one), 1)));
    }

    #[test]
    fn mv_irreducible_stays_whole() {
        let v = mv_vars(2);
        // x² + y² is irreducible over ℚ.
        let f = v[0].mul(&v[0]).add(&v[1].mul(&v[1]));
        let fs = mv_check(&f, 1);
        assert_eq!(fs[0], (f, 1));
    }

    #[test]
    fn mv_three_variables() {
        let v = mv_vars(3);
        // (x + y + z)(x − y)(y + z)
        let a = v[0].add(&v[1]).add(&v[2]);
        let b = v[0].sub(&v[1]);
        let c = v[1].add(&v[2]);
        let f = a.mul(&b).mul(&c);
        let fs = mv_check(&f, 3);
        assert!(fs.contains(&(a, 1)));
        assert!(fs.contains(&(b, 1)));
        assert!(fs.contains(&(c, 1)));
    }

    #[test]
    fn mv_rational_content_and_sign() {
        let v = mv_vars(2);
        // -(3/2) (x - y)(x + y)
        let f = v[0]
            .mul(&v[0])
            .sub(&v[1].mul(&v[1]))
            .scale(&Ratio::new(BigInt::from(-3), BigInt::from(2)));
        let (content, fs) = factor_multivariate(&f).unwrap();
        assert_eq!(content, Ratio::new(BigInt::from(-3), BigInt::from(2)));
        assert_eq!(fs.len(), 2);
    }

    #[test]
    fn mv_univariate_input_delegates() {
        let v = mv_vars(2);
        // y² − 1 as a 2-variable polynomial.
        let f = v[1].mul(&v[1]).sub(&MP::from_int(2, 1));
        let fs = mv_check(&f, 2);
        assert!(fs.iter().all(|(g, _)| g.degree_in(0) == 0));
    }
}
