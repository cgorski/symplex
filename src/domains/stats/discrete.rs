//! Discrete distribution families (probability mass on integers, or on an
//! explicit table of values).  Same shape as [`super::continuous`]: a
//! struct per family, `impl Family` with support, pmf and the closed forms
//! it has.  Raw moments come from one of two exact routes shared by
//! several families: factorial moments through Stirling numbers
//! ([`raw_moment_from_factorial_moments`]) and derivatives of the moment
//! generating function at `0` ([`moment_from_mgf`]).
//!
//! Sampling: a family on a finite lattice leaves [`Family::sampler`] unset
//! and is drawn from the cumulative sums of its pmf
//! ([`Distribution::sampler`]); the three on `0..∞` / `1..∞` — `Poisson`,
//! `Geometric`, `NegativeBinomial` — supply their own exact routes.

use std::fmt;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use crate::api::context::Context;
use crate::api::expr::{BoolEx, Ex};
use crate::base::errors::SymplexError;
use crate::base::interval::Interval;
use crate::base::numeric::Q;
use crate::base::truth::Truth;
use crate::domains::combinatorics::stirling2;

use super::continuous::{one_minus_exp_neg, sampler_positive};
use super::family::{Distribution, Family, Sampler, family_boilerplate, fresh_index, fresh_symbol};
use super::sample::{self, Rng};
use super::support::Support;

fn invalid(reason: impl Into<String>) -> SymplexError {
    SymplexError::invalid_argument("stats", reason)
}

/// The exact value of a numeric parameter; `None` for a symbolic one.
fn numeric(e: &Ex) -> Option<Q> {
    e.eval().as_rational()
}

/// A symbol-free parameter that is not a rational (`√2/2`, `π`): its order
/// and integrality are decided by the (certified) queries.  Up to 0.56 the
/// checks below read only rationals, and `Bernoulli(√2)`, `Binomial(√2, ½)`
/// and `Geometric(−π/4)` were accepted.
fn constant(e: &Ex) -> bool {
    e.free_symbols().is_empty()
}

/// A symbol-free constant that is certainly not an integer: the query says
/// so, or `e − ⌊e⌋` is certified nonzero (an integer-valued constant whose
/// floor cannot be decided is not refuted).
fn not_an_integer(e: &Ex) -> bool {
    Truth::from(e.is_integer()).is_false()
        || super::family::sign_of(&(e - e.floor()).eval())
            .is_nonzero()
            .is_true()
}

/// `e = 0`, `e = 1` proved: a success probability (or a rate) at which the
/// law is a point mass.  Its support is then that point: up to 0.60.1 it kept
/// the lattice of the other parameters, and a sum over it met the powers
/// `0^(k−1)` of `1 − p` in closed form (the mean of `Geometric(1)` truncated
/// to `[1, 2049]` was `nan`, the entropy of `Bernoulli(1)` too).
fn proved_zero(e: &Ex) -> bool {
    match numeric(e) {
        Some(q) => q.is_zero(),
        None => constant(e) && Truth::from(e.is_zero()).is_true(),
    }
}

fn proved_one(e: &Ex) -> bool {
    match numeric(e) {
        Some(q) => q.is_one(),
        None => constant(e) && Truth::from((e - 1).is_zero()).is_true(),
    }
}

/// `e < 0`, `e > 0`, `e > 1` proved.
fn proved_negative(e: &Ex) -> bool {
    Truth::from(e.is_negative()).is_true()
}

fn proved_positive(e: &Ex) -> bool {
    Truth::from(e.is_positive()).is_true()
}

fn proved_above_one(e: &Ex) -> bool {
    proved_positive(&(e - 1))
}

/// `ln a` for a positive `a` as `2 atanh((a − 1)/(a + 1))`, so that
/// `exp(k·ln a + …)` stays an exponential (the canonical form turns
/// `exp(k ln a)` into the power `aᵏ`, which leaves the exponent range of the
/// arbitrary-precision floats long before the mass it is a factor of does).
fn ln_kept(a: &Ex) -> Ex {
    let ctx = a.context();
    ctx.int(2) * ((a - ctx.one()) / (a + ctx.one())).atanh()
}

/// Does `k·log₂ a` exceed `2²⁶` for numeric `k`, `a` (an `f64` estimate that
/// only picks between two equal forms)?  Then `aᵏ` approaches the exponent
/// range (`2^(±2³¹)`) and a mass is written in log space.
fn power_beyond_range(a: &Ex, k: &Ex) -> bool {
    if !(a.free_symbols().is_empty() && k.free_symbols().is_empty()) {
        return false;
    }
    match crate::base::budget::deciding(|| (a.eval_f64(), k.eval_f64())) {
        (Ok(a), Ok(k)) => a > 0.0 && (k * a.log2()).abs() > f64::from(1u32 << 26),
        _ => false,
    }
}

/// Reject a numeric probability outside `[0, 1]`; accept symbolic ones.
fn require_probability(p: &Ex, what: &str) -> Result<(), SymplexError> {
    super::continuous::require_finite(p, what)?;
    let outside = match numeric(p) {
        Some(q) => q < Q::zero() || q > Q::one(),
        None => constant(p) && (proved_negative(p) || proved_above_one(p)),
    };
    if outside {
        return Err(invalid(format!("{what} must lie in [0, 1], got `{p}`")));
    }
    Ok(())
}

/// Reject a numeric probability outside `(0, 1]` (`allow_one`) or `(0, 1)`;
/// accept symbolic ones.
fn require_probability_positive(p: &Ex, what: &str, allow_one: bool) -> Result<(), SymplexError> {
    super::continuous::require_finite(p, what)?;
    let outside = match numeric(p) {
        Some(q) => q <= Q::zero() || q > Q::one() || (!allow_one && q == Q::one()),
        None => constant(p) && (Truth::from(p.is_positive()).is_false() || proved_above_one(p)),
    };
    if outside {
        let range = if allow_one { "(0, 1]" } else { "(0, 1)" };
        return Err(invalid(format!("{what} must lie in {range}, got `{p}`")));
    }
    Ok(())
}

/// Reject a numeric count that is not a non-negative integer; accept
/// symbolic ones.
fn require_count(n: &Ex, what: &str) -> Result<(), SymplexError> {
    super::continuous::require_finite(n, what)?;
    let bad = match numeric(n) {
        Some(q) => !q.is_integer() || q < Q::zero(),
        None => constant(n) && (proved_negative(n) || not_an_integer(n)),
    };
    if bad {
        return Err(invalid(format!(
            "{what} must be a non-negative integer, got `{n}`"
        )));
    }
    Ok(())
}

/// Reject a numeric value that is not an integer; accept symbolic ones.
fn require_integer(e: &Ex, what: &str) -> Result<(), SymplexError> {
    super::continuous::require_finite(e, what)?;
    let bad = match numeric(e) {
        Some(q) => !q.is_integer(),
        None => constant(e) && not_an_integer(e),
    };
    if bad {
        return Err(invalid(format!("{what} must be an integer, got `{e}`")));
    }
    Ok(())
}

/// Reject numeric `a`, `b` with `a > b`; accept when either is symbolic.
fn require_le(a: &Ex, b: &Ex, what: &str) -> Result<(), SymplexError> {
    let exceeds = match (numeric(a), numeric(b)) {
        (Some(x), Some(y)) => x > y,
        _ => constant(a) && constant(b) && proved_positive(&(a - b)),
    };
    if exceeds {
        return Err(invalid(format!("{what}: `{a}` exceeds `{b}`")));
    }
    Ok(())
}

/// A success probability as the `f64` in `(0, 1]` a sampler needs,
/// evaluated once when the sampler is built.
///
/// # Errors
///
/// The evaluation error for a symbolic parameter;
/// [`SymplexError::InvalidArgument`] for a number outside `(0, 1]`.
fn sampler_probability(p: &Ex, what: &str) -> Result<f64, SymplexError> {
    let v = p.eval_f64()?;
    if !(v > 0.0 && v <= 1.0) {
        return Err(invalid(format!(
            "{what} must lie in (0, 1] to sample, got `{p}`"
        )));
    }
    Ok(v)
}

/// The falling factorial `x^{(k)} = x(x−1)⋯(x−k+1)` as an explicit product
/// (a polynomial in `x`, so symbolic parameters stay polynomial).
fn falling_factorial(x: &Ex, k: u32) -> Ex {
    let ctx = x.context();
    let mut acc = ctx.one();
    for j in 0..k {
        acc *= x - ctx.int(i64::from(j));
    }
    acc
}

/// `E[Xⁿ] = Σ_{k=1}^{n} S(n, k) · E[X^{(k)}]`: a raw moment from the
/// factorial moments `E[X^{(k)}] = E[X(X−1)⋯(X−k+1)]` through the Stirling
/// numbers of the second kind (`xⁿ = Σ_k S(n, k) x^{(k)}`).  `None` only if
/// a Stirling number is out of range (it is not, for `u32` arguments).
fn raw_moment_from_factorial_moments(
    n: u32,
    ctx: &Context,
    factorial_moment: impl Fn(u32) -> Ex,
) -> Option<Ex> {
    let mut acc = ctx.zero();
    for k in 1..=n {
        let s = ctx.from_bigint(stirling2(n, k)?);
        acc += s * factorial_moment(k);
    }
    Some(acc.simplify())
}

/// `E[Xⁿ] = M⁽ⁿ⁾(0)`: the `n`-th derivative of the moment generating
/// function at `t = 0`, simplified.  An exact route for families whose mgf
/// is elementary; `None` if the derivative did not evaluate.
fn moment_from_mgf(mgf: impl Fn(&Ex) -> Option<Ex>, n: u32, ctx: &Context) -> Option<Ex> {
    let t = ctx.symbol("_t_mgf");
    let mut m = mgf(&t)?;
    for _ in 0..n {
        m = m.diff(&t);
    }
    let at_zero = m.subs(&t, &ctx.zero()).simplify();
    (!at_zero.has_unevaluated() && !at_zero.contains(&t)).then_some(at_zero)
}

/// `t < −ln(1 − p)`: where `(1−p) eᵗ < 1`, so that the geometric tail
/// `Σ ((1−p) eᵗ)ᵏ` of a geometric or negative binomial mgf converges;
/// `None` (every `t`) for `p = 1`.  Outside it the closed forms continue
/// to a negative or complex number (`Geometric(½).mgf(1)` was `−3.78`).
fn geometric_tail_domain(p: &Ex) -> Option<Interval<Ex>> {
    let ctx = p.context();
    let q = ctx.one() - p;
    if Truth::from(q.is_zero()).is_true() {
        return None;
    }
    Some(Interval::open(ctx.neg_infinity(), -q.ln()))
}

// ═══════════════════════════════════════════════════════════════════════════
// Finite tables
// ═══════════════════════════════════════════════════════════════════════════

/// An explicit finite table `P(X = vᵢ) = pᵢ` (SymPy `FiniteRV`); the values
/// need not be integers.
#[derive(Clone)]
pub struct Finite {
    /// `(value, probability)` pairs, in the order given.  The lookups of
    /// the pmf and the CDF are indexed at their first use: change the
    /// table before querying the family (a [`Distribution`] holds it
    /// immutably).
    pub table: Vec<(Ex, Ex)>,
    ctx: Context,
    lookups: std::sync::OnceLock<TableIndex>,
    /// The certified `f64` of each value (`eval_f64`), by position, `None`
    /// where a value has none: formed at the first query that orders a
    /// number against values that are not rationals.  Up to 0.57 each such
    /// query evaluated every value again: for `√X` of a 100,000-sided die,
    /// `cdf` and `sf` at one point took 0.93 s each in a release build (a
    /// `fuzz_stats` timeout of 15 nightly runs).
    values_f64: std::sync::OnceLock<Vec<Option<f64>>>,
    /// Values of the table whose certified `f64` the constructor already
    /// had ([`Distribution::transformed`] forms it to merge equal images).
    known_f64: std::collections::HashMap<ValueKey, f64>,
    /// The proved order of the values along the table, with the length of
    /// the table it was proved for ([`Finite::with_order`]).
    order: Option<(TableOrder, usize)>,
    /// For an ordered table of rational masses: `P(X ≤ v)` for the values
    /// in increasing order, summed once over a common denominator.
    cumulative: std::sync::OnceLock<Option<CommonSums>>,
    /// For an ordered table: the `f64` of each mass, the values taken in
    /// increasing order, formed once (`None`: a mass without one).
    masses_f64: std::sync::OnceLock<Option<Vec<f64>>>,
}

/// The cumulative masses of an ordered table of rational masses, as
/// integers over one denominator: `prefix[j]/denom` is the mass of the
/// `j + 1` smallest values.  The masses of a lattice family are fractions
/// with a common denominator (`3ⁿ` for a `Binomial(n, 1/3)`); added as
/// fractions, each partial sum would be reduced by a gcd of their size.
#[derive(Clone, Debug)]
struct CommonSums {
    prefix: Vec<BigInt>,
    denom: BigInt,
}

/// The order of the values of a table along its positions, proved by
/// whoever built it: strictly increasing or strictly decreasing (so the
/// values are distinct).  A query then finds a number among the values by
/// bisection, comparing it with about `log₂ n` of them, and sums masses by
/// position — no value of the table is evaluated to be ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TableOrder {
    /// `table[i].0 < table[i + 1].0`.
    Increasing,
    /// `table[i].0 > table[i + 1].0`.
    Decreasing,
}

impl fmt::Debug for Finite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Finite")
            .field("table", &self.table)
            .field("ctx", &self.ctx)
            .finish()
    }
}

impl PartialEq for Finite {
    fn eq(&self, other: &Self) -> bool {
        self.table == other.table
    }
}

/// The lookups of a [`Finite`] table: the position of each value (by
/// identity, and by value when every value is a rational) and, when every
/// value and every mass is a rational, the values in increasing order with
/// their cumulative masses.  Up to 0.57 the CDF asked the pmf once per
/// atom and each lookup scanned the table: `P(Y ≤ y)` for `Y = X³`, `X` a
/// 100,000-sided die, took 3.4 s (a `fuzz_stats` input 49.7 s).
#[derive(Clone, Debug)]
struct TableIndex {
    /// The length of the table indexed (a table changed afterwards is
    /// read without the index).
    len: usize,
    /// The first position of each value, keyed by its context and node
    /// (what `Ex` equality compares).
    by_value: std::collections::HashMap<ValueKey, usize>,
    /// The first position of each rational value, when all are rational.
    by_rational: Option<std::collections::HashMap<Q, usize>>,
    /// The distinct values in increasing order and `P(X ≤ value)`.
    cumulative: Option<Cumulative>,
}

/// The identity of an expression: its context and its node.
type ValueKey = (crate::base::node::CtxId, crate::base::node::ExprId);

fn value_key(e: &Ex) -> ValueKey {
    (e.ctx_id(), e.id())
}

/// Sorted rational values of a table with `masses[i] = P(X ≤ values[i])`.
#[derive(Clone, Debug)]
struct Cumulative {
    values: Vec<Q>,
    masses: Vec<Q>,
}

impl TableIndex {
    fn build(table: &[(Ex, Ex)]) -> Self {
        let mut by_value = std::collections::HashMap::with_capacity(table.len());
        for (i, (v, _)) in table.iter().enumerate() {
            by_value.entry(value_key(v)).or_insert(i);
        }
        let rationals: Option<Vec<Q>> = table.iter().map(|(v, _)| v.as_rational()).collect();
        let by_rational = rationals.as_ref().map(|qs| {
            let mut m = std::collections::HashMap::with_capacity(qs.len());
            for (i, q) in qs.iter().enumerate() {
                m.entry(q.clone()).or_insert(i);
            }
            m
        });
        let cumulative = rationals.and_then(|qs| {
            let masses: Option<Vec<Q>> = table.iter().map(|(_, p)| p.as_rational()).collect();
            let mut pairs: Vec<(Q, Q)> = qs.into_iter().zip(masses?).collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            let mut values: Vec<Q> = Vec::with_capacity(pairs.len());
            let mut cum: Vec<Q> = Vec::with_capacity(pairs.len());
            let mut acc = Q::zero();
            for (v, p) in pairs {
                acc += p;
                // Equal values (an unvalidated table) share one entry.
                if values.last() == Some(&v) {
                    if let Some(last) = cum.last_mut() {
                        *last = acc.clone();
                    }
                } else {
                    values.push(v);
                    cum.push(acc.clone());
                }
            }
            Some(Cumulative {
                values,
                masses: cum,
            })
        });
        TableIndex {
            len: table.len(),
            by_value,
            by_rational,
            cumulative,
        }
    }
}

impl Finite {
    /// A table in `ctx` (kept explicitly so that an empty table still has
    /// a context).
    pub fn new(ctx: &Context, table: Vec<(Ex, Ex)>) -> Self {
        Finite {
            table,
            ctx: ctx.clone(),
            lookups: std::sync::OnceLock::new(),
            values_f64: std::sync::OnceLock::new(),
            known_f64: std::collections::HashMap::new(),
            order: None,
            cumulative: std::sync::OnceLock::new(),
            masses_f64: std::sync::OnceLock::new(),
        }
    }

    /// The same table, whose values the caller has proved to be in `order`
    /// along its positions.
    pub(super) fn with_order(mut self, order: TableOrder) -> Self {
        self.order = Some((order, self.table.len()));
        self
    }

    /// The proved order of the values; `None` without one, or when the
    /// table changed since.
    fn order(&self) -> Option<TableOrder> {
        self.order
            .filter(|(_, len)| *len == self.table.len())
            .map(|(order, _)| order)
    }

    /// The position in the table of its `j`-th smallest value, for a table
    /// in `order`.
    fn position(&self, order: TableOrder, j: usize) -> usize {
        match order {
            TableOrder::Increasing => j,
            TableOrder::Decreasing => self.table.len().saturating_sub(j + 1),
        }
    }

    /// Where the number `x` lies among the values of an ordered table:
    /// how many values are at most `x`, and the position of the value equal
    /// to `x` if there is one.  A value of the table itself is found by its
    /// node; any other number by bisection, each comparison exact for two
    /// rationals and else the certified sign of the difference.  `None`
    /// for a table without a proved order or a comparison left undecided
    /// (the caller then orders `x` against every value, as for any table).
    pub(super) fn locate(&self, x: &Ex) -> Option<(usize, Option<usize>)> {
        use std::cmp::Ordering;
        let order = self.order()?;
        let n = self.table.len();
        if let Some(&i) = self.lookups()?.by_value.get(&value_key(x)) {
            let rank = match order {
                TableOrder::Increasing => i + 1,
                TableOrder::Decreasing => n - i,
            };
            return Some((rank, Some(i)));
        }
        let xq = x.as_rational();
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let at = self.position(order, mid);
            let v = &self.table.get(at)?.0;
            let ord = match (&xq, v.as_rational()) {
                (Some(a), Some(b)) => a.cmp(&b),
                _ => super::family::sign_of(&(x - v)).to_ordering()?,
            };
            match ord {
                Ordering::Equal => return Some((mid + 1, Some(at))),
                Ordering::Less => hi = mid,
                Ordering::Greater => lo = mid + 1,
            }
        }
        Some((lo, None))
    }

    /// The cumulative masses of an ordered table in increasing order of its
    /// values, when every mass is a rational: the least common denominator
    /// (a gcd only where a denominator does not divide the one reached so
    /// far), then integer sums.
    fn cumulative(&self) -> Option<&CommonSums> {
        self.cumulative
            .get_or_init(|| {
                let order = self.order()?;
                let masses: Vec<Q> = (0..self.table.len())
                    .map(|j| self.table.get(self.position(order, j))?.1.as_rational())
                    .collect::<Option<_>>()?;
                let mut denom = BigInt::one();
                for m in &masses {
                    let d = m.denom();
                    if !(&denom % d).is_zero() {
                        let g = crate::base::numeric::gcd_big(&denom, d);
                        denom *= d / g;
                    }
                }
                let mut acc = BigInt::zero();
                let prefix = masses
                    .iter()
                    .map(|m| {
                        acc += m.numer() * (&denom / m.denom());
                        acc.clone()
                    })
                    .collect();
                Some(CommonSums { prefix, denom })
            })
            .as_ref()
            .filter(|cum| cum.prefix.len() == self.table.len())
    }

    /// The total mass of the values of an ordered table from its `from`-th
    /// smallest up to, not including, its `to`-th smallest (counted from
    /// 0): a rational from the cumulative masses when every mass is one,
    /// else the sum of the masses.  `None` without a proved order.
    pub(super) fn mass_between(&self, from: usize, to: usize) -> Option<Ex> {
        let order = self.order()?;
        let to = to.min(self.table.len());
        if from >= to {
            return Some(self.ctx.zero());
        }
        if let Some(cum) = self.cumulative() {
            let upper = cum.prefix.get(to - 1)?;
            let num = match from.checked_sub(1) {
                Some(i) => upper - cum.prefix.get(i)?,
                None => upper.clone(),
            };
            // Reduced by one gcd (Lehmer's), not by `Ratio::new`.
            let g = crate::base::numeric::gcd_big(&num, &cum.denom);
            let q = if g.is_zero() || g.is_one() {
                Q::new_raw(num, cum.denom.clone())
            } else {
                Q::new_raw(num / &g, &cum.denom / &g)
            };
            return Some(self.ctx.from_ratio(q));
        }
        let mut acc = self.ctx.zero();
        for j in from..to {
            acc = &acc + &self.table.get(self.position(order, j))?.1;
        }
        Some(acc.simplify())
    }

    /// The `f64` of each mass of an ordered table, the values taken in
    /// increasing order; `None` without a proved order or when a mass has
    /// no finite `f64`.
    pub(super) fn masses_in_order(&self) -> Option<&[f64]> {
        self.masses_f64
            .get_or_init(|| {
                let order = self.order()?;
                (0..self.table.len())
                    .map(|j| {
                        let p = &self.table.get(self.position(order, j))?.1;
                        crate::base::budget::aside(|| p.eval_f64())
                            .ok()
                            .filter(|m| m.is_finite())
                    })
                    .collect()
            })
            .as_deref()
            .filter(|m| m.len() == self.table.len())
    }

    /// The `j`-th smallest value of an ordered table.
    pub(super) fn value_in_order(&self, j: usize) -> Option<&Ex> {
        let order = self.order()?;
        self.table.get(self.position(order, j)).map(|(v, _)| v)
    }

    /// The same table, some of whose values come with their certified
    /// `f64` (`known`: a value of the table and its `eval_f64`).
    pub(super) fn with_known_values(mut self, known: &[(Ex, f64)]) -> Self {
        self.known_f64 = known.iter().map(|(v, f)| (value_key(v), *f)).collect();
        self
    }

    /// The certified `f64` of each value of the table (`eval_f64`; `None`
    /// where it has none), formed once; `None` if the table changed since.
    fn values_f64(&self) -> Option<&[Option<f64>]> {
        let values = self.values_f64.get_or_init(|| {
            self.table
                .iter()
                .map(|(v, _)| {
                    self.known_f64
                        .get(&value_key(v))
                        .copied()
                        .or_else(|| crate::base::budget::aside(|| v.eval_f64()).ok())
                })
                .collect()
        });
        (values.len() == self.table.len()).then_some(values.as_slice())
    }

    /// The certified `f64` of the value `v` of the table, from the values
    /// formed once for the whole table; `None` when `v` is not one of its
    /// values (by identity), has no such value, or the table changed.
    pub(super) fn atom_f64(&self, v: &Ex) -> Option<f64> {
        let i = *self.lookups()?.by_value.get(&value_key(v))?;
        self.values_f64()?.get(i).copied().flatten()
    }

    /// The index of the table, `None` if the table changed since it was
    /// built.
    fn lookups(&self) -> Option<&TableIndex> {
        let ix = self.lookups.get_or_init(|| TableIndex::build(&self.table));
        (ix.len == self.table.len()).then_some(ix)
    }
}

impl Family for Finite {
    family_boilerplate!(Finite, "Finite");

    fn context(&self) -> Context {
        self.ctx.clone()
    }

    fn parameters(&self) -> Vec<(&'static str, Ex)> {
        self.table
            .iter()
            .flat_map(|(v, p)| [("value", v.clone()), ("probability", p.clone())])
            .collect()
    }

    fn support(&self) -> Support {
        Support::points(self.table.iter().map(|(v, _)| v.clone()).collect())
    }

    // Piecewise((pᵢ, k = vᵢ), …, (0, True)): the value 0 off the table.
    // A numeric `k` gets its mass directly when every comparison is decided
    // (rationals compared as such): up to 0.56 each call built the whole
    // Piecewise, and the CDF of a table of 19,532 values (`X⁵` of a
    // hypergeometric), which calls it once per value, exhausted 2.7 GB.
    fn density(&self, k: &Ex) -> Ex {
        if k.free_symbols().is_empty() {
            // An atom of the table itself (the CDF asks once per atom) is
            // found by identity, and atoms whose certified values differ
            // from `k` are not compared (`certified_apart`): up to 0.57 each
            // call compared `k` with every atom before it by `equals`, and
            // the CDF of `√X` for a 2000-sided die made two million
            // evaluations (fuzz_stats timed out).  The values are distinct
            // (`try_finite`), so the atom found is the only one.  Both
            // lookups go through the table's index (up to 0.57 a scan).
            let kq = k.as_rational();
            if let Some(ix) = self.lookups() {
                if let Some((_, p)) = ix
                    .by_value
                    .get(&value_key(k))
                    .and_then(|&i| self.table.get(i))
                {
                    return p.clone();
                }
                if let (Some(by_q), Some(q)) = (&ix.by_rational, &kq) {
                    return by_q
                        .get(q)
                        .and_then(|&i| self.table.get(i))
                        .map_or_else(|| self.ctx.zero(), |(_, p)| p.clone());
                }
            } else if let Some((_, p)) = self.table.iter().find(|(v, _)| v == k) {
                return p.clone();
            }
            // An ordered table: `k` is found among its values by bisection.
            if let Some((_, atom)) = self.locate(k) {
                return atom
                    .and_then(|i| self.table.get(i))
                    .map_or_else(|| self.ctx.zero(), |(_, p)| p.clone());
            }
            let kf = crate::base::budget::deciding(|| k.eval_f64()).ok();
            let floats = self.values_f64();
            let mut decided = true;
            for (i, (v, p)) in self.table.iter().enumerate() {
                let vf = match floats {
                    Some(f) => f.get(i).copied().flatten(),
                    None => crate::base::budget::deciding(|| v.eval_f64()).ok(),
                };
                let same = match (&kq, v.as_rational()) {
                    (Some(a), Some(b)) => Truth::from_bool(*a == b),
                    _ if super::wrappers::certified_apart(kf, vf) => Truth::False,
                    _ => Truth::from(k.equals(v)),
                };
                if same.is_true() {
                    return p.clone();
                }
                decided &= same.is_false();
            }
            if decided {
                return self.ctx.zero();
            }
        }
        let zero = self.ctx.zero();
        let true_ = self.ctx.bool_true();
        let pairs: Vec<(Ex, BoolEx)> = self
            .table
            .iter()
            .map(|(v, p)| (p.clone(), k.eq_expr(v)))
            .chain(std::iter::once((zero, true_)))
            .collect();
        let refs: Vec<(&Ex, &BoolEx)> = pairs.iter().map(|(a, b)| (a, b)).collect();
        Ex::piecewise(&refs)
    }

    // The cumulative masses at a rational `x` when every value and mass
    // is a rational (a binary search of the sorted values), and at any
    // number for an ordered table of rational masses ([`Finite::locate`]);
    // `None` otherwise (the CDF is then the sum of the masses at or below
    // `x`, `Distribution::cdf`).
    fn cdf(&self, x: &Ex) -> Option<Ex> {
        if let Some(cum) = self.lookups()?.cumulative.as_ref()
            && let Some(xq) = x.as_rational()
        {
            let below = cum.values.partition_point(|v| *v <= xq);
            return Some(match below.checked_sub(1).and_then(|i| cum.masses.get(i)) {
                Some(m) => self.ctx.from_ratio(m.clone()),
                None => self.ctx.zero(),
            });
        }
        if !x.free_symbols().is_empty() {
            return None;
        }
        self.cumulative()?;
        let (rank, _) = self.locate(x)?;
        self.mass_between(0, rank)
    }

    fn mean(&self) -> Option<Ex> {
        Some(
            self.table
                .iter()
                .fold(self.ctx.zero(), |acc, (v, p)| acc + v * p)
                .simplify(),
        )
    }

    fn variance(&self) -> Option<Ex> {
        let mean = self
            .table
            .iter()
            .fold(self.ctx.zero(), |acc, (v, p)| acc + v * p);
        let second = self
            .table
            .iter()
            .fold(self.ctx.zero(), |acc, (v, p)| acc + v.powi(2) * p);
        Some((second - mean.powi(2)).simplify())
    }

    fn raw_moment(&self, n: u32) -> Option<Ex> {
        Some(
            self.table
                .iter()
                .fold(self.ctx.zero(), |acc, (v, p)| {
                    acc + v.powi(i64::from(n)) * p
                })
                .simplify(),
        )
    }

    fn mgf(&self, t: &Ex) -> Option<Ex> {
        Some(
            self.table
                .iter()
                .fold(self.ctx.zero(), |acc, (v, p)| acc + p * (v * t).exp())
                .simplify(),
        )
    }

    fn fmt_display(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Finite({{")?;
        for (i, (v, p)) in self.table.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{v}: {p}")?;
        }
        write!(f, "}})")
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Bernoulli, Binomial
// ═══════════════════════════════════════════════════════════════════════════

/// `Bernoulli(p)`: `P(X = 1) = p`, `P(X = 0) = 1 − p` on `{0, 1}`.
#[derive(Clone, Debug, PartialEq)]
pub struct Bernoulli {
    /// Success probability `p ∈ [0, 1]`.
    pub p: Ex,
}

impl Family for Bernoulli {
    family_boilerplate!(Bernoulli, "Bernoulli", [p]);

    fn support(&self) -> Support {
        let ctx = self.context();
        let (lo, hi) = if proved_one(&self.p) {
            (ctx.one(), ctx.one())
        } else if proved_zero(&self.p) {
            (ctx.zero(), ctx.zero())
        } else {
            (ctx.zero(), ctx.one())
        };
        Support::integers(&ctx, Some(lo), Some(hi))
    }

    // pᵏ (1−p)^{1−k} is p at k = 1 and 1 − p at k = 0.
    fn density(&self, k: &Ex) -> Ex {
        let ctx = self.context();
        self.p.pow(k) * (ctx.one() - &self.p).pow(&(ctx.one() - k))
    }

    fn mean(&self) -> Option<Ex> {
        Some(self.p.clone())
    }

    fn variance(&self) -> Option<Ex> {
        Some((&self.p * (self.context().one() - &self.p)).simplify())
    }

    // Xⁿ = X on {0, 1}, so E[Xⁿ] = p.
    fn raw_moment(&self, _n: u32) -> Option<Ex> {
        Some(self.p.clone())
    }

    // 0 for k < 0, 1 − p for 0 ≤ k < 1, 1 for k ≥ 1.
    fn cdf(&self, k: &Ex) -> Option<Ex> {
        let ctx = self.context();
        let zero = ctx.zero();
        let one = ctx.one();
        let q = &one - &self.p;
        Some(Ex::piecewise(&[
            (&zero, &k.lt(&zero)),
            (&q, &k.lt(&one)),
            (&one, &k.ge(&one)),
        ]))
    }

    // 1 − p + p eᵗ
    fn mgf(&self, t: &Ex) -> Option<Ex> {
        Some(self.context().one() - &self.p + &self.p * t.exp())
    }
}

/// `Binomial(n, p)`: `P(X = k) = C(n, k) pᵏ (1−p)ⁿ⁻ᵏ` on `0..=n`.
#[derive(Clone, Debug, PartialEq)]
pub struct Binomial {
    /// Number of trials `n`.
    pub n: Ex,
    /// Success probability `p ∈ [0, 1]`.
    pub p: Ex,
}

impl Family for Binomial {
    family_boilerplate!(Binomial, "Binomial", [n, p]);

    fn support(&self) -> Support {
        let ctx = self.context();
        let (lo, hi) = if proved_one(&self.p) {
            (self.n.clone(), self.n.clone())
        } else if proved_zero(&self.p) {
            (ctx.zero(), ctx.zero())
        } else {
            (ctx.zero(), self.n.clone())
        };
        Support::integers(&ctx, Some(lo), Some(hi))
    }

    fn density(&self, k: &Ex) -> Ex {
        let q = self.context().one() - &self.p;
        self.n.binomial(k) * self.p.pow(k) * q.pow(&(&self.n - k))
    }

    fn mean(&self) -> Option<Ex> {
        Some((&self.n * &self.p).simplify())
    }

    fn variance(&self) -> Option<Ex> {
        Some((&self.n * &self.p * (self.context().one() - &self.p)).simplify())
    }

    // Factorial moments E[X^{(k)}] = n^{(k)} pᵏ.
    fn raw_moment(&self, n: u32) -> Option<Ex> {
        raw_moment_from_factorial_moments(n, &self.context(), |k| {
            falling_factorial(&self.n, k) * self.p.powi(i64::from(k))
        })
    }

    // (1 − p + p eᵗ)ⁿ
    fn mgf(&self, t: &Ex) -> Option<Ex> {
        Some((self.context().one() - &self.p + &self.p * t.exp()).pow(&self.n))
    }

    // −Σ_k P(k) ln P(k), left as the finite `Sum` for a symbolic n or a
    // numeric one above 64 (0 at p ∈ {0, 1}): the generic route sums the
    // n + 1 terms exactly and merges their logarithms, which took 0.7 s at
    // n = 100 and more than 10 s at n = 1000; `evalf` sums the `Sum` term
    // by term (up to its range limit of 10⁴ terms).  Below 64, the generic
    // exact value.
    fn entropy(&self) -> Option<Ex> {
        if numeric(&self.n).is_some_and(|n| n <= Q::from_integer(64.into())) {
            return None;
        }
        let ctx = self.context();
        if numeric(&self.p).is_some_and(|p| p.is_zero() || p.is_one()) {
            return Some(ctx.zero());
        }
        // ln P(k) = ln C(n, k) + k ln p + (n − k) ln(1 − p), so that no term
        // forms the exact rational pᵏ (1−p)ⁿ⁻ᵏ (thousands of digits):
        // 1 s at n = 1000 in a debug build, where the product form took 40.
        let k = fresh_index(&ctx, &[&self.n, &self.p]);
        let q = ctx.one() - &self.p;
        let ln_pk = self.n.binomial(&k).ln() + &k * self.p.ln() + (&self.n - &k) * q.ln();
        Some(Ex::symbolic_sum(
            &(-ln_pk.exp() * &ln_pk),
            &k,
            &ctx.zero(),
            &self.n,
        ))
    }

    // Σ_{j=0}^{⌊k⌋} C(n, j) pʲ (1−p)ⁿ⁻ʲ for a numeric n, p and k with p
    // rational, exactly ([`binomial_mass`]); otherwise the generic route
    // (the sum by `summation`).
    fn cdf(&self, k: &Ex) -> Option<Ex> {
        let (n, p, k) = self.numeric_at(k)?;
        let ctx = self.context();
        if k < 0 {
            return Some(ctx.zero());
        }
        let to = u64::try_from(k).ok()?.min(n);
        if let Some(mass) = binomial_mass(n, &p, 0, to) {
            return Some(ctx.from_ratio(mass));
        }
        if to >= n {
            return Some(ctx.one());
        }
        // Beyond the exact budget: I_{1−p}(n − k, k + 1), not a polynomial
        // for such a large n (`eval` expands only parameters up to 20).
        Some(self.incomplete_beta_tail(to, true))
    }

    // Σ_{j=⌊k⌋+1}^{n} C(n, j) pʲ (1−p)ⁿ⁻ʲ: the upper sum itself, a sum of
    // positive terms (SymPy's finite `BinomialDistribution` sums its table
    // the same way; scipy's `binom._sf` is `bdtrc`).  The generic route
    // wrote 1 − Σ_{j≤k}, exact for a rational p but a cancelling
    // difference for any other: Binomial(1000, 1/e).sf(990) was 0.  Not
    // the incomplete beta I_p(k+1, n−k), which `eval` expands, for integer
    // parameters, into a polynomial in p with alternating coefficients.
    // A numeric n, k and rational p take the exact term recurrence
    // ([`binomial_mass`]).
    fn sf(&self, k: &Ex) -> Option<Ex> {
        let ctx = self.context();
        if let Some((n, p, k)) = self.numeric_at(k) {
            if k < 0 {
                return Some(ctx.one());
            }
            let from = u64::try_from(k).ok()?.saturating_add(1);
            if from > n {
                return Some(ctx.zero());
            }
            if let Some(mass) = binomial_mass(n, &p, from, n) {
                return Some(ctx.from_ratio(mass));
            }
            return Some(self.incomplete_beta_tail(from - 1, false));
        }
        let t = fresh_symbol(&ctx, "j", &[k, &self.n, &self.p]);
        // `⌊k⌋ + 1` folded for a numeric k (an unevaluated `floor` makes the
        // summation look for a closed form).
        let from = (k.floor() + ctx.one()).eval();
        Some(
            self.support()
                .accumulate(&self.density(&t), &t, &from, &self.n),
        )
    }
}

impl Binomial {
    /// `P(X ≤ k)` (`lower`) as `I_{1−p}(n − k, k + 1)`, or `P(X > k)` as
    /// `I_p(k + 1, n − k)`, for `0 ≤ k < n`: the regularised incomplete beta
    /// (DLMF 8.17.5), each tail without cancellation.  The route beyond
    /// [`binomial_mass`]'s budget: up to 0.56 the generic sum of `10¹⁷`
    /// masses was refused ("Sum range too large"), and the exact
    /// `Binomial(10⁶, 1 − 10⁻¹⁸).cdf(0)`, a rational of 6·10⁷ bits, ran
    /// beyond 20 s.
    fn incomplete_beta_tail(&self, k: u64, lower: bool) -> Ex {
        let ctx = self.context();
        let k1 = ctx.from_ratio(Q::from_integer((k + 1).into()));
        let rest = &self.n - &k1 + ctx.one();
        if lower {
            (ctx.one() - &self.p).betainc_regularized(&rest, &k1, &ctx.zero())
        } else {
            self.p.betainc_regularized(&k1, &rest, &ctx.zero())
        }
    }

    /// `n`, `p` and `⌊k⌋` when all three are numeric, `n` a
    /// non-negative integer and `p` a rational in `[0, 1]`.
    fn numeric_at(&self, k: &Ex) -> Option<(u64, Q, i64)> {
        let n = numeric(&self.n)?;
        let p = numeric(&self.p)?;
        let k = numeric(k)?;
        if !n.is_integer() || p < Q::zero() || p > Q::one() {
            return None;
        }
        let n = u64::try_from(n.to_integer()).ok()?;
        let k = i64::try_from(k.floor().to_integer()).ok()?;
        Some((n, p, k))
    }
}

/// Work allowed to [`binomial_mass`], in bit operations: steps times the
/// size of a term (about 0.1 s in a release build).
const BINOMIAL_MASS_BUDGET: u64 = 1 << 32;

/// The largest denominator `Dⁿ` [`binomial_mass`] forms, in bits
/// (`n·log₂ D`): the exact mass is a rational of that size, and every
/// later operation on it (`1 − F`, a comparison with the level of a
/// quantile) reduces by a gcd that is quadratic in it.  Up to 0.56 only the
/// work budget applied, which a single step never exceeds:
/// `Binomial(290000, p).cdf(0)` with `p` the double `1e-9` (a 79-bit
/// dyadic) formed a 23-million-bit rational and ran for minutes, and
/// `Binomial(10⁶, 1 − 10⁻¹⁸).cdf(0)` (`Dⁿ` of 6·10⁷ bits) hung.  Beyond it
/// the generic route keeps the sum symbolic, for `evalf`.
const BINOMIAL_MASS_MAX_BITS: u64 = 1 << 16;

/// `Σ_{j=a}^{b} C(n, j) pʲ (1−p)ⁿ⁻ʲ` exactly, for an integer `n`, a
/// rational `p = P/D ∈ [0, 1]` and `a ≤ b ≤ n`: the integer terms
/// `T_j = C(n, j) Pʲ Qⁿ⁻ʲ` (`Q = D − P`) by the recurrence
/// `T_{j+1} = T_j·(n − j)·P / ((j + 1)·Q)` — each step a product and an
/// exact quotient by small factors — over the one denominator `Dⁿ`.  The
/// generic summation added the rational terms one at a time, with a
/// common denominator that grows at each, and took more than 10 s for
/// `Binomial(1000, 167/716).sf(0)`.  `None` past
/// [`BINOMIAL_MASS_BUDGET`].
fn binomial_mass(n: u64, p: &Q, a: u64, b: u64) -> Option<Q> {
    if a > b || b > n {
        return Some(Q::zero());
    }
    let d = p.denom().clone();
    let big_p = p.numer().clone();
    let big_q = &d - &big_p;
    if big_p.is_zero() {
        return Some(if a == 0 { Q::one() } else { Q::zero() });
    }
    if big_q.is_zero() {
        return Some(if b == n { Q::one() } else { Q::zero() });
    }
    let size = n.saturating_mul(d.bits().max(1));
    if size > BINOMIAL_MASS_MAX_BITS
        || (b - a + 1).saturating_mul(size) > BINOMIAL_MASS_BUDGET
        || a.saturating_mul(size) > BINOMIAL_MASS_BUDGET
    {
        return None;
    }
    let exp = |e: u64| u32::try_from(e).ok();
    // C(n, a), then T_a.
    let mut choose = BigInt::one();
    for i in 0..a {
        choose = choose * BigInt::from(n - i) / BigInt::from(i + 1);
    }
    let mut term = choose * big_p.pow(exp(a)?) * big_q.pow(exp(n - a)?);
    let mut acc = term.clone();
    for j in a..b {
        term = term * BigInt::from(n - j) * &big_p / (BigInt::from(j + 1) * &big_q);
        acc += &term;
    }
    Some(Q::new(acc, d.pow(exp(n)?)))
}

// ═══════════════════════════════════════════════════════════════════════════
// Poisson, Geometric, NegativeBinomial
// ═══════════════════════════════════════════════════════════════════════════

/// `Poisson(λ)`: `P(X = k) = λᵏ e^{−λ} / k!` on `0..∞`.
#[derive(Clone, Debug, PartialEq)]
pub struct Poisson {
    /// Rate `λ > 0`.
    pub rate: Ex,
}

impl Family for Poisson {
    family_boilerplate!(Poisson, "Poisson", [rate]);

    fn support(&self) -> Support {
        let ctx = self.context();
        // Rate 0 (which only the unchecked constructor accepts) is the
        // point mass at 0.
        let hi = proved_zero(&self.rate).then(|| ctx.zero());
        Support::integers(&ctx, Some(ctx.zero()), hi)
    }

    // λᵏ e^{−λ}/k!, for numeric k and λ whose λᵏ approaches the exponent
    // range as exp(k ln λ − λ − ln Γ(k + 1)) (`ln_kept`, `loggamma`): up to
    // 0.56 the mass of Poisson(10¹⁸) at 10¹⁸ (4·10⁻¹⁰) was refused, λᵏ
    // overflowing.
    fn density(&self, k: &Ex) -> Ex {
        if power_beyond_range(&self.rate, k) {
            let ctx = self.context();
            return (k * ln_kept(&self.rate) - &self.rate - (k + ctx.one()).log_gamma()).exp();
        }
        self.rate.pow(k) * (-&self.rate).exp() / k.factorial()
    }

    fn mean(&self) -> Option<Ex> {
        Some(self.rate.clone())
    }

    fn variance(&self) -> Option<Ex> {
        Some(self.rate.clone())
    }

    // Factorial moments E[X^{(k)}] = λᵏ (Touchard polynomial
    // E[Xⁿ] = Σ_k S(n, k) λᵏ).
    fn raw_moment(&self, n: u32) -> Option<Ex> {
        raw_moment_from_factorial_moments(n, &self.context(), |k| self.rate.powi(i64::from(k)))
    }

    // Γ(⌊k⌋+1, λ) / ⌊k⌋!
    fn cdf(&self, k: &Ex) -> Option<Ex> {
        let kf = k.floor();
        Some(self.rate.uppergamma(&(&kf + self.context().one())) / kf.factorial())
    }

    // γ(⌊k⌋+1, λ) / ⌊k⌋! (the Poisson–gamma duality `P(X > k) = P(G ≤ λ)`,
    // `G ~ Gamma(k + 1, 1)`); `eval` keeps `γ` where its closed form
    // `k! − Γ(k+1, λ)` would cancel — for a rational λ.  At an irrational
    // λ it folds, and the difference loses its digits once it cancels
    // beyond `evalf`'s budget (Poisson(π·10⁻¹⁰).sf(10) does not evaluate);
    // no elementary form avoids that, so the fold's guard has to.
    fn sf(&self, k: &Ex) -> Option<Ex> {
        let kf = k.floor();
        Some(self.rate.lowergamma(&(&kf + self.context().one())) / kf.factorial())
    }

    // exp(λ(eᵗ − 1))
    fn mgf(&self, t: &Ex) -> Option<Ex> {
        Some((&self.rate * (t.exp() - self.context().one())).exp())
    }

    // Knuth's multiplication method below λ = 30, Hörmann's PTRS above
    // (see `sample::poisson`).
    fn sampler(&self) -> Option<Result<Sampler, SymplexError>> {
        Some(
            sampler_positive(&self.rate, "the rate").map(|lambda| -> Sampler {
                Box::new(move |rng: &mut Rng| sample::poisson(rng, lambda))
            }),
        )
    }
}

/// `Geometric(p)`: the number of trials up to and including the first
/// success, `P(X = k) = (1−p)^{k−1} p` on `1..∞` (SymPy's convention).
#[derive(Clone, Debug, PartialEq)]
pub struct Geometric {
    /// Success probability `p ∈ (0, 1]`.
    pub p: Ex,
}

impl Family for Geometric {
    family_boilerplate!(Geometric, "Geometric", [p]);

    fn support(&self) -> Support {
        let ctx = self.context();
        let hi = proved_one(&self.p).then(|| ctx.one());
        Support::integers(&ctx, Some(ctx.one()), hi)
    }

    fn density(&self, k: &Ex) -> Ex {
        let ctx = self.context();
        (ctx.one() - &self.p).pow(&(k - ctx.one())) * &self.p
    }

    // 1/p
    fn mean(&self) -> Option<Ex> {
        Some((self.context().one() / &self.p).simplify())
    }

    // (1−p)/p²
    fn variance(&self) -> Option<Ex> {
        Some(((self.context().one() - &self.p) / self.p.powi(2)).simplify())
    }

    fn raw_moment(&self, n: u32) -> Option<Ex> {
        moment_from_mgf(|t| Family::mgf(self, t), n, &self.context())
    }

    // 1 − (1−p)^{⌊k⌋}
    fn cdf(&self, k: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some(ctx.one() - (ctx.one() - &self.p).pow(&k.floor()))
    }

    // 1 − e^{−y} with y = −⌊k⌋ ln(1−p) = 2⌊k⌋ atanh(p/(2−p))
    // (`one_minus_exp_neg`; scipy: `-expm1(log1p(-p)*k)`): for a tiny p
    // the classic 1 − (1−p)^⌊k⌋ is a difference of two numbers next to 1,
    // exact only for a rational p (Geometric(π·10⁻¹⁰⁰).cdf(5) was 0).
    fn cdf_lower(&self, k: &Ex) -> Option<Ex> {
        // For p = 1 the logarithm is infinite (`∞·0` at k = 0); the classic
        // form `1 − 0^⌊k⌋` is exact.
        if proved_one(&self.p) {
            return self.cdf(k);
        }
        let ctx = self.context();
        let z = &self.p / (ctx.int(2) - &self.p);
        Some(one_minus_exp_neg(&(ctx.int(2) * k.floor() * z.atanh())))
    }

    // (1−p)^{⌊k⌋}
    fn sf(&self, k: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some((ctx.one() - &self.p).pow(&k.floor()))
    }

    // p eᵗ / (1 − (1−p) eᵗ)
    fn mgf(&self, t: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some(&self.p * t.exp() / (ctx.one() - (ctx.one() - &self.p) * t.exp()))
    }

    // (1−p) eᵗ < 1, i.e. t < −ln(1−p); every t for p = 1.
    fn mgf_domain(&self) -> Option<Interval<Ex>> {
        geometric_tail_domain(&self.p)
    }

    // (−(1−p) ln(1−p) − p ln p) / p (scipy's `geom.entropy`; 0 for p = 1).
    // The generic −E[ln f] stayed an infinite sum `evalf` cannot bound.
    fn entropy(&self) -> Option<Ex> {
        let ctx = self.context();
        let q = ctx.one() - &self.p;
        if Truth::from(q.is_zero()).is_true() {
            return Some(ctx.zero());
        }
        Some((-(&q * q.ln()) - &self.p * self.p.ln()) / &self.p)
    }

    // Inverse transform in closed form: `⌊ln U / ln(1−p)⌋` counts the
    // failures before the first success (`P(≥ j) = (1−p)ʲ`), so the trial
    // count is one more.  `U ∈ (0, 1]`; `p = 1` gives `ln 0 = −∞` in the
    // denominator and the constant 1.
    fn sampler(&self) -> Option<Result<Sampler, SymplexError>> {
        Some(
            sampler_probability(&self.p, "the success probability").map(|p| -> Sampler {
                let ln_q = (-p).ln_1p();
                Box::new(move |rng: &mut Rng| {
                    (sample::positive_uniform(rng).ln() / ln_q).floor() + 1.0
                })
            }),
        )
    }
}

/// `NegativeBinomial(r, p)`: the number of failures before the `r`-th
/// success, `P(X = k) = C(k+r−1, k) pʳ (1−p)ᵏ` on `0..∞` (SymPy's
/// convention).
#[derive(Clone, Debug, PartialEq)]
pub struct NegativeBinomial {
    /// Number of successes `r > 0`.
    pub r: Ex,
    /// Success probability `p ∈ (0, 1)`.
    pub p: Ex,
}

impl Family for NegativeBinomial {
    family_boilerplate!(NegativeBinomial, "NegativeBinomial", [r, p]);

    fn support(&self) -> Support {
        let ctx = self.context();
        let hi = proved_one(&self.p).then(|| ctx.zero());
        Support::integers(&ctx, Some(ctx.zero()), hi)
    }

    fn density(&self, k: &Ex) -> Ex {
        let ctx = self.context();
        (k + &self.r - ctx.one()).binomial(k) * self.p.pow(&self.r) * (ctx.one() - &self.p).pow(k)
    }

    // r(1−p)/p
    fn mean(&self) -> Option<Ex> {
        Some((&self.r * (self.context().one() - &self.p) / &self.p).simplify())
    }

    // r(1−p)/p²
    fn variance(&self) -> Option<Ex> {
        Some((&self.r * (self.context().one() - &self.p) / self.p.powi(2)).simplify())
    }

    fn raw_moment(&self, n: u32) -> Option<Ex> {
        moment_from_mgf(|t| Family::mgf(self, t), n, &self.context())
    }

    // (p / (1 − (1−p) eᵗ))ʳ
    fn mgf(&self, t: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some((&self.p / (ctx.one() - (ctx.one() - &self.p) * t.exp())).pow(&self.r))
    }

    // t < −ln(1−p), as for the geometric tail.
    fn mgf_domain(&self) -> Option<Interval<Ex>> {
        geometric_tail_domain(&self.p)
    }

    // P(X > k) = I_{1−p}(⌊k⌋ + 1, r) (from P(X ≤ k) = I_p(r, k + 1)), for
    // any real r > 0.  The family has no closed CDF on purpose (see
    // `quantile_f64`'s lattice walk); this measures an upper tail that
    // the generic route left as an unevaluable infinite sum.
    fn sf(&self, k: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some(
            (ctx.one() - &self.p)
                .betainc_regularized(&(k.floor() + ctx.one()), &self.r, &ctx.zero())
                .eval(),
        )
    }

    // Poisson–Gamma mixture: X | Λ ~ Poisson(Λ) with Λ ~ Gamma(r, (1−p)/p)
    // is NegativeBinomial(r, p) (mean r(1−p)/p, variance r(1−p)/p²), for
    // any real r > 0.
    fn sampler(&self) -> Option<Result<Sampler, SymplexError>> {
        Some(self.build_sampler())
    }
}

impl NegativeBinomial {
    fn build_sampler(&self) -> Result<Sampler, SymplexError> {
        let r = sampler_positive(&self.r, "the number of successes")?;
        let p = sampler_probability(&self.p, "the success probability")?;
        let scale = (1.0 - p) / p;
        Ok(Box::new(move |rng: &mut Rng| {
            let lambda = scale * sample::standard_gamma(rng, r);
            sample::poisson(rng, lambda)
        }))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Hypergeometric, DiscreteUniform
// ═══════════════════════════════════════════════════════════════════════════

/// `Hypergeometric(N, m, n)`: the number of successes in `n` draws without
/// replacement from a population of `N` containing `m` successes,
/// `P(X = k) = C(m, k) C(N−m, n−k) / C(N, n)` on `max(0, n+m−N) ..= min(n, m)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hypergeometric {
    /// Population size `N`.
    pub population: Ex,
    /// Number of successes `m ≤ N` in the population.
    pub successes: Ex,
    /// Number of draws `n ≤ N`.
    pub draws: Ex,
}

impl Family for Hypergeometric {
    family_boilerplate!(
        Hypergeometric,
        "Hypergeometric",
        [population, successes, draws]
    );

    // max(0, n+m−N) ..= min(n, m); numeric parameters fold the max/min.
    fn support(&self) -> Support {
        let ctx = self.context();
        let zero = ctx.zero();
        Support::integers(
            &ctx,
            Some(
                zero.max_with(&(&self.draws + &self.successes - &self.population))
                    .simplify(),
            ),
            Some(self.draws.min_with(&self.successes).simplify()),
        )
    }

    fn density(&self, k: &Ex) -> Ex {
        self.successes.binomial(k)
            * (&self.population - &self.successes).binomial(&(&self.draws - k))
            / self.population.binomial(&self.draws)
    }

    // −Σ_k P(k) ln P(k), left as the finite `Sum` for numeric parameters
    // whose support has more than 64 atoms: the generic route sums the
    // masses exactly and merges their logarithms (more than a minute at
    // the 448 atoms of Hypergeometric(4196, 3749, 3300), up to 0.58);
    // `evalf` sums the `Sum` term by term, a long one over a window around
    // the mode.  Below 64 atoms, the generic exact value.
    fn entropy(&self) -> Option<Ex> {
        let big_n = numeric(&self.population)?;
        let (m, n) = (numeric(&self.successes)?, numeric(&self.draws)?);
        if !(big_n.is_integer() && m.is_integer() && n.is_integer()) {
            return None;
        }
        let lo = (&n + &m - &big_n).max(Q::zero());
        let hi = n.min(m);
        if &hi - &lo <= Q::from_integer(64.into()) {
            return None;
        }
        let ctx = self.context();
        let k = fresh_index(&ctx, &[&self.population, &self.successes, &self.draws]);
        let mass = self.density(&k);
        Some(Ex::symbolic_sum(
            &(-mass.ln() * &mass),
            &k,
            &ctx.from_ratio(lo),
            &ctx.from_ratio(hi),
        ))
    }

    // nm/N
    // n m / N; the empty population (N = 0, so n = m = 0) is the point mass
    // at 0, where the formula is 0/0 (NaN up to 0.56).
    fn mean(&self) -> Option<Ex> {
        if numeric(&self.population).is_some_and(|q| q.is_zero()) {
            return Some(self.context().zero());
        }
        Some((&self.draws * &self.successes / &self.population).simplify())
    }

    // n (m/N) ((N−m)/N) ((N−n)/(N−1)); 0 for a population of one, whose
    // only draw is determined (the formula is 0/0 there, and up to 0.56
    // the variance of Hypergeometric(1, 1, 1) was NaN).
    fn variance(&self) -> Option<Ex> {
        if numeric(&self.population).is_some_and(|q| q <= Q::one()) {
            return Some(self.context().zero());
        }
        let (n, m, big_n) = (&self.draws, &self.successes, &self.population);
        if numeric(big_n).is_some_and(|v| v.is_one()) {
            return Some(self.context().zero());
        }
        Some(
            (n * (m / big_n)
                * ((big_n - m) / big_n)
                * ((big_n - n) / (big_n - self.context().one())))
            .simplify(),
        )
    }

    // Factorial moments E[X^{(k)}] = n^{(k)} m^{(k)} / N^{(k)}: 0 once k
    // exceeds a numeric n or m (X ≤ min(n, m)), where the ratio can be 0/0.
    fn raw_moment(&self, n: u32) -> Option<Ex> {
        raw_moment_from_factorial_moments(n, &self.context(), |k| {
            let kq = Q::from_integer(k.into());
            if [&self.draws, &self.successes]
                .iter()
                .any(|e| numeric(e).is_some_and(|q| q < kq))
            {
                return self.context().zero();
            }
            falling_factorial(&self.draws, k) * falling_factorial(&self.successes, k)
                / falling_factorial(&self.population, k)
        })
    }

    // Σ_{j ≤ ⌊k⌋} C(m, j) C(N−m, n−j) / C(N, n) for a numeric N, m, n and
    // k, exactly ([`hypergeometric_mass`]); otherwise the generic route (the
    // sum by `summation`).  Up to 0.57 every tail was that sum, evaluated
    // term by term from three binomials each: one value of
    // `Hypergeometric(30000, 9375, 28125).cdf` took 3.7 s, `sf(9300)` 26 s,
    // and the quantile search, which probes the tail some twenty times,
    // 7 s at the median and minutes at `10⁻³⁰⁰` (a fuzz_stats timeout).
    fn cdf(&self, k: &Ex) -> Option<Ex> {
        let (shape, k) = self.numeric_at(k)?;
        let ctx = self.context();
        let (lo, hi) = (shape.lowest(), shape.highest());
        if k < BigInt::from(lo) {
            return Some(ctx.zero());
        }
        if k >= BigInt::from(hi) {
            return Some(ctx.one());
        }
        let to = u64::try_from(k).ok()?;
        hypergeometric_mass(&shape, lo, to).map(|mass| ctx.from_ratio(mass))
    }

    // Σ_{j > ⌊k⌋}: the upper sum itself, as exact as the lower one.
    fn sf(&self, k: &Ex) -> Option<Ex> {
        let (shape, k) = self.numeric_at(k)?;
        let ctx = self.context();
        let (lo, hi) = (shape.lowest(), shape.highest());
        if k < BigInt::from(lo) {
            return Some(ctx.one());
        }
        if k >= BigInt::from(hi) {
            return Some(ctx.zero());
        }
        let from = u64::try_from(k).ok()?.checked_add(1)?;
        hypergeometric_mass(&shape, from, hi).map(|mass| ctx.from_ratio(mass))
    }
}

impl Hypergeometric {
    /// The parameters and `⌊k⌋` when all four are numeric and the
    /// parameters are counts with `m ≤ N` and `n ≤ N`.
    fn numeric_at(&self, k: &Ex) -> Option<(HypergeometricShape, BigInt)> {
        let count = |e: &Ex| -> Option<u64> {
            let q = numeric(e)?;
            if !q.is_integer() {
                return None;
            }
            u64::try_from(q.to_integer()).ok()
        };
        let shape = HypergeometricShape {
            population: count(&self.population)?,
            successes: count(&self.successes)?,
            draws: count(&self.draws)?,
        };
        if shape.successes > shape.population || shape.draws > shape.population {
            return None;
        }
        let k = numeric(k)?.floor().to_integer();
        Some((shape, k))
    }
}

/// The parameters of a hypergeometric law as counts, `m ≤ N` and `n ≤ N`.
#[derive(Clone, Copy, Debug)]
struct HypergeometricShape {
    /// Population size `N`.
    population: u64,
    /// Successes `m` in the population.
    successes: u64,
    /// Draws `n`.
    draws: u64,
}

impl HypergeometricShape {
    /// The failures in the population, `N − m`.
    fn failures(&self) -> u64 {
        self.population - self.successes
    }

    /// The least value, `max(0, n + m − N)`.
    fn lowest(&self) -> u64 {
        self.draws.saturating_sub(self.failures())
    }

    /// The greatest value, `min(n, m)`.
    fn highest(&self) -> u64 {
        self.draws.min(self.successes)
    }
}

/// `C(top, r)` by the product `Π (top − i)/(i + 1)`, each quotient exact,
/// over the shorter of `r` and `top − r` factors.  `0` for `r > top`.
fn binomial_coefficient(top: u64, r: u64) -> BigInt {
    if r > top {
        return BigInt::zero();
    }
    let r = r.min(top - r);
    let mut c = BigInt::one();
    for i in 0..r {
        c *= top - i;
        c /= i + 1;
    }
    c
}

/// `Σ_{j=a}^{b} C(m, j) C(N−m, n−j) / C(N, n)` exactly (`a`, `b` clipped to
/// the support `lo..=hi`): the integer terms `T_j = C(m, j) C(N−m, n−j)` by
/// the recurrence `T_{j+1} = T_j·(m − j)(n − j) / ((j + 1)(N − m − n + j + 1))`
/// — each step a product and an exact quotient by small factors — from
/// `T_lo`, which is one binomial (`C(N−m, n)` at `lo = 0`, `C(m, lo)` where
/// the draws exhaust the failures), over the one denominator `C(N, n)`,
/// the sum of every `T_j` (Vandermonde).  The law is symmetric in the
/// successes and the draws — `C(m, j) C(N−m, n−j)/C(N, n) = C(n, j) C(N−n,
/// m−j)/C(N, m)` — and the smaller of the two denominators is taken (a few
/// marked items in a large population keep a small `C(N, m)` whatever the
/// number of draws).  As [`binomial_mass`] does for a
/// binomial; `None` past its bounds ([`BINOMIAL_MASS_MAX_BITS`] for
/// the denominator, [`BINOMIAL_MASS_BUDGET`] for the steps), where the
/// generic route keeps the sum symbolic.
fn hypergeometric_mass(shape: &HypergeometricShape, a: u64, b: u64) -> Option<Q> {
    let big_n = shape.population;
    let (lo, hi) = (shape.lowest(), shape.highest());
    let (a, b) = (a.max(lo), b.min(hi));
    if a > b {
        return Some(Q::zero());
    }
    // `n`: the one of the successes and the draws with the smaller
    // `C(N, ·)`; `m` the other.  The support is the same.
    let across = |x: u64| x.min(big_n - x);
    let (m, n) = if across(shape.successes) < across(shape.draws) {
        (shape.draws, shape.successes)
    } else {
        (shape.successes, shape.draws)
    };
    // C(N, n) ≤ (e·N/r)^r for r = min(n, N − n), and e·N/r < 4·⌈N/r⌉: at
    // most r·(2 + ⌈log₂⌈N/r⌉⌉) bits, which bounds every term too.
    let r = across(n);
    let size = if r == 0 {
        1
    } else {
        let ratio = big_n.div_ceil(r);
        let log = u64::from(u64::BITS - (ratio - 1).leading_zeros());
        r.saturating_mul(log + 2)
    };
    let failures = big_n - m;
    // The steps: the first term's binomial, the walk to `b`, `C(N, n)`.
    let first = if lo == 0 {
        n.min(failures - n)
    } else {
        lo.min(m - lo)
    };
    let steps = first.saturating_add(b - lo).saturating_add(r).max(1);
    if size > BINOMIAL_MASS_MAX_BITS || steps.saturating_mul(size) > BINOMIAL_MASS_BUDGET {
        return None;
    }
    let mut term = if lo == 0 {
        binomial_coefficient(failures, n)
    } else {
        binomial_coefficient(m, lo)
    };
    // N − m − n + j + 1 = j + 1 − lo + (N − m − n)⁺: one of `lo` and
    // `(N − m − n)⁺` is 0.
    let spare = failures.saturating_sub(n);
    let mut acc = BigInt::zero();
    for j in lo..=b {
        if j >= a {
            acc += &term;
        }
        if j == b {
            break;
        }
        let num = u128::from(m - j) * u128::from(n - j);
        let den = u128::from(j + 1) * (u128::from(j + 1 - lo) + u128::from(spare));
        term *= num;
        term /= den;
    }
    Some(Q::new(acc, binomial_coefficient(big_n, n)))
}

/// The smallest `k` of the support with `F(k) ≥ level` (`upper` false) or
/// `S(k) ≤ level` (`upper` true), for a level in `[0, 1]`, decided in
/// integers in one pass: with `T_j = C(m, j) C(N−m, n−j)` and `C(N, n) =
/// Σ T_j`, both conditions read `Σ_{j ≤ k} T_j ≥ Θ` for the integer
/// `Θ = ⌈level·C(N, n)⌉` (lower) or `⌈(1 − level)·C(N, n)⌉` (upper:
/// `C(N, n) − Σ_{j ≤ k} T_j ≤ level·C(N, n)`), the level the exact rational
/// it is.  The terms move by the recurrence of [`hypergeometric_mass`]
/// from `T_lo`, in two exact steps (`C(m, j)·(m − j)/(j + 1)` and
/// `C(N−m, n−j)·(n − j)/(N − m − n + j + 1)` are binomials), so every
/// factor is one machine word.  No rational is formed and nothing is
/// reduced.  Up to 0.60.1 each probe of the quantile search formed the
/// two tails at its point as reduced rationals — `C(N, n)`, the first
/// term and the walk again each time: `Hypergeometric(90000, 36562,
/// 78750)` took 1.2 s at `p = 0.3` and 8.5 s at `q = 10⁻³⁰⁰`.
///
/// The same for the law truncated to `first..=last` (clipped to the
/// support): its conditions read `Σ_{first ≤ j ≤ k} T_j ≥ ⌈share·W⌉` with
/// `W = Σ_{first ≤ j ≤ last} T_j` in place of `C(N, n)`, which a first
/// pass over the terms up to `last` sums (`C(N, n)` cancels and is not
/// formed).
///
/// `None` past the bounds of [`hypergeometric_mass`] (the size of `C(N,
/// n)`, and the steps: the first term, `C(N, n)`, and the whole support
/// twice), where the search probes the windowed sums of `evalf`; `None`
/// for an empty window.
fn hypergeometric_quantile(
    shape: &HypergeometricShape,
    level: &Q,
    upper: bool,
    first: u64,
    last: u64,
) -> Option<u64> {
    let big_n = shape.population;
    let (lo, hi) = (shape.lowest(), shape.highest());
    let (from, to) = (first.max(lo), last.min(hi));
    if level < &Q::zero() || level > &Q::one() || from > to {
        return None;
    }
    let across = |x: u64| x.min(big_n - x);
    let (m, n) = if across(shape.successes) < across(shape.draws) {
        (shape.draws, shape.successes)
    } else {
        (shape.successes, shape.draws)
    };
    let r = across(n);
    let size = if r == 0 {
        1
    } else {
        let ratio = big_n.div_ceil(r);
        let log = u64::from(u64::BITS - (ratio - 1).leading_zeros());
        r.saturating_mul(log + 2)
    };
    let failures = big_n - m;
    let first_steps = if lo == 0 {
        n.min(failures - n)
    } else {
        lo.min(m - lo)
    };
    let steps = first_steps
        .saturating_add((hi - lo).saturating_mul(2))
        .saturating_add(r)
        .max(1);
    if size > BINOMIAL_MASS_MAX_BITS || steps.saturating_mul(size) > BINOMIAL_MASS_BUDGET {
        return None;
    }
    let spare = failures.saturating_sub(n);
    // T_j → T_{j+1}, each quotient exact.
    let advance = |term: &mut BigInt, j: u64| {
        *term *= m - j;
        *term /= j + 1;
        *term *= n - j;
        *term /= j + 1 - lo + spare;
    };
    let lowest_term = if lo == 0 {
        binomial_coefficient(failures, n)
    } else {
        binomial_coefficient(m, lo)
    };
    // The term at `from` and the sum `W` of the window.
    let (mut term, window) = if from == lo && to == hi {
        (lowest_term, binomial_coefficient(big_n, n))
    } else {
        let mut term = lowest_term;
        let mut at_from = None;
        let mut window = BigInt::zero();
        for j in lo..=to {
            if j == from {
                at_from = Some(term.clone());
            }
            if j >= from {
                window += &term;
            }
            if j < to {
                advance(&mut term, j);
            }
        }
        (at_from?, window)
    };
    let share = if upper {
        Q::one() - level
    } else {
        level.clone()
    };
    // ⌈share·W⌉.
    let scaled = &window * share.numer();
    let (quotient, remainder) = (&scaled / share.denom(), &scaled % share.denom());
    let threshold = if remainder.is_zero() {
        quotient
    } else {
        quotient + BigInt::one()
    };
    let mut acc = BigInt::zero();
    for j in from..=to {
        acc += &term;
        if acc >= threshold || j == to {
            return Some(j);
        }
        advance(&mut term, j);
    }
    Some(to)
}

impl Hypergeometric {
    /// The quantile of the law truncated to the integers `first..=last`
    /// (the whole support for the law itself) at a lower level (`upper`
    /// false: the smallest `k` with `P(X ≤ k) ≥ level`) or an upper one
    /// (the smallest `k` with `P(X > k) ≤ level`) by
    /// [`hypergeometric_quantile`], exact; `None` for parameters that are
    /// not counts below `2⁵³`, ends that are not integers, a level outside
    /// `[0, 1]`, or a law past the bounds of the exact sums.
    pub(super) fn exact_quantile(
        &self,
        level: f64,
        upper: bool,
        first: f64,
        last: f64,
    ) -> Option<f64> {
        let (shape, _) = self.numeric_at(&self.context().zero())?;
        if shape.population >= 1 << 53 || first.trunc() != first || last.trunc() != last {
            return None;
        }
        let level = Q::from_float(level)?;
        let (first, last) = (
            num_traits::ToPrimitive::to_u64(&first.max(0.0))?,
            num_traits::ToPrimitive::to_u64(&last)?,
        );
        let k = hypergeometric_quantile(&shape, &level, upper, first, last)?;
        num_traits::ToPrimitive::to_f64(&k)
    }
}

/// `DiscreteUniform(a, b)`: `P(X = k) = 1/(b−a+1)` on the integers `a..=b`.
/// `Die(s)` is `DiscreteUniform(1, s)`.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscreteUniform {
    /// Lowest value `a`.
    pub a: Ex,
    /// Highest value `b ≥ a`.
    pub b: Ex,
}

impl Family for DiscreteUniform {
    family_boilerplate!(DiscreteUniform, "DiscreteUniform", [a, b]);

    fn support(&self) -> Support {
        Support::integers(&self.context(), Some(self.a.clone()), Some(self.b.clone()))
    }

    fn density(&self, _k: &Ex) -> Ex {
        let ctx = self.context();
        ctx.one() / (&self.b - &self.a + ctx.one())
    }

    // (a+b)/2
    fn mean(&self) -> Option<Ex> {
        Some(((&self.a + &self.b) / self.context().int(2)).simplify())
    }

    // ((b−a+1)² − 1)/12
    fn variance(&self) -> Option<Ex> {
        let ctx = self.context();
        Some((((&self.b - &self.a + ctx.one()).powi(2) - ctx.one()) / ctx.int(12)).simplify())
    }

    // Σ_{k=a}^{b} kⁿ/(b−a+1) is a Faulhaber sum the generic summation closes.

    // (⌊k⌋ − a + 1)/(b − a + 1)
    fn cdf(&self, k: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some((k.floor() - &self.a + ctx.one()) / (&self.b - &self.a + ctx.one()))
    }

    // (e^{at} − e^{(b+1)t}) / ((b−a+1)(1 − eᵗ))
    fn mgf(&self, t: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some(
            ((&self.a * t).exp() - ((&self.b + ctx.one()) * t).exp())
                / ((&self.b - &self.a + ctx.one()) * (ctx.one() - t.exp())),
        )
    }

    // Smallest k in a..=b with (k − a + 1)/(b − a + 1) ≥ p: a + ⌈p (b − a + 1)⌉ − 1.
    fn quantile(&self, p: &Ex) -> Option<Ex> {
        let ctx = self.context();
        Some((&self.a + (p * (&self.b - &self.a + ctx.one())).ceiling() - ctx.one()).simplify())
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Parameters
// ═══════════════════════════════════════════════════════════════════════════

// `check` is the one predicate on a family's parameters: the error says why
// they are those of no law, and is given only when that is proved.  The
// `try_` constructor returns it; a law of the plain constructor remembers it
// ([`Distribution`]).  A new family is entered in `family::check_parameters`.

impl Bernoulli {
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        require_probability(&self.p, "the success probability")
    }
}

impl Binomial {
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        require_count(&self.n, "the number of trials")?;
        require_probability(&self.p, "the success probability")
    }
}

impl Geometric {
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        require_probability_positive(&self.p, "the success probability", true)
    }
}

impl Hypergeometric {
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        require_count(&self.population, "the population size")?;
        require_count(&self.successes, "the number of successes")?;
        require_count(&self.draws, "the number of draws")?;
        require_le(
            &self.successes,
            &self.population,
            "the number of successes must not exceed the population",
        )?;
        require_le(
            &self.draws,
            &self.population,
            "the number of draws must not exceed the population",
        )
    }
}

impl DiscreteUniform {
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        require_integer(&self.a, "the lowest value")?;
        require_integer(&self.b, "the highest value")?;
        require_le(
            &self.a,
            &self.b,
            "the lowest value must not exceed the highest",
        )
    }
}

impl Poisson {
    /// Rate 0 is the point mass at 0 (scipy: `poisson.pmf(0, 0) = 1`),
    /// which `try_poisson` refuses as documented.
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        super::continuous::require_nonnegative(&self.rate, "the rate")
    }
}

impl NegativeBinomial {
    /// `p = 1` is the point mass at 0 (scipy: `nbinom.pmf(0, r, 1) = 1`),
    /// which `try_negative_binomial` refuses as documented.
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        super::continuous::require_positive(&self.r, "the number of successes")?;
        require_probability_positive(&self.p, "the success probability", true)
    }
}

impl Finite {
    pub(super) fn check(&self) -> Result<(), SymplexError> {
        let table = &self.table;
        if table.is_empty() {
            return Err(invalid("a finite distribution needs at least one value"));
        }
        let mut total = Q::zero();
        let mut all_numeric = true;
        for (v, p) in table {
            super::continuous::require_finite(v, "a value")?;
            super::continuous::require_finite(p, "a probability")?;
            match p.as_rational().or_else(|| p.eval().as_rational()) {
                Some(q) => {
                    if q < Q::zero() {
                        return Err(invalid(format!("probability of `{v}` is negative: `{p}`")));
                    }
                    total += q;
                }
                None => {
                    if constant(p) && proved_negative(p) {
                        return Err(invalid(format!("probability of `{v}` is negative: `{p}`")));
                    }
                    all_numeric = false;
                }
            }
        }
        if all_numeric && total != Q::one() {
            return Err(invalid(format!("the probabilities sum to {total}, not 1")));
        }
        // Symbol-free masses that are not all rational (`√2/2`, `1 − √2/2`):
        // their sum is decided by the zero test.
        if !all_numeric && table.iter().all(|(_, p)| constant(p)) {
            let mut sum = self.ctx.zero();
            for (_, p) in table {
                sum += p;
            }
            if Truth::from((sum - 1).is_zero()).is_false() {
                return Err(invalid("the probabilities do not sum to 1"));
            }
        }
        match self.listed_twice() {
            Some(v) => Err(invalid(format!("the value `{v}` is listed twice"))),
            None => Ok(()),
        }
    }

    /// The first value that another entry of the table repeats, if that is
    /// proved.  Rational values are told apart by their index; of the others
    /// only those whose certified `f64` do not tell them apart are compared.
    fn listed_twice(&self) -> Option<&Ex> {
        let table = &self.table;
        if let Some(ix) = self.lookups()
            && let Some(by_rational) = &ix.by_rational
        {
            if by_rational.len() == table.len() {
                return None;
            }
            let mut count: std::collections::HashMap<Q, usize> =
                std::collections::HashMap::with_capacity(by_rational.len());
            for q in table.iter().filter_map(|(v, _)| v.as_rational()) {
                *count.entry(q).or_default() += 1;
            }
            return table
                .iter()
                .find(|(v, _)| v.as_rational().is_some_and(|q| count.get(&q) > Some(&1)))
                .map(|(v, _)| v);
        }
        let at = self.values_f64()?;
        // The certified `f64` of a value, when it can tell values apart: a
        // normal double, or the number 0 itself.
        let key = |i: usize| {
            let v = &table.get(i)?.0;
            let exact_zero = || v.as_rational().is_some_and(|q| q.is_zero());
            at.get(i)?.filter(|f| f.is_normal() || exact_zero())
        };
        let apart = |i: usize, j: usize| {
            super::wrappers::certified_apart(key(i), key(j))
                || matches!((key(i), key(j)), (Some(a), Some(b)) if (a == 0.0) != (b == 0.0))
        };
        // Two different symbols are two values; the comparison of formulas
        // would try them at numbers first.
        let same = |i: usize, j: usize| match (table.get(i), table.get(j)) {
            (Some((v, _)), Some((w, _))) => {
                v == w
                    || !(v.as_symbol().is_some() && w.as_symbol().is_some())
                        && Truth::from(v.equals(w)).is_true()
            }
            _ => false,
        };
        let (mut placed, unplaced): (Vec<usize>, Vec<usize>) =
            (0..table.len()).partition(|&i| key(i).is_some());
        placed.sort_by(|&i, &j| {
            key(i)
                .partial_cmp(&key(j))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut repeated: Vec<usize> = Vec::new();
        for (n, &j) in placed.iter().enumerate() {
            let near = placed.iter().take(n).rev().take_while(|&&i| !apart(i, j));
            repeated.extend(near.filter(|&&i| same(i, j)).map(|&i| i.min(j)));
        }
        for (n, &j) in unplaced.iter().enumerate() {
            let others = unplaced.iter().take(n).chain(&placed);
            repeated.extend(others.filter(|&&i| same(i, j)).map(|&i| i.min(j)));
        }
        repeated
            .into_iter()
            .min()
            .and_then(|i| table.get(i))
            .map(|(v, _)| v)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Constructors
// ═══════════════════════════════════════════════════════════════════════════

impl Distribution {
    /// A finite distribution from an explicit `(value, probability)` table
    /// in `ctx`.  SymPy: `FiniteRV('X', {v: p, …})`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the table is empty, a numeric
    /// probability is negative, two numeric values coincide, or all
    /// probabilities are numeric and do not sum to exactly `1`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::{Distribution, RandomVariable};
    ///
    /// let ctx = Context::new();
    /// // A loaded coin: heads (1) with probability 2/3.
    /// let coin = Distribution::try_finite(&ctx, vec![
    ///     (ctx.int(1), ctx.rational(2, 3)),
    ///     (ctx.int(0), ctx.rational(1, 3)),
    /// ])?;
    /// let c = RandomVariable::new(&ctx, "C", coin);
    /// assert_eq!(c.mean(), ctx.rational(2, 3));
    /// assert_eq!(c.variance(), ctx.rational(2, 9));
    /// assert_eq!(c.probability(&c.symbol().eq_expr(&ctx.int(1)))?, ctx.rational(2, 3));
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn try_finite(ctx: &Context, table: Vec<(Ex, Ex)>) -> Result<Distribution, SymplexError> {
        Distribution::checked(Finite::new(ctx, table))
    }

    /// A finite distribution from a table without validation (see
    /// [`try_finite`](Self::try_finite)).
    pub fn finite(ctx: &Context, table: Vec<(Ex, Ex)>) -> Distribution {
        Distribution::from_family(Finite::new(ctx, table))
    }

    /// `Bernoulli(p)`.  SymPy: `Bernoulli('X', p)`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `p` is a number outside `[0, 1]`.
    pub fn try_bernoulli(p: Ex) -> Result<Distribution, SymplexError> {
        Distribution::checked(Bernoulli { p })
    }

    /// `Bernoulli(p)`; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_bernoulli`](Self::try_bernoulli)).
    pub fn bernoulli(p: Ex) -> Distribution {
        Distribution::from_family(Bernoulli { p })
    }

    /// `Binomial(n, p)`.  SymPy: `Binomial('X', n, p)`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `n` is a number that is not a
    /// non-negative integer or `p` a number outside `[0, 1]`.
    pub fn try_binomial(n: Ex, p: Ex) -> Result<Distribution, SymplexError> {
        Distribution::checked(Binomial { n, p })
    }

    /// `Binomial(n, p)`; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_binomial`](Self::try_binomial)).
    pub fn binomial(n: Ex, p: Ex) -> Distribution {
        Distribution::from_family(Binomial { n, p })
    }

    /// `Poisson(λ)` with rate `rate`.  SymPy: `Poisson('X', lamda)`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `rate` is a number `≤ 0`.
    pub fn try_poisson(rate: Ex) -> Result<Distribution, SymplexError> {
        super::continuous::require_positive(&rate, "the rate")?;
        Ok(Distribution::poisson(rate))
    }

    /// `Poisson(λ)`; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_poisson`](Self::try_poisson)).
    pub fn poisson(rate: Ex) -> Distribution {
        Distribution::from_family(Poisson { rate })
    }

    /// `Geometric(p)` on `1..∞` (trials up to the first success).  SymPy:
    /// `Geometric('X', p)`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `p` is a number outside `(0, 1]`.
    pub fn try_geometric(p: Ex) -> Result<Distribution, SymplexError> {
        Distribution::checked(Geometric { p })
    }

    /// `Geometric(p)`; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_geometric`](Self::try_geometric)).
    pub fn geometric(p: Ex) -> Distribution {
        Distribution::from_family(Geometric { p })
    }

    /// `NegativeBinomial(r, p)` on `0..∞` (failures before the `r`-th
    /// success).  SymPy: `NegativeBinomial('X', r, p)`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `r` is a number `≤ 0` or `p` a
    /// number outside `(0, 1)`.
    pub fn try_negative_binomial(r: Ex, p: Ex) -> Result<Distribution, SymplexError> {
        super::continuous::require_positive(&r, "the number of successes")?;
        require_probability_positive(&p, "the success probability", false)?;
        Ok(Distribution::negative_binomial(r, p))
    }

    /// `NegativeBinomial(r, p)`; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_negative_binomial`](Self::try_negative_binomial)).
    pub fn negative_binomial(r: Ex, p: Ex) -> Distribution {
        Distribution::from_family(NegativeBinomial { r, p })
    }

    /// `Hypergeometric(N, m, n)`: `draws` without replacement from a
    /// population of `population` with `successes` successes.  SymPy:
    /// `Hypergeometric('X', N, m, n)`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if a numeric parameter is not a
    /// non-negative integer, or `successes` / `draws` numerically exceed
    /// `population`.
    pub fn try_hypergeometric(
        population: Ex,
        successes: Ex,
        draws: Ex,
    ) -> Result<Distribution, SymplexError> {
        Distribution::checked(Hypergeometric {
            population,
            successes,
            draws,
        })
    }

    /// `Hypergeometric(N, m, n)`; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_hypergeometric`](Self::try_hypergeometric)).
    pub fn hypergeometric(population: Ex, successes: Ex, draws: Ex) -> Distribution {
        Distribution::from_family(Hypergeometric {
            population,
            successes,
            draws,
        })
    }

    /// `DiscreteUniform(a, b)` on the integers `a..=b`.  SymPy:
    /// `DiscreteUniform('X', range(a, b + 1))`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `a` or `b` is a non-integer
    /// number, or both are numbers with `a > b`.
    pub fn try_discrete_uniform(a: Ex, b: Ex) -> Result<Distribution, SymplexError> {
        Distribution::checked(DiscreteUniform { a, b })
    }

    /// `DiscreteUniform(a, b)`; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_discrete_uniform`](Self::try_discrete_uniform)).
    pub fn discrete_uniform(a: Ex, b: Ex) -> Distribution {
        Distribution::from_family(DiscreteUniform { a, b })
    }

    /// A fair die with `sides` faces: `DiscreteUniform(1, sides)`.  SymPy:
    /// `Die('X', sides)`.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `sides` is a number that is not
    /// a positive integer.
    pub fn try_die(sides: Ex) -> Result<Distribution, SymplexError> {
        require_integer(&sides, "the number of sides")?;
        super::continuous::require_positive(&sides, "the number of sides")?;
        Ok(Distribution::die(sides))
    }

    /// A fair die with `sides` faces; parameters proved to be those of no
    /// law give no number (see [`Distribution`] and
    /// [`try_die`](Self::try_die)).
    pub fn die(sides: Ex) -> Distribution {
        let one = sides.context().one();
        Distribution::from_family(DiscreteUniform { a: one, b: sides })
    }
}
