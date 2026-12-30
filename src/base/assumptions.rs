//! Mathematical property inference engine.
//!
//! This module implements a three-valued logic system for tracking
//! mathematical properties of expressions. Each property can be
//! `Some(true)` (known true), `Some(false)` (known false), or `None`
//! (unknown).
//!
//! The core data structures are:
//!
//! - [`Props`] — a bitflag set naming mathematical properties.
//! - [`Assumptions`] — a pair of `Props` sets (`known_true`, `known_false`)
//!   representing three-valued knowledge about an expression.
//! - [`AssumptionCache`] — a cache mapping `ExprId` → [`Assumptions`],
//!   with methods to query and compute properties.
//!
//! # Inference rules
//!
//! When a property is asserted, [`Assumptions::forward_chain`] applies
//! implication rules until a fixpoint is reached.  For example, asserting
//! `integer = true` immediately deduces `rational = true`, `real = true`,
//! `complex = true`, `finite = true` and `algebraic = true`.
//!
//! The rules are derived from the same mathematical ontology as SymPy's
//! assumption system, but compiled into bitmask operations for speed.
//!
//! # Sign properties and infinities
//!
//! `positive`, `negative`, `nonnegative` and `nonpositive` are *extended
//! real* notions: `oo` is positive and `-oo` is negative (SymPy's
//! `extended_positive` / `extended_negative`).  Consequently a sign
//! property alone implies `extended_real`, `nonzero` (for the strict ones)
//! and the negations of the opposite signs — but **not** `real`, `finite`
//! or `complex`.  Those follow from `extended_real ∧ finite → real`:
//!
//! | value  | positive | extended_real | finite | real  | complex | infinite |
//! |--------|----------|---------------|--------|-------|---------|----------|
//! | `1`    | true     | true          | true   | true  | true    | false    |
//! | `oo`   | true     | true          | false  | false | false   | true     |
//! | `-oo`  | false    | true          | false  | false | false   | true     |
//! | `zoo`  | false    | false         | false  | false | false   | true     |
//! | `I`    | false    | false         | true   | false | true    | false    |
//! | `nan`  | unknown  | unknown       | unknown| unknown | unknown | unknown |
//!
//! A symbol *declared* `Positive` (via `Context::symbol_with`, `sym!` or
//! `Ex::assume`) is nevertheless a finite positive number, as in SymPy:
//! [`Assumptions::normalize_declared`] adds `finite` to declared sets that
//! carry a sign unless finiteness was declared explicitly.  Declaring a
//! contradictory set panics.

use bitflags::bitflags;
use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};
use rustc_hash::FxHashMap;

use crate::base::arena::Arena;
use crate::base::func::{Constants, Func, Poles, RealOn};
use crate::base::node::{ExprId, ExprNode, SymbolId};
use crate::base::numeric::Q;
use crate::base::truth::Truth;

// ═══════════════════════════════════════════════════════════════════════════
// Props — property flags
// ═══════════════════════════════════════════════════════════════════════════

bitflags! {
    /// A set of mathematical properties.
    ///
    /// Used as both a "known true" mask and a "known false" mask inside
    /// [`Assumptions`].
    ///
    /// Every property is one that some part of the library reads.  Bits 0,
    /// 21 and 22 were `COMMUTATIVE`, `HERMITIAN` and `ANTIHERMITIAN` up to
    /// 0.61, which nothing read; they stay unused, so that the others keep
    /// their values.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Props: u32 {
        /// Element of ℂ.
        const COMPLEX         = 1 << 1;
        /// Element of ℝ.
        const REAL            = 1 << 2;
        /// Element of ℚ.
        const RATIONAL        = 1 << 3;
        /// Element of ℤ.
        const INTEGER         = 1 << 4;
        /// Root of a polynomial with rational coefficients.
        const ALGEBRAIC       = 1 << 5;
        /// Not algebraic (π, e, …).
        const TRANSCENDENTAL  = 1 << 6;
        /// Real but not rational.
        const IRRATIONAL      = 1 << 7;
        /// Pure imaginary (nonzero, real part is zero).
        const IMAGINARY       = 1 << 8;
        /// Strictly greater than zero.
        const POSITIVE        = 1 << 9;
        /// Strictly less than zero.
        const NEGATIVE        = 1 << 10;
        /// Greater than or equal to zero.
        const NONNEGATIVE     = 1 << 11;
        /// Less than or equal to zero.
        const NONPOSITIVE     = 1 << 12;
        /// Equal to zero.
        const ZERO            = 1 << 13;
        /// Not equal to zero.
        const NONZERO         = 1 << 14;
        /// Divisible by 2 (integer).
        const EVEN            = 1 << 15;
        /// Not divisible by 2 (integer).
        const ODD             = 1 << 16;
        /// A prime number.
        const PRIME           = 1 << 17;
        /// A composite number.
        const COMPOSITE       = 1 << 18;
        /// Bounded in absolute value.
        const FINITE          = 1 << 19;
        /// Unbounded (±∞).
        const INFINITE        = 1 << 20;
        /// Element of ℝ ∪ {−∞, +∞} (every real is an extended real; so are `±oo`).
        const EXTENDED_REAL   = 1 << 23;
    }
}

/// `(flag, lowercase name)` for every property, in bit order.
const PROP_NAMES: [(Props, &str); 21] = [
    (Props::COMPLEX, "complex"),
    (Props::REAL, "real"),
    (Props::RATIONAL, "rational"),
    (Props::INTEGER, "integer"),
    (Props::ALGEBRAIC, "algebraic"),
    (Props::TRANSCENDENTAL, "transcendental"),
    (Props::IRRATIONAL, "irrational"),
    (Props::IMAGINARY, "imaginary"),
    (Props::POSITIVE, "positive"),
    (Props::NEGATIVE, "negative"),
    (Props::NONNEGATIVE, "nonnegative"),
    (Props::NONPOSITIVE, "nonpositive"),
    (Props::ZERO, "zero"),
    (Props::NONZERO, "nonzero"),
    (Props::EVEN, "even"),
    (Props::ODD, "odd"),
    (Props::PRIME, "prime"),
    (Props::COMPOSITE, "composite"),
    (Props::FINITE, "finite"),
    (Props::INFINITE, "infinite"),
    (Props::EXTENDED_REAL, "extended_real"),
];

/// `positive`, `not real`, …: an [`Assumption`] in the words of [`Props`].
fn describe_assumption(assumption: Assumption) -> String {
    let (prop, value) = assumption.to_prop_value();
    if value {
        prop.to_string()
    } else {
        format!("not {prop}")
    }
}

/// Every property once, as the assumption that it holds, the weaker ones
/// first: a fact stands before those that imply it.  The order is that in
/// which [`Assumptions::generators`] drops implied facts, so `positive` stays
/// and not `nonnegative` with `nonzero`.
const WEAKEST_FIRST: [Assumption; 21] = [
    Assumption::Finite,
    Assumption::Complex,
    Assumption::ExtendedReal,
    Assumption::Real,
    Assumption::NonZero,
    Assumption::NonNegative,
    Assumption::NonPositive,
    Assumption::Infinite,
    Assumption::Algebraic,
    Assumption::Rational,
    Assumption::Transcendental,
    Assumption::Irrational,
    Assumption::Imaginary,
    Assumption::Integer,
    Assumption::Positive,
    Assumption::Negative,
    Assumption::Even,
    Assumption::Odd,
    Assumption::Composite,
    Assumption::Prime,
    Assumption::Zero,
];

impl Assumption {
    /// The word for the assumption in a saved document: `positive`,
    /// `not_real`.  Part of the format: a word keeps its meaning.
    pub(crate) fn keyword(self) -> String {
        describe_assumption(self).replace(' ', "_")
    }

    /// The assumption with this [`keyword`](Self::keyword).
    pub(crate) fn from_keyword(word: &str) -> Option<Assumption> {
        // No property is called `not_…`.
        let (name, holds) = match word.strip_prefix("not_") {
            Some(name) => (name, false),
            None => (word, true),
        };
        let &(prop, _) = PROP_NAMES.iter().find(|(_, n)| *n == name)?;
        let fact = WEAKEST_FIRST
            .into_iter()
            .find(|a| a.to_prop_value().0 == prop)?;
        Some(if holds { fact } else { fact.negate() })
    }
}

impl std::fmt::Display for Props {
    /// Comma-separated lowercase property names in bit order
    /// (e.g. `positive, real, nonzero`); the empty set prints as `none`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut first = true;
        for (flag, name) in PROP_NAMES {
            if self.contains(flag) {
                if !first {
                    f.write_str(", ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// A user-facing assumption specifier for the [`sym!`](crate::sym) macro
/// and [`Context::symbol_with`](crate::api::context::Context::symbol_with).
///
/// A symbol stands for a number, so products always commute: symplex has no
/// non-commutative symbols.  Matrices have a type of their own, `Matrix`.
///
/// ```compile_fail,E0599
/// use symplex::prelude::*;
/// let ctx = Context::new();
/// // Up to 0.61 this compiled, and `A*B - B*A` was 0 all the same.
/// let a = ctx.symbol_with("A", &[Assumption::NotCommutative]);
/// ```
///
/// More variants may be added: a `match` outside the crate needs a wildcard
/// arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Assumption {
    /// Element of ℂ.
    Complex,
    /// Element of ℝ.
    Real,
    /// Element of ℚ.
    Rational,
    /// Element of ℤ.
    Integer,
    /// Root of a polynomial with rational coefficients.
    Algebraic,
    /// Not algebraic (π, e, …).
    Transcendental,
    /// Real but not rational.
    Irrational,
    /// Pure imaginary (nonzero, real part is zero).
    Imaginary,
    /// Strictly greater than zero.
    Positive,
    /// Strictly less than zero.
    Negative,
    /// Greater than or equal to zero.
    NonNegative,
    /// Less than or equal to zero.
    NonPositive,
    /// Equal to zero.
    Zero,
    /// Not equal to zero.
    NonZero,
    /// Divisible by 2 (integer).
    Even,
    /// Not divisible by 2 (integer).
    Odd,
    /// A prime number.
    Prime,
    /// A composite number.
    Composite,
    /// Bounded in absolute value.
    Finite,
    /// Unbounded (±∞).
    Infinite,
    /// Element of ℝ ∪ {−∞, +∞}.
    ExtendedReal,
    // Negated forms
    /// Assert not real.
    NotReal,
    /// Assert not complex.
    NotComplex,
    /// Assert not integer.
    NotInteger,
    /// Assert not rational.
    NotRational,
    /// Assert not positive.
    NotPositive,
    /// Assert not negative.
    NotNegative,
    /// Assert not zero (alias for `NonZero`-as-negation).
    NotZero,
    /// Assert not finite.
    NotFinite,
    /// Assert not algebraic.
    NotAlgebraic,
    /// Assert not transcendental.
    NotTranscendental,
    /// Assert not irrational.
    NotIrrational,
    /// Assert not (purely) imaginary.
    NotImaginary,
    /// Assert not nonnegative (i.e. negative or not real).
    NotNonNegative,
    /// Assert not nonpositive (i.e. positive or not real).
    NotNonPositive,
    /// Assert not nonzero.
    NotNonZero,
    /// Assert not even.
    NotEven,
    /// Assert not odd.
    NotOdd,
    /// Assert not prime.
    NotPrime,
    /// Assert not composite.
    NotComposite,
    /// Assert not infinite.
    NotInfinite,
    /// Assert not an extended real.
    NotExtendedReal,
}

impl Assumption {
    /// Convert to a `(Props, bool)` pair — which property flag, and
    /// whether it's being asserted true or false.
    pub fn to_prop_value(self) -> (Props, bool) {
        match self {
            Assumption::Complex => (Props::COMPLEX, true),
            Assumption::Real => (Props::REAL, true),
            Assumption::Rational => (Props::RATIONAL, true),
            Assumption::Integer => (Props::INTEGER, true),
            Assumption::Algebraic => (Props::ALGEBRAIC, true),
            Assumption::Transcendental => (Props::TRANSCENDENTAL, true),
            Assumption::Irrational => (Props::IRRATIONAL, true),
            Assumption::Imaginary => (Props::IMAGINARY, true),
            Assumption::Positive => (Props::POSITIVE, true),
            Assumption::Negative => (Props::NEGATIVE, true),
            Assumption::NonNegative => (Props::NONNEGATIVE, true),
            Assumption::NonPositive => (Props::NONPOSITIVE, true),
            Assumption::Zero => (Props::ZERO, true),
            Assumption::NonZero => (Props::NONZERO, true),
            Assumption::Even => (Props::EVEN, true),
            Assumption::Odd => (Props::ODD, true),
            Assumption::Prime => (Props::PRIME, true),
            Assumption::Composite => (Props::COMPOSITE, true),
            Assumption::Finite => (Props::FINITE, true),
            Assumption::Infinite => (Props::INFINITE, true),
            Assumption::ExtendedReal => (Props::EXTENDED_REAL, true),
            Assumption::NotReal => (Props::REAL, false),
            Assumption::NotComplex => (Props::COMPLEX, false),
            Assumption::NotInteger => (Props::INTEGER, false),
            Assumption::NotRational => (Props::RATIONAL, false),
            Assumption::NotPositive => (Props::POSITIVE, false),
            Assumption::NotNegative => (Props::NEGATIVE, false),
            Assumption::NotZero => (Props::ZERO, false),
            Assumption::NotFinite => (Props::FINITE, false),
            Assumption::NotAlgebraic => (Props::ALGEBRAIC, false),
            Assumption::NotTranscendental => (Props::TRANSCENDENTAL, false),
            Assumption::NotIrrational => (Props::IRRATIONAL, false),
            Assumption::NotImaginary => (Props::IMAGINARY, false),
            Assumption::NotNonNegative => (Props::NONNEGATIVE, false),
            Assumption::NotNonPositive => (Props::NONPOSITIVE, false),
            Assumption::NotNonZero => (Props::NONZERO, false),
            Assumption::NotEven => (Props::EVEN, false),
            Assumption::NotOdd => (Props::ODD, false),
            Assumption::NotPrime => (Props::PRIME, false),
            Assumption::NotComposite => (Props::COMPOSITE, false),
            Assumption::NotInfinite => (Props::INFINITE, false),
            Assumption::NotExtendedReal => (Props::EXTENDED_REAL, false),
        }
    }

    /// The assumption asserting the opposite truth value of the same
    /// property (`Positive` ↔ `NotPositive`, `Zero` ↔ `NotZero`, …).
    ///
    /// `negate` is an involution: `a.negate().negate() == a`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// assert_eq!(Assumption::Positive.negate(), Assumption::NotPositive);
    /// assert_eq!(Assumption::NotReal.negate(), Assumption::Real);
    /// assert_eq!(Assumption::Even.negate().negate(), Assumption::Even);
    /// ```
    pub fn negate(self) -> Assumption {
        match self {
            Assumption::Complex => Assumption::NotComplex,
            Assumption::Real => Assumption::NotReal,
            Assumption::Rational => Assumption::NotRational,
            Assumption::Integer => Assumption::NotInteger,
            Assumption::Algebraic => Assumption::NotAlgebraic,
            Assumption::Transcendental => Assumption::NotTranscendental,
            Assumption::Irrational => Assumption::NotIrrational,
            Assumption::Imaginary => Assumption::NotImaginary,
            Assumption::Positive => Assumption::NotPositive,
            Assumption::Negative => Assumption::NotNegative,
            Assumption::NonNegative => Assumption::NotNonNegative,
            Assumption::NonPositive => Assumption::NotNonPositive,
            Assumption::Zero => Assumption::NotZero,
            Assumption::NonZero => Assumption::NotNonZero,
            Assumption::Even => Assumption::NotEven,
            Assumption::Odd => Assumption::NotOdd,
            Assumption::Prime => Assumption::NotPrime,
            Assumption::Composite => Assumption::NotComposite,
            Assumption::Finite => Assumption::NotFinite,
            Assumption::Infinite => Assumption::NotInfinite,
            Assumption::ExtendedReal => Assumption::NotExtendedReal,
            Assumption::NotReal => Assumption::Real,
            Assumption::NotComplex => Assumption::Complex,
            Assumption::NotInteger => Assumption::Integer,
            Assumption::NotRational => Assumption::Rational,
            Assumption::NotPositive => Assumption::Positive,
            Assumption::NotNegative => Assumption::Negative,
            Assumption::NotZero => Assumption::Zero,
            Assumption::NotFinite => Assumption::Finite,
            Assumption::NotAlgebraic => Assumption::Algebraic,
            Assumption::NotTranscendental => Assumption::Transcendental,
            Assumption::NotIrrational => Assumption::Irrational,
            Assumption::NotImaginary => Assumption::Imaginary,
            Assumption::NotNonNegative => Assumption::NonNegative,
            Assumption::NotNonPositive => Assumption::NonPositive,
            Assumption::NotNonZero => Assumption::NonZero,
            Assumption::NotEven => Assumption::Even,
            Assumption::NotOdd => Assumption::Odd,
            Assumption::NotPrime => Assumption::Prime,
            Assumption::NotComposite => Assumption::Composite,
            Assumption::NotInfinite => Assumption::Infinite,
            Assumption::NotExtendedReal => Assumption::ExtendedReal,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Assumptions — three-valued property storage
// ═══════════════════════════════════════════════════════════════════════════

/// Three-valued assumption state for a single expression.
///
/// Each mathematical property is either known true, known false, or
/// unknown.  The `forward_chain` method applies implication rules to
/// derive consequences whenever a new fact is asserted.
///
/// # Representation
///
/// Two [`Props`] bitflags — one for "known true", one for "known false".
/// A property present in neither is unknown.  A property present in both
/// indicates a contradiction (which should not happen if the inference
/// rules are correct).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Assumptions {
    /// Properties known to be **true**.
    pub known_true: Props,
    /// Properties known to be **false**.
    pub known_false: Props,
}

impl Assumptions {
    /// Query a property, or the conjunction of several.
    ///
    /// For one property: `Some(true)` if known true, `Some(false)` if known
    /// false, or `None` if unknown.  For a set of several the question is
    /// whether all of them hold: `Some(true)` when every one is known true,
    /// `Some(false)` as soon as one is known false, `None` otherwise.  Up to
    /// 0.60.0 a set was false only when *every* member was known false, so
    /// `POSITIVE | NEGATIVE` of a positive number was `None`.
    #[inline]
    pub fn query(&self, prop: Props) -> Option<bool> {
        if self.known_true.contains(prop) {
            Some(true)
        } else if self.known_false.intersects(prop) {
            Some(false)
        } else {
            None
        }
    }

    /// Assert that a property is true and run forward-chaining inference.
    pub fn assert_true(&mut self, prop: Props) {
        self.known_true.insert(prop);
        self.forward_chain();
    }

    /// Assert that a property is false and run forward-chaining inference.
    pub fn assert_false(&mut self, prop: Props) {
        self.known_false.insert(prop);
        self.forward_chain();
    }

    /// Check whether the assumption set is self-contradictory.
    pub fn is_contradictory(&self) -> bool {
        self.known_true.intersects(self.known_false)
    }

    /// The one value a symbol with these (forward-chained) assumptions can
    /// take, when they pin it: `0` for `zero` (also `nonnegative ∧
    /// nonpositive`), `2` for `even ∧ prime`, `1` for a positive integer
    /// that is neither prime nor composite.  A symbol pinned to a value is
    /// that value: the zero tests substitute it
    /// (`canon::with_pinned_values`), the samples take it, and the
    /// properties of an expression in pinned symbols are those of its value
    /// ([`AssumptionCache`]).  Up to 0.53 an even prime `n` was not known to
    /// be 2: `(⌈n⌉ − n)/(n − 2)` was 0 and `(x + 3)(n² − 4)/((n² − 4)(y +
    /// 1))` was `(x + 3)/(y + 1)` (both `nan`).
    pub(crate) fn pinned_value(&self) -> Option<i64> {
        let has = |p: Props| self.known_true.contains(p);
        if has(Props::ZERO) {
            Some(0)
        } else if has(Props::EVEN | Props::PRIME) {
            Some(2)
        } else if has(Props::INTEGER | Props::POSITIVE)
            && self.known_false.contains(Props::PRIME | Props::COMPOSITE)
        {
            Some(1)
        } else {
            None
        }
    }

    /// A few facts that imply all of `self`, a set stored for a symbol, for
    /// writing it down: `real, positive` for a symbol declared positive.
    /// None of them follows from the others.
    ///
    /// They imply `self` by themselves, without the finiteness that
    /// [`normalize_declared`](Self::normalize_declared) adds to a sign: read
    /// where the symbol is known to be infinite, `positive` alone would be
    /// accepted, and an expression built for a finite symbol would be wrong.
    pub(crate) fn generators(&self) -> Vec<Assumption> {
        let mut kept = *self;
        let mut facts = Vec::new();
        // What does not hold first: most of it follows from what does.
        let denied = WEAKEST_FIRST.map(Assumption::negate);
        for fact in denied.into_iter().chain(WEAKEST_FIRST) {
            let (prop, value) = fact.to_prop_value();
            let mut rest = kept;
            let side = if value {
                &mut rest.known_true
            } else {
                &mut rest.known_false
            };
            if !side.contains(prop) {
                continue;
            }
            side.remove(prop);
            let mut implied = rest;
            implied.forward_chain();
            if implied == *self {
                kept = rest;
            } else {
                facts.push(fact);
            }
        }
        facts
    }

    /// `self` with one more declared [`Assumption`], forward-chained.
    pub(crate) fn with(mut self, assumption: Assumption) -> Self {
        let (prop, value) = assumption.to_prop_value();
        if value {
            self.assert_true(prop);
        } else {
            self.assert_false(prop);
        }
        self
    }

    /// The properties both asserted and denied once `self` is
    /// [normalised](Self::normalize_declared) as a declaration on a symbol;
    /// `None` when it can be declared.
    pub(crate) fn declared_conflict(&self) -> Option<Props> {
        let mut normalised = *self;
        normalised.normalize_declared();
        normalised
            .is_contradictory()
            .then(|| normalised.known_true & normalised.known_false)
    }

    /// `base` with every assumption of `extra` declared on top, in order,
    /// provided the result can be declared on `symbol` (the condition the
    /// symbol-assumption setters rely on).
    ///
    /// # Errors
    ///
    /// [`SymplexError::ContradictoryAssumptions`](crate::base::errors::SymplexError::ContradictoryAssumptions)
    /// when the result is contradictory once its consequences are drawn.
    /// `b` names the first assumption of `extra` after which the set is
    /// contradictory and `a` a fact it contradicts on its own (an earlier
    /// assumption of `extra`, else a property of `base`), or the whole
    /// earlier set when no single fact does.
    pub(crate) fn declare(
        symbol: &str,
        base: Assumptions,
        extra: &[Assumption],
    ) -> Result<Assumptions, crate::base::errors::SymplexError> {
        let full = extra.iter().fold(base, |acc, &x| acc.with(x));
        let Some(conflict) = full.declared_conflict() else {
            return Ok(full);
        };
        let contradiction = |a: String, b: String| {
            crate::base::errors::SymplexError::contradictory_assumptions(symbol.to_string(), a, b)
        };
        // The whole set decided (normalisation adds `finite` only while
        // finiteness is undetermined, so a prefix is not the test); this
        // only names the culprit.  The last prefix is the whole set.
        let mut prior = base;
        for (j, &x) in extra.iter().enumerate() {
            let next = prior.with(x);
            if next.declared_conflict().is_none() {
                prior = next;
                continue;
            }
            let clashes = |fact: Assumptions| fact.with(x).declared_conflict().is_some();
            let earlier = extra[..j]
                .iter()
                .find(|&&e| clashes(Assumptions::default().with(e)))
                .map(|&e| describe_assumption(e));
            let stored = || {
                PROP_NAMES.iter().find_map(|&(flag, name)| {
                    let mut t = Assumptions::default();
                    t.assert_true(flag);
                    let mut f = Assumptions::default();
                    f.assert_false(flag);
                    if prior.known_true.contains(flag) && clashes(t) {
                        Some(name.to_string())
                    } else if prior.known_false.contains(flag) && clashes(f) {
                        Some(format!("not {name}"))
                    } else {
                        None
                    }
                })
            };
            let a = earlier.or_else(stored).unwrap_or_else(|| prior.to_string());
            return Err(contradiction(a, describe_assumption(x)));
        }
        // `base` itself was contradictory (a stored set never is).
        Err(contradiction(
            conflict.to_string(),
            format!("not {conflict}"),
        ))
    }

    /// Normalise a set of assumptions *declared on a symbol*.
    ///
    /// The sign properties (`positive`, `negative`, `nonnegative`,
    /// `nonpositive`) are extended-real notions in the lattice — `oo` is
    /// positive — so on their own they do not imply `real`.  A symbol that
    /// a user declares `Positive`, however, is meant to be an ordinary
    /// (finite) positive number, exactly as in SymPy.  This method encodes
    /// that convention: when finiteness was not declared either way and the
    /// set carries a sign property or is known `!real`, `finite` is added,
    /// from which `real` (for signed symbols) follows.
    ///
    /// Symbols declared only `ExtendedReal` stay agnostic about finiteness,
    /// and an explicit `Infinite` / `NotFinite` is always respected
    /// (`[Positive, Infinite]` describes `+oo`).
    ///
    /// The result is forward-chained.  Idempotent.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let mut pos = Assumptions::default();
    /// pos.assert_true(Props::POSITIVE);
    /// assert_eq!(pos.query(Props::REAL), None, "could be +oo");
    /// pos.normalize_declared();
    /// assert_eq!(pos.query(Props::FINITE), Some(true));
    /// assert_eq!(pos.query(Props::REAL), Some(true));
    ///
    /// let mut ext = Assumptions::default();
    /// ext.assert_true(Props::EXTENDED_REAL);
    /// ext.normalize_declared();
    /// assert_eq!(ext.query(Props::FINITE), None);
    /// ```
    pub fn normalize_declared(&mut self) {
        self.forward_chain();
        if self.query(Props::FINITE).is_some() {
            return;
        }
        let signed = self.known_true.intersects(
            Props::POSITIVE | Props::NEGATIVE | Props::NONNEGATIVE | Props::NONPOSITIVE,
        );
        let not_real = self.known_false.contains(Props::REAL);
        if signed || not_real {
            self.assert_true(Props::FINITE);
        }
    }

    /// Does everything known in `other` follow from `self`?
    ///
    /// `self` is forward-chained first, so `implies` sees derived facts:
    /// asserting `positive` implies `{extended_real, nonzero, !negative}`.
    /// A contradictory `self` implies everything.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let mut pos = Assumptions::default();
    /// pos.assert_true(Props::POSITIVE);
    /// let mut ext_nonzero = Assumptions::default();
    /// ext_nonzero.known_true = Props::EXTENDED_REAL | Props::NONZERO;
    /// assert!(pos.implies(&ext_nonzero));
    /// assert!(!ext_nonzero.implies(&pos));
    /// ```
    pub fn implies(&self, other: &Assumptions) -> bool {
        let mut me = *self;
        me.forward_chain();
        if me.is_contradictory() {
            return true;
        }
        me.known_true.contains(other.known_true) && me.known_false.contains(other.known_false)
    }
}

impl std::fmt::Display for Assumptions {
    /// Lists the active properties: known-true names, then known-false
    /// names prefixed with `!`, comma-separated (e.g.
    /// `positive, real, nonzero, !negative, !zero`).  Prints `unknown`
    /// when nothing is known.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut first = true;
        for (flag, name) in PROP_NAMES {
            if self.known_true.contains(flag) {
                if !first {
                    f.write_str(", ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        for (flag, name) in PROP_NAMES {
            if self.known_false.contains(flag) {
                if !first {
                    f.write_str(", ")?;
                }
                f.write_str("!")?;
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("unknown")?;
        }
        Ok(())
    }
}

impl Assumptions {
    /// Merge knowledge from another assumption set.
    ///
    /// Any property known in `other` but unknown in `self` is copied.
    /// Returns true if anything changed.
    pub fn merge(&mut self, other: &Assumptions) -> bool {
        let old_true = self.known_true;
        let old_false = self.known_false;
        self.known_true |= other.known_true;
        self.known_false |= other.known_false;
        if self.known_true != old_true || self.known_false != old_false {
            self.forward_chain();
            true
        } else {
            false
        }
    }

    /// Apply all implication rules until no new facts are deduced.
    ///
    /// This is the compiled inference engine.  Each iteration applies
    /// alpha rules (single-trigger: `A → B`) and beta rules
    /// (join-trigger: `A ∧ B → C`) as bitmask operations.
    ///
    /// Converges in 2–4 iterations for typical inputs.
    pub fn forward_chain(&mut self) {
        loop {
            let old_true = self.known_true;
            let old_false = self.known_false;

            // ── Alpha rules: single-trigger implications ──────────

            // integer → rational, algebraic, real, complex, finite
            if self.known_true.contains(Props::INTEGER) {
                self.known_true |= Props::RATIONAL
                    | Props::ALGEBRAIC
                    | Props::REAL
                    | Props::COMPLEX
                    | Props::FINITE;
                self.known_false |= Props::INFINITE | Props::IMAGINARY | Props::TRANSCENDENTAL;
            }

            // rational → algebraic, real, complex, finite
            if self.known_true.contains(Props::RATIONAL) {
                self.known_true |= Props::ALGEBRAIC | Props::REAL | Props::COMPLEX | Props::FINITE;
                self.known_false |=
                    Props::INFINITE | Props::IMAGINARY | Props::TRANSCENDENTAL | Props::IRRATIONAL;
            }

            // irrational → real, nonzero, !rational, !integer
            if self.known_true.contains(Props::IRRATIONAL) {
                self.known_true |= Props::REAL | Props::COMPLEX | Props::FINITE | Props::NONZERO;
                self.known_false |= Props::RATIONAL
                    | Props::INTEGER
                    | Props::INFINITE
                    | Props::IMAGINARY
                    | Props::ZERO
                    | Props::EVEN
                    | Props::ODD
                    | Props::PRIME
                    | Props::COMPOSITE;
            }

            // algebraic → complex, finite
            if self.known_true.contains(Props::ALGEBRAIC) {
                self.known_true |= Props::COMPLEX | Props::FINITE;
                self.known_false |= Props::INFINITE | Props::TRANSCENDENTAL;
            }

            // transcendental → complex, !algebraic
            if self.known_true.contains(Props::TRANSCENDENTAL) {
                self.known_true |= Props::COMPLEX | Props::FINITE;
                self.known_false |=
                    Props::ALGEBRAIC | Props::RATIONAL | Props::INTEGER | Props::INFINITE;
            }

            // real → extended_real, complex, finite, !imaginary
            if self.known_true.contains(Props::REAL) {
                self.known_true |= Props::EXTENDED_REAL | Props::COMPLEX | Props::FINITE;
                self.known_false |= Props::IMAGINARY | Props::INFINITE;
            }

            // imaginary → complex, finite, nonzero, !real
            if self.known_true.contains(Props::IMAGINARY) {
                self.known_true |= Props::COMPLEX | Props::FINITE | Props::NONZERO;
                self.known_false |= Props::REAL
                    | Props::EXTENDED_REAL
                    | Props::INFINITE
                    | Props::ZERO
                    | Props::POSITIVE
                    | Props::NEGATIVE
                    | Props::NONNEGATIVE
                    | Props::NONPOSITIVE
                    | Props::INTEGER
                    | Props::RATIONAL
                    | Props::IRRATIONAL
                    | Props::EVEN
                    | Props::ODD
                    | Props::PRIME
                    | Props::COMPOSITE;
            }

            // complex → finite
            if self.known_true.contains(Props::COMPLEX) {
                self.known_true |= Props::FINITE;
                self.known_false |= Props::INFINITE;
            }

            // extended_real → !imaginary
            if self.known_true.contains(Props::EXTENDED_REAL) {
                self.known_false |= Props::IMAGINARY;
            }

            // The four sign properties live in the *extended* reals: `oo` is
            // positive.  They therefore imply `extended_real` but not `real`
            // or `finite`; `real` follows from `extended_real ∧ finite` (beta
            // rule below).

            // positive → nonnegative, nonzero, extended_real, !negative, !zero, !nonpositive
            if self.known_true.contains(Props::POSITIVE) {
                self.known_true |= Props::NONNEGATIVE | Props::NONZERO | Props::EXTENDED_REAL;
                self.known_false |=
                    Props::NEGATIVE | Props::ZERO | Props::NONPOSITIVE | Props::IMAGINARY;
            }

            // negative → nonpositive, nonzero, extended_real, !positive, !zero, !nonnegative
            if self.known_true.contains(Props::NEGATIVE) {
                self.known_true |= Props::NONPOSITIVE | Props::NONZERO | Props::EXTENDED_REAL;
                self.known_false |=
                    Props::POSITIVE | Props::ZERO | Props::NONNEGATIVE | Props::IMAGINARY;
            }

            // nonnegative → extended_real, !negative
            if self.known_true.contains(Props::NONNEGATIVE) {
                self.known_true |= Props::EXTENDED_REAL;
                self.known_false |= Props::NEGATIVE | Props::IMAGINARY;
            }

            // nonpositive → extended_real, !positive
            if self.known_true.contains(Props::NONPOSITIVE) {
                self.known_true |= Props::EXTENDED_REAL;
                self.known_false |= Props::POSITIVE | Props::IMAGINARY;
            }

            // zero → even, finite, nonneg, nonpos, real, integer, rational, algebraic, complex, !nonzero
            if self.known_true.contains(Props::ZERO) {
                self.known_true |= Props::EVEN
                    | Props::FINITE
                    | Props::NONNEGATIVE
                    | Props::NONPOSITIVE
                    | Props::REAL
                    | Props::INTEGER
                    | Props::RATIONAL
                    | Props::ALGEBRAIC
                    | Props::COMPLEX;
                self.known_false |= Props::NONZERO
                    | Props::POSITIVE
                    | Props::NEGATIVE
                    | Props::ODD
                    | Props::PRIME
                    | Props::COMPOSITE
                    | Props::INFINITE
                    | Props::IMAGINARY
                    | Props::IRRATIONAL
                    | Props::TRANSCENDENTAL;
            }

            // nonzero → !zero
            if self.known_true.contains(Props::NONZERO) {
                self.known_false |= Props::ZERO;
            }

            // even → integer
            if self.known_true.contains(Props::EVEN) {
                self.known_true |= Props::INTEGER
                    | Props::RATIONAL
                    | Props::ALGEBRAIC
                    | Props::REAL
                    | Props::COMPLEX
                    | Props::FINITE;
                self.known_false |= Props::ODD
                    | Props::IMAGINARY
                    | Props::INFINITE
                    | Props::IRRATIONAL
                    | Props::TRANSCENDENTAL;
            }

            // odd → integer, nonzero, !even
            if self.known_true.contains(Props::ODD) {
                self.known_true |= Props::INTEGER
                    | Props::NONZERO
                    | Props::RATIONAL
                    | Props::ALGEBRAIC
                    | Props::REAL
                    | Props::COMPLEX
                    | Props::FINITE;
                self.known_false |= Props::EVEN
                    | Props::ZERO
                    | Props::IMAGINARY
                    | Props::INFINITE
                    | Props::IRRATIONAL
                    | Props::TRANSCENDENTAL;
            }

            // prime → integer, positive, nonzero, !composite, !zero
            if self.known_true.contains(Props::PRIME) {
                self.known_true |= Props::INTEGER
                    | Props::POSITIVE
                    | Props::NONNEGATIVE
                    | Props::NONZERO
                    | Props::RATIONAL
                    | Props::ALGEBRAIC
                    | Props::REAL
                    | Props::COMPLEX
                    | Props::FINITE;
                self.known_false |= Props::COMPOSITE
                    | Props::ZERO
                    | Props::NEGATIVE
                    | Props::NONPOSITIVE
                    | Props::IMAGINARY
                    | Props::INFINITE
                    | Props::IRRATIONAL
                    | Props::TRANSCENDENTAL;
            }

            // composite → integer, positive, !prime
            if self.known_true.contains(Props::COMPOSITE) {
                self.known_true |= Props::INTEGER
                    | Props::POSITIVE
                    | Props::NONNEGATIVE
                    | Props::NONZERO
                    | Props::RATIONAL
                    | Props::ALGEBRAIC
                    | Props::REAL
                    | Props::COMPLEX
                    | Props::FINITE;
                self.known_false |= Props::PRIME
                    | Props::ZERO
                    | Props::NEGATIVE
                    | Props::NONPOSITIVE
                    | Props::IMAGINARY
                    | Props::INFINITE
                    | Props::IRRATIONAL
                    | Props::TRANSCENDENTAL;
            }

            // finite → !infinite
            if self.known_true.contains(Props::FINITE) {
                self.known_false |= Props::INFINITE;
            }

            // infinite → !finite, nonzero, and nothing that lives in ℂ (which
            // is finite by definition): !complex, !real, !imaginary, …
            if self.known_true.contains(Props::INFINITE) {
                self.known_true |= Props::NONZERO;
                self.known_false |= Props::FINITE
                    | Props::ZERO
                    | Props::COMPLEX
                    | Props::REAL
                    | Props::IMAGINARY
                    | Props::INTEGER
                    | Props::RATIONAL
                    | Props::IRRATIONAL
                    | Props::ALGEBRAIC
                    | Props::TRANSCENDENTAL
                    | Props::EVEN
                    | Props::ODD
                    | Props::PRIME
                    | Props::COMPOSITE;
            }

            // ── Contrapositives ────────────────────────────────────

            // !complex → !real, !rational, !integer, !algebraic, !transcendental, !imaginary
            // (the sign properties are *not* excluded: `oo` is !complex yet positive)
            if self.known_false.contains(Props::COMPLEX) {
                self.known_false |= Props::REAL
                    | Props::RATIONAL
                    | Props::INTEGER
                    | Props::ALGEBRAIC
                    | Props::TRANSCENDENTAL
                    | Props::IMAGINARY
                    | Props::IRRATIONAL
                    | Props::ZERO
                    | Props::EVEN
                    | Props::ODD
                    | Props::PRIME
                    | Props::COMPOSITE;
            }

            // !real → !rational, !integer, !irrational, !zero, …
            // (again not the sign properties, which are extended-real notions)
            if self.known_false.contains(Props::REAL) {
                self.known_false |= Props::RATIONAL
                    | Props::INTEGER
                    | Props::IRRATIONAL
                    | Props::EVEN
                    | Props::ODD
                    | Props::PRIME
                    | Props::COMPOSITE
                    | Props::ZERO;
            }

            // !extended_real → !positive, !negative, !nonnegative, !nonpositive, !zero
            if self.known_false.contains(Props::EXTENDED_REAL) {
                self.known_false |= Props::POSITIVE
                    | Props::NEGATIVE
                    | Props::NONNEGATIVE
                    | Props::NONPOSITIVE
                    | Props::ZERO;
            }

            // !rational → !integer
            if self.known_false.contains(Props::RATIONAL) {
                self.known_false |= Props::INTEGER
                    | Props::EVEN
                    | Props::ODD
                    | Props::PRIME
                    | Props::COMPOSITE
                    | Props::ZERO;
            }

            // !integer → !even, !odd, !prime, !composite
            if self.known_false.contains(Props::INTEGER) {
                self.known_false |= Props::EVEN | Props::ODD | Props::PRIME | Props::COMPOSITE;
            }

            // !finite → infinite, !complex (ℂ ⊂ finite)
            if self.known_false.contains(Props::FINITE) {
                self.known_true |= Props::INFINITE;
                self.known_false |= Props::COMPLEX;
            }

            // !infinite → finite
            if self.known_false.contains(Props::INFINITE) {
                self.known_true |= Props::FINITE;
            }

            // !extended_real → !real (and hence !rational, … via the !real rule)
            if self.known_false.contains(Props::EXTENDED_REAL) {
                self.known_false |= Props::REAL;
            }

            // ── Beta rules: join conditions ──────────────────────

            // nonnegative ∧ nonzero → positive
            if self
                .known_true
                .contains(Props::NONNEGATIVE | Props::NONZERO)
            {
                self.known_true.insert(Props::POSITIVE);
            }

            // nonpositive ∧ nonzero → negative
            if self
                .known_true
                .contains(Props::NONPOSITIVE | Props::NONZERO)
            {
                self.known_true.insert(Props::NEGATIVE);
            }

            // nonnegative ∧ nonpositive → zero
            if self
                .known_true
                .contains(Props::NONNEGATIVE | Props::NONPOSITIVE)
            {
                self.known_true.insert(Props::ZERO);
            }

            // nonnegative ∧ !positive → zero, nonpositive ∧ !negative → zero
            // (`∞` is positive, so also among the extended reals)
            if (self.known_true.contains(Props::NONNEGATIVE)
                && self.known_false.contains(Props::POSITIVE))
                || (self.known_true.contains(Props::NONPOSITIVE)
                    && self.known_false.contains(Props::NEGATIVE))
            {
                self.known_true.insert(Props::ZERO);
            }

            // integer ∧ positive ∧ !prime ∧ !composite → odd: the number is 1
            if self.known_true.contains(Props::INTEGER | Props::POSITIVE)
                && self.known_false.contains(Props::PRIME | Props::COMPOSITE)
            {
                self.known_true.insert(Props::ODD);
            }

            // real ∧ !rational → irrational
            if self.known_true.contains(Props::REAL) && self.known_false.contains(Props::RATIONAL) {
                self.known_true.insert(Props::IRRATIONAL);
            }

            // complex ∧ !algebraic → transcendental
            // (only if also real or if we know it's not imaginary-only)
            if self.known_true.contains(Props::COMPLEX)
                && self.known_false.contains(Props::ALGEBRAIC)
                && (self.known_true.contains(Props::REAL)
                    || self.known_true.contains(Props::IMAGINARY))
            {
                self.known_true.insert(Props::TRANSCENDENTAL);
            }

            // integer ∧ !even → odd
            if self.known_true.contains(Props::INTEGER) && self.known_false.contains(Props::EVEN) {
                self.known_true.insert(Props::ODD);
            }

            // integer ∧ !odd → even
            if self.known_true.contains(Props::INTEGER) && self.known_false.contains(Props::ODD) {
                self.known_true.insert(Props::EVEN);
            }

            // transcendental ∧ real → irrational
            // (complex transcendental numbers exist, so only over ℝ)
            if self
                .known_true
                .contains(Props::TRANSCENDENTAL | Props::REAL)
            {
                self.known_true.insert(Props::IRRATIONAL);
            }

            // extended_real ∧ finite → real
            if self
                .known_true
                .contains(Props::EXTENDED_REAL | Props::FINITE)
            {
                self.known_true.insert(Props::REAL);
            }

            // !real ∧ finite → !extended_real  (contrapositive of the above)
            if self.known_false.contains(Props::REAL) && self.known_true.contains(Props::FINITE) {
                self.known_false.insert(Props::EXTENDED_REAL);
            }

            // extended_real ∧ !real → infinite  (extended_real = real ∨ ±∞)
            if self.known_true.contains(Props::EXTENDED_REAL)
                && self.known_false.contains(Props::REAL)
            {
                self.known_true.insert(Props::INFINITE);
            }

            // Check fixpoint.
            if self.known_true == old_true && self.known_false == old_false {
                break;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Assumption cache + property handlers
// ═══════════════════════════════════════════════════════════════════════════

/// Cache of computed assumptions, indexed by `ExprId`.
///
/// Lives on the [`Context`](crate::api::context::Context) separately from
/// the arena to avoid lock-ordering issues.
#[derive(Debug, Default)]
pub struct AssumptionCache {
    cache: FxHashMap<ExprId, Assumptions>,
    /// The sets stored by [`set_symbol_assumptions`](Self::set_symbol_assumptions),
    /// which take precedence over the arena's declarations; kept apart so
    /// that the derived entries can be dropped when one of them changes.
    declared: FxHashMap<ExprId, Assumptions>,
    /// The exact values of the sums, products, negations and integer
    /// powers computed so far whose symbols are all pinned to a value
    /// ([`Assumptions::pinned_value`]): `n − 2` is 0 for an even prime `n`.
    pinned: FxHashMap<ExprId, Q>,
}

impl AssumptionCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Query a property for an expression.
    ///
    /// If the property is already cached, returns immediately.
    /// Otherwise computes it from the expression structure and caches
    /// the result.
    pub fn query(&mut self, arena: &Arena, id: ExprId, prop: Props) -> Option<bool> {
        // Check cache first.
        if let Some(cached) = self.cache.get(&id)
            && let Some(val) = cached.query(prop)
        {
            return Some(val);
        }

        // Compute from the expression structure: first every uncached node
        // below `id` that `compute(id)` reaches, children before parents
        // and with an explicit stack, so that `compute` finds each child
        // cached and the native stack does not grow with the depth of the
        // expression.
        self.prime(arena, id);
        let assumptions = self.compute(arena, id);

        // Cache and return.
        let entry = self.cache.entry(id).or_default();
        entry.merge(&assumptions);
        entry.query(prop)
    }

    /// A query as the public API answers it (`Ex::query`, `Ex::is_finite`,
    /// `Context::query`): [`query`](Self::query), except for `finite` and
    /// `infinite` of an expression with symbols.
    ///
    /// The properties of an expression with symbols are claims about the
    /// points of its symbols' domain where it is defined, its natural
    /// domain: `1/x` is real for a real `x` (the reading of the solvers,
    /// where the poles of `tan` are not roots, and of the rules of this
    /// module, in which `real` and `complex` imply `finite`).  Finiteness
    /// is about every point of the domain, the poles included: `is_finite`
    /// is the pole detector, `None` for `1/x` with a real `x` and `true`
    /// for a nonzero `x` ([`finite_everywhere`](Self::finite_everywhere)).
    /// Up to 0.52 it answered in the natural-domain reading and called
    /// `1/x`, `tan x`, `ln x`, `Γ(x)` and `1/(x − 1)` finite for a real `x`.
    /// A constant has no "elsewhere": the two readings agree.
    pub(crate) fn query_public(&mut self, arena: &Arena, id: ExprId, prop: Props) -> Truth {
        let finiteness = Props::FINITE | Props::INFINITE;
        if !prop.intersects(finiteness) || is_constant(arena, id) {
            return Truth::from(self.query(arena, id, prop));
        }
        let everywhere = self.finite_everywhere(arena, id);
        let mut facts = self.cache.get(&id).copied().unwrap_or_default();
        let infinite = facts.known_true.contains(Props::INFINITE);
        facts.known_true.remove(finiteness);
        facts.known_false.remove(finiteness);
        if everywhere.is_true() {
            facts.known_true |= Props::FINITE;
            facts.known_false |= Props::INFINITE;
        } else if everywhere.is_false() {
            facts.known_false |= Props::FINITE;
            if infinite {
                facts.known_true |= Props::INFINITE;
            }
        }
        Truth::from(facts.query(prop))
    }

    /// Is `e` finite at every point of its symbols' domain, poles included?
    ///
    /// `False` when the rules of this module find it not finite (infinite
    /// wherever it is defined: `oo + x`); `True` when they find it finite
    /// and no node of it can meet a pole or a point where it is undefined:
    /// no symbol is declared possibly infinite (an undeclared one is a
    /// finite complex number), every constant part is known finite,
    /// a power `b^e` has `e ≥ 0` or `b` known nonzero, a function of the
    /// table is off its [`Poles`] (`ln u` and `Ei u` need `u ≠ 0`, `Γ(u)`
    /// needs `u` positive, non-integer or non-real; `atan u` and `tanh u`
    /// have their poles off the real axis); `Unknown` otherwise (`tan x`,
    /// an unevaluated node, a user function).
    fn finite_everywhere(&mut self, arena: &Arena, e: ExprId) -> Truth {
        match Truth::from(self.query(arena, e, Props::FINITE)) {
            Truth::True => {}
            other => return other,
        }
        let mut stack = vec![e];
        let mut seen = rustc_hash::FxHashSet::default();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let known = |s: &mut Self, c: ExprId, p: Props| Truth::from(s.query(arena, c, p));
            if is_constant(arena, id) {
                if !known(self, id, Props::FINITE).is_true() {
                    return Truth::Unknown;
                }
                continue;
            }
            let off_poles = match arena.node(id) {
                // An undeclared symbol is a finite complex number (as in
                // `may_be_infinite`); one declared possibly infinite is not.
                ExprNode::Symbol(_) => {
                    let _ = known(self, id, Props::FINITE);
                    self.cache
                        .get(&id)
                        .is_some_and(|a| !symbol_may_be_infinite(a))
                }
                ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Neg(_) => true,
                &ExprNode::Pow(b, x) => known(self, x, Props::NONNEGATIVE)
                    .or(known(self, b, Props::NONZERO))
                    .is_true(),
                node => match node.func(arena) {
                    Some((f, args)) => self.off_poles(arena, f, &args),
                    None => false,
                },
            };
            if !off_poles {
                return Truth::Unknown;
            }
            arena.node(id).for_each_child(|c| stack.push(c));
        }
        Truth::True
    }

    /// Are the arguments `args` of `f` known to be off its poles
    /// ([`Poles`]) at every point of their domain?
    fn off_poles(&mut self, arena: &Arena, f: Func, args: &[ExprId]) -> bool {
        let mut known = |c: ExprId, p: Props| Truth::from(self.query(arena, c, p));
        let arg = |i: u8| args.get(usize::from(i)).copied();
        match f.spec().poles {
            Poles::None => true,
            Poles::Zero(i) => arg(i).is_some_and(|c| known(c, Props::NONZERO).is_true()),
            Poles::NonPositiveIntegers(which) => which.iter().filter_map(|&i| arg(i)).all(|c| {
                known(c, Props::POSITIVE).is_true()
                    || known(c, Props::INTEGER).is_false()
                    || known(c, Props::REAL).is_false()
            }),
            // (`γ(s, 0) = 0` for a positive `s`)
            Poles::NonPositiveIntegerOrZero { integer, zero } => arg(integer).is_some_and(|s| {
                known(s, Props::POSITIVE).is_true()
                    || ((known(s, Props::INTEGER).is_false() || known(s, Props::REAL).is_false())
                        && arg(zero).is_some_and(|z| known(z, Props::NONZERO).is_true()))
            }),
            // `atan` at `±i`, `tanh` at `i(π/2 + kπ)`.
            Poles::Other if matches!(f, Func::Atan | Func::Tanh) => {
                arg(0).is_some_and(|c| known(c, Props::REAL).is_true())
            }
            Poles::One(_) | Poles::Other => false,
        }
    }

    /// Compute, bottom-up and without recursion, every node below `root`
    /// whose assumptions `compute(root)` asks for and that is not cached.
    ///
    /// Up to 0.40 `compute` recursed into the children, so a query on an
    /// expression a few thousand levels deep overflowed the stack of the
    /// calling thread (`exp(exp(…(x)))` of depth 2,000 in a thread with
    /// the default 2 MiB stack, debug build; building `exp` of depth 10⁴ on
    /// an 8 MiB main thread, since canonicalisation queries assumptions),
    /// which aborts the process.
    fn prime(&mut self, arena: &Arena, root: ExprId) {
        if self.cache.contains_key(&root) {
            return;
        }
        let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
        while let Some((id, expanded)) = stack.pop() {
            if self.cache.contains_key(&id) {
                continue;
            }
            if expanded {
                self.compute(arena, id);
                continue;
            }
            stack.push((id, true));
            for child in queried_children(arena, arena.node(id)) {
                if !self.cache.contains_key(&child) {
                    stack.push((child, false));
                }
            }
        }
    }

    /// Compute assumptions for an expression from its structure.
    ///
    /// This is the equivalent of SymPy's `_eval_is_*` methods, but
    /// dispatched via a single match on the node type.  The handlers ask
    /// for the assumptions of [`queried_children`] (computed beforehand by
    /// [`prime`](Self::prime), so the calls below are cache hits).
    fn compute(&mut self, arena: &Arena, id: ExprId) -> Assumptions {
        // Check cache first to avoid recomputation.
        if let Some(cached) = self.cache.get(&id) {
            return *cached;
        }

        let node = arena.node(id).clone();
        let result = match node {
            ExprNode::Num(nid) => self.compute_num(arena, nid),
            ExprNode::Symbol(sid) => compute_symbol(arena, sid),
            ExprNode::Pi => compute_pi(),
            ExprNode::E => compute_e(),
            ExprNode::ImaginaryUnit => compute_imaginary_unit(),
            ExprNode::Infinity => compute_infinity(),
            ExprNode::NegInfinity => compute_neg_infinity(),
            ExprNode::ComplexInfinity => compute_complex_infinity(),
            ExprNode::NaN => compute_nan(),
            ExprNode::Add(ref args) => self.compute_add(arena, args),
            ExprNode::Mul(ref args) => self.compute_mul(arena, args),
            ExprNode::Pow(base, exp) => self.compute_pow(arena, base, exp),
            ExprNode::Neg(inner) => self.compute_neg(arena, inner),
            ExprNode::Sin(inner) | ExprNode::Cos(inner) | ExprNode::Tan(inner) => {
                self.compute_trig(arena, inner)
            }
            ExprNode::Exp(inner) => self.compute_exp(arena, inner),
            ExprNode::Ln(inner) => self.compute_ln(arena, inner),
            ExprNode::Abs(inner) => self.compute_abs(arena, inner),
            ExprNode::Sinh(inner)
            | ExprNode::Tanh(inner)
            | ExprNode::Asinh(inner)
            | ExprNode::Atanh(inner) => self.compute_hyp_odd(arena, id, inner),
            ExprNode::Cosh(inner) => self.compute_cosh(arena, inner),
            ExprNode::Asin(inner) | ExprNode::Acos(inner) | ExprNode::Atan(inner) => {
                self.compute_inverse_trig(arena, id, inner)
            }
            ExprNode::Acosh(inner) => self.compute_acosh(arena, inner),
            // ── 0.2 additions: named constants, complex-analysis nodes, specials ──
            ExprNode::EulerGamma | ExprNode::Catalan => compute_positive_real_constant(),
            ExprNode::GoldenRatio => compute_golden_ratio(),
            ExprNode::Re(inner) | ExprNode::Im(inner) => self.compute_re_im(arena, inner),
            ExprNode::Arg(_) => compute_real_valued(),
            ExprNode::Conjugate(inner) => self.compute_conjugate(arena, inner),
            ExprNode::KroneckerDelta(..) => compute_kronecker_delta(),
            ExprNode::Floor(inner) | ExprNode::Ceiling(inner) | ExprNode::Sign(inner) => {
                self.compute_real_to_integer(arena, inner)
            }
            // ∫ₐᵇ f dx is real when the integrand and both bounds are real
            // (convergence is not asserted here — only the codomain).
            ExprNode::DefiniteIntegral(body, _, lo, hi) => {
                self.compute_all_real_to_real(arena, &[body, lo, hi])
            }
            ExprNode::Min(ref args) => self.compute_min_max(arena, args, true),
            ExprNode::Max(ref args) => self.compute_min_max(arena, args, false),
            // Every other function by its table entry (`Γ`, `erf`, `Si`,
            // `ln Γ`, `ψ⁽ᵐ⁾`, the library functions, …); a user
            // function, `Derivative`, `Integral`, formal nodes: nothing.
            _ => match node.func(arena) {
                Some((f, args)) => self.compute_func(arena, f, &args),
                None => Assumptions::default(),
            },
        };

        // Close the handler's facts under the implication rules *before*
        // caching, so that a property first asked for later (or first
        // reached through a parent's `compute`) gets the same answer as one
        // asked for directly.
        let mut result = result;
        result.forward_chain();

        // An expression whose symbols are pinned to values has the
        // properties of its value.
        if let Some(value) = self.pinned_rational(arena, id, &node) {
            result.merge(&Self::rational_assumptions(&value));
            self.pinned.insert(id, value);
        }

        // Exact sign of a univariate polynomial with rational coefficients in
        // a real-assumed symbol, when the structural rules left it open
        // (`3u² + 2u + 1` for `u ≥ 0`, `x² - 2x + 2` for real `x`, …).
        if matches!(node, ExprNode::Add(_))
            && result.query(Props::POSITIVE).is_none()
            && result.query(Props::NEGATIVE).is_none()
        {
            let extra = polynomial_sign_facts(arena, id);
            if extra != Assumptions::default() {
                result.merge(&extra);
                result.forward_chain();
            }
        }
        if result.is_contradictory() {
            tracing::debug!(
                node = ?arena.node(id),
                assumptions = %result,
                "assumptions: handler produced a contradictory set"
            );
        }

        // Cache the result.
        self.cache.insert(id, result);
        result
    }

    // ── Atom handlers ──────────────────────────────────────────────

    /// The exact value of a sum, product, negation or integer power `node`
    /// (the node `id`) of numbers, symbols pinned to a value
    /// ([`Assumptions::pinned_value`]) and subexpressions whose value is
    /// known ([`pinned`](Self::pinned)); `None` for anything else (one hash
    /// lookup per child until the first that is none of these).
    fn pinned_rational(&self, arena: &Arena, id: ExprId, node: &ExprNode) -> Option<Q> {
        if arena.free_symbol_mask(id) == 0 {
            return None;
        }
        let value = |c: ExprId| -> Option<Q> {
            match arena.node(c) {
                ExprNode::Num(n) => Some(arena.num(*n).clone()),
                ExprNode::Symbol(_) => {
                    let v = self.cache.get(&c)?.pinned_value()?;
                    Some(Q::from_integer(BigInt::from(v)))
                }
                _ => self.pinned.get(&c).cloned(),
            }
        };
        match node {
            ExprNode::Add(children) => children
                .iter()
                .try_fold(Q::zero(), |sum, &c| Some(sum + value(c)?)),
            ExprNode::Mul(children) => children
                .iter()
                .try_fold(Q::one(), |product, &c| Some(product * value(c)?)),
            ExprNode::Neg(c) => value(*c).map(|v| -v),
            ExprNode::Pow(b, e) => {
                let e = arena.as_num(*e)?;
                let base = value(*b)?;
                let k: i32 = e.is_integer().then(|| e.to_integer().to_i32())??;
                if (base.is_zero() && k < 0) || k.unsigned_abs() > 64 {
                    return None;
                }
                Some(num_traits::Pow::pow(base, k))
            }
            _ => None,
        }
    }

    fn compute_num(&self, arena: &Arena, nid: crate::base::node::NumId) -> Assumptions {
        Self::rational_assumptions(arena.num(nid))
    }

    /// The properties of the rational number `val`.
    fn rational_assumptions(val: &Q) -> Assumptions {
        let mut a = Assumptions::default();

        // All rationals are rational, real, algebraic, complex, finite.
        a.known_true |=
            Props::RATIONAL | Props::ALGEBRAIC | Props::REAL | Props::COMPLEX | Props::FINITE;
        a.known_false |=
            Props::INFINITE | Props::IMAGINARY | Props::TRANSCENDENTAL | Props::IRRATIONAL;

        if val.is_integer() {
            a.known_true |= Props::INTEGER;
        } else {
            a.known_false |=
                Props::INTEGER | Props::EVEN | Props::ODD | Props::PRIME | Props::COMPOSITE;
        }

        if val.is_zero() {
            a.known_true |= Props::ZERO
                | Props::EVEN
                | Props::NONNEGATIVE
                | Props::NONPOSITIVE
                | Props::INTEGER;
            a.known_false |= Props::NONZERO
                | Props::POSITIVE
                | Props::NEGATIVE
                | Props::ODD
                | Props::PRIME
                | Props::COMPOSITE;
        } else {
            a.known_true |= Props::NONZERO;
            a.known_false |= Props::ZERO;

            if val.is_positive() {
                a.known_true |= Props::POSITIVE | Props::NONNEGATIVE;
                a.known_false |= Props::NEGATIVE | Props::NONPOSITIVE;
            } else {
                a.known_true |= Props::NEGATIVE | Props::NONPOSITIVE;
                a.known_false |= Props::POSITIVE | Props::NONNEGATIVE;
            }

            // Even/odd for integers.
            if val.is_integer() {
                let int_val = val.to_integer();
                if (&int_val % BigInt::from(2)).is_zero() {
                    a.known_true.insert(Props::EVEN);
                    a.known_false.insert(Props::ODD);
                } else {
                    a.known_true.insert(Props::ODD);
                    a.known_false.insert(Props::EVEN);
                }

                // Prime check for small positive integers.  An integer
                // below 2 is neither prime nor composite (up to 0.60.0 the
                // two were left open for 1 and for a negative integer).
                if val.is_positive() {
                    let n: Option<u64> = int_val.try_into().ok();
                    if let Some(n) = n {
                        if is_small_prime(n) {
                            a.known_true.insert(Props::PRIME);
                            a.known_false.insert(Props::COMPOSITE);
                        } else if n > 1 {
                            a.known_false.insert(Props::PRIME);
                            a.known_true.insert(Props::COMPOSITE);
                        } else {
                            a.known_false |= Props::PRIME | Props::COMPOSITE;
                        }
                    }
                } else {
                    a.known_false |= Props::PRIME | Props::COMPOSITE;
                }
            }
        }

        a.forward_chain();
        a
    }

    // ── Composite handlers ─────────────────────────────────────────

    fn compute_add(
        &mut self,
        arena: &Arena,
        args: &smallvec::SmallVec<[ExprId; 6]>,
    ) -> Assumptions {
        let mut a = Assumptions::default();
        if args.is_empty() {
            return a;
        }

        // Collect child properties.
        let mut all_integer = true;
        let mut all_rational = true;
        let mut all_real = true;
        let mut all_complex = true;
        let mut all_finite = true;

        let mut all_nonneg = true;
        let mut any_positive = false;

        let mut all_nonpos = true;
        let mut any_negative = false;

        // One infinite term beside finite ones (`∞ + i`, which the canonical
        // sum keeps since 0.41): the sum is infinite.
        let mut infinite_terms = 0usize;
        let mut others_finite = true;
        // The infinite term is extended real (`±∞`), or not (`i·∞`).
        let mut infinite_extended_real = Truth::Unknown;
        // Finite terms: how many are imaginary (non-zero, `Re = 0`), and
        // whether every other one is real.
        let mut imaginary_terms = 0usize;
        let mut others_real = true;

        for &child in args.iter() {
            let child_a = self.compute(arena, child);
            let truth = |p: Props| Truth::from(child_a.query(p));

            if child_a.query(Props::INFINITE) == Some(true) {
                infinite_terms += 1;
                infinite_extended_real = truth(Props::EXTENDED_REAL);
            } else {
                if child_a.query(Props::FINITE) != Some(true) {
                    others_finite = false;
                }
                if truth(Props::IMAGINARY).is_true() {
                    imaginary_terms += 1;
                } else if !truth(Props::REAL).is_true() {
                    others_real = false;
                }
            }

            if child_a.query(Props::INTEGER) != Some(true) {
                all_integer = false;
            }
            if child_a.query(Props::RATIONAL) != Some(true) {
                all_rational = false;
            }
            if child_a.query(Props::REAL) != Some(true) {
                all_real = false;
            }
            if child_a.query(Props::COMPLEX) != Some(true) {
                all_complex = false;
            }
            if child_a.query(Props::FINITE) != Some(true) {
                all_finite = false;
            }

            if child_a.query(Props::POSITIVE) == Some(true) {
                any_positive = true;
            }
            if child_a.query(Props::NONNEGATIVE) != Some(true) {
                all_nonneg = false;
            }
            if child_a.query(Props::NEGATIVE) == Some(true) {
                any_negative = true;
            }
            if child_a.query(Props::NONPOSITIVE) != Some(true) {
                all_nonpos = false;
            }
        }

        if all_integer {
            a.known_true |= Props::INTEGER;
        }
        if all_rational {
            a.known_true |= Props::RATIONAL;
        }
        if all_real {
            a.known_true |= Props::REAL;
        }
        if all_complex {
            a.known_true |= Props::COMPLEX;
        }
        if all_finite {
            a.known_true |= Props::FINITE;
        }
        if infinite_terms == 1 && others_finite {
            a.known_false |= Props::FINITE;
        }
        // One imaginary term beside real ones has a non-zero imaginary part:
        // `1 + i` is non-real and non-zero (asked of a constant only, as the
        // direction of `(1 + i)·∞`), and `∞ + i` (or `i·∞ + 1`) is not
        // extended real, so it has no sign (up to 0.53 `(∞ + i).is_positive()`
        // and `((1 + i)·∞).is_finite()` were `None`).
        let finite_part_non_real = imaginary_terms == 1 && others_real;
        if infinite_terms == 1
            && others_finite
            && (infinite_extended_real.is_false()
                || (infinite_extended_real.is_true() && finite_part_non_real))
        {
            a.known_false |= Props::EXTENDED_REAL;
        }
        if infinite_terms == 0
            && finite_part_non_real
            && args.iter().all(|&c| arena.is_symbol_free(c))
        {
            a.known_true |= Props::NONZERO;
            a.known_false |= Props::REAL;
        }

        // Sign deduction: all nonneg with at least one positive → positive.
        if all_nonneg && any_positive {
            a.known_true |= Props::POSITIVE;
        } else if all_nonneg {
            a.known_true |= Props::NONNEGATIVE;
        }

        if all_nonpos && any_negative {
            a.known_true |= Props::NEGATIVE;
        } else if all_nonpos {
            a.known_true |= Props::NONPOSITIVE;
        }

        a.forward_chain();
        a
    }

    fn compute_mul(
        &mut self,
        arena: &Arena,
        args: &smallvec::SmallVec<[ExprId; 6]>,
    ) -> Assumptions {
        let mut a = Assumptions::default();
        if args.is_empty() {
            return a;
        }

        let mut all_integer = true;
        let mut all_rational = true;
        let mut all_real = true;
        let mut all_complex = true;
        let mut all_finite = true;
        let mut any_zero = false;
        let mut negative_count = 0u32;
        let mut all_nonzero = true;
        let mut sign_known = true;
        let mut imaginary_count: usize = 0;
        let mut real_count: usize = 0;
        let mut any_even: bool = false;
        let mut all_odd: bool = true;
        // Non-strict signs: factors known `≤ 0` (negative or non-positive)
        // flip the sign; a factor of unknown sign ends the deduction.
        let mut weak_flips = 0u32;
        let mut weak_sign_known = true;
        // A directed infinity `c·∞`: infinite factors (all extended real?)
        // beside finite non-zero ones, of which how many are non-real and
        // whether every other one is real.
        let mut infinite_factors = 0usize;
        let mut infinite_extended_real = true;
        let mut others_finite_nonzero = true;
        let mut non_real_factors = 0usize;
        let mut others_real = true;

        for &child in args.iter() {
            let child_a = self.compute(arena, child);
            let truth = |p: Props| Truth::from(child_a.query(p));

            if truth(Props::INFINITE).is_true() {
                infinite_factors += 1;
                if !truth(Props::EXTENDED_REAL).is_true() {
                    infinite_extended_real = false;
                }
            } else {
                if !truth(Props::FINITE).and(truth(Props::NONZERO)).is_true() {
                    others_finite_nonzero = false;
                }
                match truth(Props::REAL) {
                    Truth::True => {}
                    Truth::False => non_real_factors += 1,
                    Truth::Unknown => others_real = false,
                }
            }

            if child_a.query(Props::POSITIVE) == Some(true) {
                // no flip
            } else if child_a.query(Props::NEGATIVE) == Some(true)
                || child_a.query(Props::NONPOSITIVE) == Some(true)
            {
                weak_flips += 1;
            } else if child_a.query(Props::NONNEGATIVE) != Some(true) {
                weak_sign_known = false;
            }

            if child_a.query(Props::INTEGER) != Some(true) {
                all_integer = false;
            }
            if child_a.query(Props::RATIONAL) != Some(true) {
                all_rational = false;
            }
            if child_a.query(Props::REAL) != Some(true) {
                all_real = false;
            }
            if child_a.query(Props::COMPLEX) != Some(true) {
                all_complex = false;
            }
            if child_a.query(Props::FINITE) != Some(true) {
                all_finite = false;
            }

            if child_a.query(Props::ZERO) == Some(true) {
                any_zero = true;
            }
            if child_a.query(Props::NONZERO) != Some(true) {
                all_nonzero = false;
            }

            match child_a.query(Props::NEGATIVE) {
                Some(true) => {
                    negative_count += 1;
                }
                Some(false) => { /* positive or zero — doesn't flip sign */ }
                None => {
                    sign_known = false;
                }
            }

            if child_a.query(Props::EVEN) == Some(true) {
                any_even = true;
                all_odd = false;
            } else if child_a.query(Props::ODD) == Some(true) {
                // all_odd stays true
            } else {
                all_odd = false;
            }

            if child_a.query(Props::IMAGINARY) == Some(true) {
                imaginary_count += 1;
            }
            if child_a.query(Props::REAL) == Some(true) {
                real_count += 1;
            }
        }

        if all_integer {
            a.known_true |= Props::INTEGER;
            if any_even {
                a.known_true |= Props::EVEN;
                a.known_false |= Props::ODD;
            } else if all_odd && !args.is_empty() {
                a.known_true |= Props::ODD;
                a.known_false |= Props::EVEN;
            }
        }
        if all_rational {
            a.known_true |= Props::RATIONAL;
        }
        if all_real {
            a.known_true |= Props::REAL;
        }
        // Handle mix of real and imaginary factors.
        // imaginary * imaginary = real; real * imaginary = imaginary only for
        // real factors that are all non-zero: `imaginary` excludes 0 (it
        // implies non-zero and non-real), so `r·i` with a real `r` that may be
        // 0 is undecided (SymPy's `Mul._eval_real_imag`).  Up to 0.29 it was
        // imaginary, hence non-zero and non-real: `(r·i).is_real()` was
        // `Some(false)` and `|m·i|²` positive, both wrong at `r = m = 0`.
        if imaginary_count > 0 && real_count + imaginary_count == args.len() {
            if imaginary_count.is_multiple_of(2) {
                a.known_true |= Props::REAL;
            } else if all_nonzero {
                a.known_true |= Props::IMAGINARY;
            }
        }
        if all_complex {
            a.known_true |= Props::COMPLEX;
        }
        if all_finite {
            a.known_true |= Props::FINITE;
        }

        if any_zero && all_finite {
            a.known_true |= Props::ZERO;
        }

        if all_nonzero {
            a.known_true |= Props::NONZERO;
        }

        // Sign: product of reals — negative count determines sign.
        if all_real && sign_known && all_nonzero {
            if negative_count.is_multiple_of(2) {
                a.known_true |= Props::POSITIVE;
            } else {
                a.known_true |= Props::NEGATIVE;
            }
        }
        // A product of real factors of known non-strict sign (`4a²`, `a²b²`,
        // `−a²·b` for `b > 0`) is `≥ 0` or `≤ 0` by the number of factors
        // `≤ 0`, as in SymPy's `Mul._eval_pos_neg`.  Up to 0.31 only strict
        // signs counted: `a² ≥ 0` was proved for a real `a`, `4a² ≥ 0` and
        // `4a² + b² ≥ 0` were not.
        if all_real && weak_sign_known {
            if weak_flips.is_multiple_of(2) {
                a.known_true |= Props::NONNEGATIVE;
            } else {
                a.known_true |= Props::NONPOSITIVE;
            }
        }
        // `c·∞` with a finite non-zero `c` is infinite, and not extended real
        // when `c` is not real (one non-real factor beside real ones): `i·∞`
        // and `(1 + i)·∞` are not finite and have no sign.  Up to 0.53
        // `(i·∞).is_finite()` was `None` (SymPy 1.14: `False`).
        if infinite_factors > 0 && others_finite_nonzero {
            a.known_true |= Props::INFINITE;
            if infinite_extended_real && non_real_factors == 1 && others_real {
                a.known_false |= Props::EXTENDED_REAL;
            }
        }

        a.forward_chain();
        a
    }

    fn compute_pow(&mut self, arena: &Arena, base: ExprId, exp: ExprId) -> Assumptions {
        let mut a = Assumptions::default();

        let base_a = self.compute(arena, base);
        let exp_a = self.compute(arena, exp);

        // `0^e` for `e < 0` is `zoo` wherever it is taken (`x⁻¹` for `x`
        // declared zero was rational, real and finite up to 0.40).
        if base_a.query(Props::ZERO) == Some(true) && exp_a.query(Props::NEGATIVE) == Some(true) {
            return a;
        }

        // Where the base is 0, an exponent that may be negative makes a pole
        // (`0^(−1)`, `0^(−1/2)` are `zoo`, `0^(−i)` is nan).  For a base
        // with symbols the claims below are generic, as everywhere in this
        // module: they hold away from the poles (`1/x` is real for a real
        // `x`; see `may_be_infinite`).  A constant base has no "elsewhere":
        // a claim of a finite value (complex, real, rational, non-negative,
        // finite) needs it known nonzero, structurally or by a certified
        // value (`1/ln 3`, `1/(π − 3)`: the structural rules know few
        // constants nonzero), or an exponent known non-negative.  A hidden 0
        // has no such value (`max(−Γ(1/2), 0)` evaluates to an exact 0,
        // `atan(1/2) + atan(1/3) − π/4` to 0 within its error).  Up to 0.50
        // "real^integer is real" and "finite^finite is finite" called
        // `1/max(−Γ(1/2), 0)` (`1/0`, a decided `max` the constructors keep)
        // real and finite.
        let has = |s: &Assumptions, p: Props| s.known_true.contains(p);
        let off_pole = !is_constant(arena, base)
            || has(&base_a, Props::NONZERO)
            || has(&exp_a, Props::NONNEGATIVE)
            || (has(&base_a, Props::FINITE)
                && has(&exp_a, Props::FINITE)
                && certified_nonzero(arena, base));

        // If base and exp are both complex → result is complex.
        if off_pole && has(&base_a, Props::COMPLEX) && has(&exp_a, Props::COMPLEX) {
            a.known_true |= Props::COMPLEX;
        }

        // real^real → complex (at least).
        if off_pole && has(&base_a, Props::REAL) && has(&exp_a, Props::REAL) {
            a.known_true |= Props::COMPLEX;
        }

        // positive_base^real_exp → positive, real; for an infinite base only
        // ≥ 0 (`oo^r` is `oo`, 1 or 0).  Up to 0.40 also positive and real
        // there: `oo^(2x)` for a real `x` (0 at `x = −1`), `p²` for a `p`
        // declared positive and infinite (`+oo`).
        if base_a.query(Props::POSITIVE) == Some(true) && exp_a.query(Props::REAL) == Some(true) {
            a.known_true |= Props::NONNEGATIVE;
            if !self.may_be_infinite(arena, base) {
                a.known_true |= Props::POSITIVE | Props::REAL;
            }
        }

        // nonneg_base^positive_exp → nonneg (`x^oo` too); real when both
        // are finite (`2^oo` is `oo`).
        if base_a.query(Props::NONNEGATIVE) == Some(true)
            && exp_a.query(Props::POSITIVE) == Some(true)
        {
            a.known_true |= Props::NONNEGATIVE;
            if !self.may_be_infinite(arena, base) && !self.may_be_infinite(arena, exp) {
                a.known_true |= Props::REAL;
            }
        }

        // real_base^even_integer → nonneg
        if off_pole && has(&base_a, Props::REAL) && has(&exp_a, Props::EVEN) {
            a.known_true |= Props::NONNEGATIVE | Props::REAL;
        }

        // nonzero finite real^even integer → positive; negative^odd integer
        // → negative (SymPy `Pow._eval_is_extended_positive`/`_negative`).
        // Up to 0.39 `a²` was of unknown sign for a negative `a`, so the
        // poles `±√(−a²)` of `1/(x² + a²)` were "undecided" against an
        // interval of integration.
        let finite_nonzero_real = base_a.query(Props::REAL) == Some(true)
            && base_a.query(Props::NONZERO) == Some(true)
            && base_a.query(Props::FINITE) == Some(true);
        if finite_nonzero_real && exp_a.query(Props::EVEN) == Some(true) {
            a.known_true |= Props::POSITIVE | Props::NONZERO | Props::REAL;
        }
        if base_a.query(Props::NEGATIVE) == Some(true)
            && base_a.query(Props::FINITE) == Some(true)
            && exp_a.query(Props::ODD) == Some(true)
        {
            a.known_true |= Props::NEGATIVE | Props::NONZERO | Props::REAL;
        }

        // real_base^integer_exp → real
        if off_pole && has(&base_a, Props::REAL) && has(&exp_a, Props::INTEGER) {
            a.known_true |= Props::REAL;
        }

        // integer^nonneg_integer → integer
        if base_a.query(Props::INTEGER) == Some(true)
            && exp_a.query(Props::INTEGER) == Some(true)
            && exp_a.query(Props::NONNEGATIVE) == Some(true)
        {
            a.known_true |= Props::INTEGER;
        }

        // rational^integer → rational
        if off_pole && has(&base_a, Props::RATIONAL) && has(&exp_a, Props::INTEGER) {
            a.known_true |= Props::RATIONAL;
        }

        // finite^finite → finite
        if off_pole && has(&base_a, Props::FINITE) && has(&exp_a, Props::FINITE) {
            a.known_true |= Props::FINITE;
        }

        a.forward_chain();
        a
    }

    fn compute_neg(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        let mut a = self.compute(arena, inner);
        // Negation flips sign properties.
        let was_positive = a.query(Props::POSITIVE);
        let was_negative = a.query(Props::NEGATIVE);
        let was_nonneg = a.query(Props::NONNEGATIVE);
        let was_nonpos = a.query(Props::NONPOSITIVE);

        // Clear sign bits and re-set them flipped.  Primality does not carry
        // over either: `−p` is not prime for a prime `p` (`prime` implies
        // `positive`, so copying it made `−p` both signs), and `−n` is
        // prime for the non-prime `n = −2`.
        let signs = Props::POSITIVE
            | Props::NEGATIVE
            | Props::NONNEGATIVE
            | Props::NONPOSITIVE
            | Props::PRIME
            | Props::COMPOSITE;
        a.known_true.remove(signs);
        a.known_false.remove(signs);

        if was_positive == Some(true) {
            a.known_true |= Props::NEGATIVE;
            a.known_false |= Props::POSITIVE;
        }
        if was_positive == Some(false) {
            a.known_false |= Props::NEGATIVE;
        }
        if was_negative == Some(true) {
            a.known_true |= Props::POSITIVE;
            a.known_false |= Props::NEGATIVE;
        }
        if was_negative == Some(false) {
            a.known_false |= Props::POSITIVE;
        }
        if was_nonneg == Some(true) {
            a.known_true |= Props::NONPOSITIVE;
        }
        if was_nonpos == Some(true) {
            a.known_true |= Props::NONNEGATIVE;
        }

        a.forward_chain();
        a
    }

    fn compute_trig(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        let mut a = Assumptions::default();
        let inner_a = self.compute(arena, inner);

        // sin/cos/tan of real → real.
        if inner_a.query(Props::REAL) == Some(true) {
            a.known_true |= Props::REAL;
        }

        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX;
        }

        if inner_a.query(Props::FINITE) == Some(true) {
            a.known_true |= Props::FINITE;
        }

        a.forward_chain();
        a
    }

    fn compute_exp(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        let mut a = Assumptions::default();
        let inner_a = self.compute(arena, inner);

        // exp(real) → positive, real
        if inner_a.query(Props::REAL) == Some(true) {
            a.known_true |= Props::POSITIVE | Props::REAL | Props::NONZERO;
        }

        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX | Props::NONZERO;
        }

        if inner_a.query(Props::FINITE) == Some(true) {
            a.known_true |= Props::FINITE | Props::NONZERO;
        }

        a.forward_chain();
        a
    }

    fn compute_ln(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        let mut a = Assumptions::default();
        let inner_a = self.compute(arena, inner);

        // `ln 0 = zoo` (SymPy `log(0)`); complex and finite up to 0.40 for
        // an argument declared zero.
        if inner_a.query(Props::ZERO) == Some(true) {
            return a;
        }

        // ln(positive) → real; extended real only if the argument may be
        // infinite (`ln oo = oo`, which up to 0.40 was called real).
        if inner_a.query(Props::POSITIVE) == Some(true) {
            a.known_true |= Props::EXTENDED_REAL;
            if !self.may_be_infinite(arena, inner) {
                a.known_true |= Props::REAL;
            }
        }

        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX;
        }

        if inner_a.query(Props::FINITE) == Some(true) && inner_a.query(Props::NONZERO) == Some(true)
        {
            a.known_true |= Props::FINITE;
        }

        a.forward_chain();
        a
    }

    fn compute_abs(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        let mut a = Assumptions::default();
        let inner_a = self.compute(arena, inner);

        // abs(anything) → nonneg (extended real); real unless the argument
        // may be infinite (`|oo·x| = oo`, called real up to 0.40).
        a.known_true |= Props::NONNEGATIVE;
        if !self.may_be_infinite(arena, inner) {
            a.known_true |= Props::REAL;
        }

        if inner_a.query(Props::ZERO) == Some(true) {
            a.known_true |= Props::ZERO;
        }

        if inner_a.query(Props::NONZERO) == Some(true) {
            a.known_true |= Props::POSITIVE;
        }

        if inner_a.query(Props::FINITE) == Some(true) {
            a.known_true |= Props::FINITE;
        }

        if inner_a.query(Props::INTEGER) == Some(true) {
            a.known_true |= Props::INTEGER;
        }

        a.forward_chain();
        a
    }

    fn compute_hyp_odd(&mut self, arena: &Arena, id: ExprId, inner: ExprId) -> Assumptions {
        // sinh, tanh, asinh: real → real.  atanh: real only on (−1, 1)
        // (atanh 2 = 0.549… − (π/2)i).  Complex → complex.
        // Finite for a finite argument (away from the poles of `tanh`,
        // `atanh`): `sinh oo = oo`; up to 0.40 finite whatever the argument.
        let inner_a = self.compute(arena, inner);
        let mut a = Assumptions::default();
        if !self.may_be_infinite(arena, inner) {
            a.known_true |= Props::FINITE;
        }
        let real = inner_a.query(Props::REAL) == Some(true)
            && (!matches!(arena.node(id), ExprNode::Atanh(_))
                || self.known_in_unit_interval(arena, inner, false));
        if real {
            a.known_true |= Props::REAL;
        }
        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX;
        }
        a.forward_chain();
        a
    }

    fn compute_cosh(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        // cosh: real → real, positive (cosh(x) >= 1 for real x); finite for
        // a finite argument (`cosh oo = oo`).
        let inner_a = self.compute(arena, inner);
        let mut a = Assumptions::default();
        if !self.may_be_infinite(arena, inner) {
            a.known_true |= Props::FINITE;
        }
        if inner_a.query(Props::REAL) == Some(true) {
            a.known_true |= Props::REAL | Props::POSITIVE;
        }
        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX;
        }
        a.forward_chain();
        a
    }

    fn compute_inverse_trig(&mut self, arena: &Arena, id: ExprId, inner: ExprId) -> Assumptions {
        // atan: real → real.  asin, acos: real only on [−1, 1]
        // (asin 4 = π/2 − 2.06…i); acos is then non-negative.  Before 0.23
        // every real argument counted, which let `refine` drop |asin(4)|.
        // Finite for a finite argument (`asin oo = −oo·i`).
        let inner_a = self.compute(arena, inner);
        let mut a = Assumptions::default();
        if !self.may_be_infinite(arena, inner) {
            a.known_true |= Props::FINITE;
        }
        let is_atan = matches!(arena.node(id), ExprNode::Atan(_));
        if inner_a.query(Props::REAL) == Some(true)
            && (is_atan || self.known_in_unit_interval(arena, inner, true))
        {
            a.known_true |= Props::REAL;
            if matches!(arena.node(id), ExprNode::Acos(_)) {
                a.known_true |= Props::NONNEGATIVE;
            }
        }
        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX;
        }
        a.forward_chain();
        a
    }

    fn compute_acosh(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        // acosh: real and non-negative exactly on [1, ∞); for 0 < x < 1 it is
        // i·acos x (acosh(1/64) = 1.555…i), which the positive-argument rule
        // of 0.22 called real.
        // Finite for a finite argument (`acosh oo = oo`).
        let inner_a = self.compute(arena, inner);
        let mut a = Assumptions::default();
        if !self.may_be_infinite(arena, inner) {
            a.known_true |= Props::FINITE;
        }
        if inner_a.query(Props::REAL) == Some(true) {
            a.known_true |= Props::COMPLEX;
            if self.known_at_least_one(arena, inner) {
                a.known_true |= Props::REAL | Props::NONNEGATIVE;
            }
        }
        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX;
        }
        a.forward_chain();
        a
    }

    /// Can `e` be infinite at a point that its symbols' declarations allow,
    /// away from a pole?  Only when `e` contains `oo`, `-oo` or `zoo`, or a
    /// symbol [declared possibly infinite](symbol_may_be_infinite): an
    /// undeclared symbol is a finite complex number (decision D4).  A
    /// subtree known finite is not entered.  Iterative; reads the cache
    /// only (the handlers call it after computing the operand).
    ///
    /// The rules that read "`|z|` is real", "`sinh z` is finite", "`b^r` is
    /// positive for `b > 0`" hold for finite operands only; up to 0.40 they
    /// also fired for infinite ones (`|oo·x|`, `sinh y` for an
    /// `ExtendedReal` `y`, `oo^(2x)` for a real `x`, which is 0 at `x = −1`).
    fn may_be_infinite(&self, arena: &Arena, e: ExprId) -> bool {
        if self
            .cache
            .get(&e)
            .is_some_and(|a| a.query(Props::FINITE) == Some(true))
        {
            return false;
        }
        let mut stack = vec![e];
        let mut seen = rustc_hash::FxHashSet::default();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let cached = self.cache.get(&id);
            if cached.is_some_and(|a| a.query(Props::FINITE) == Some(true)) {
                continue;
            }
            if cached.is_some_and(|a| a.query(Props::INFINITE) == Some(true)) {
                return true;
            }
            match arena.node(id) {
                ExprNode::Infinity | ExprNode::NegInfinity | ExprNode::ComplexInfinity => {
                    return true;
                }
                ExprNode::Symbol(sid) => {
                    let a = cached
                        .copied()
                        .unwrap_or_else(|| compute_symbol(arena, *sid));
                    if symbol_may_be_infinite(&a) {
                        return true;
                    }
                }
                node => node.for_each_child(|c| stack.push(c)),
            }
        }
        false
    }

    /// Is `e` known to be an integer `≤ 0` (a pole of `Γ`)?
    fn is_nonpositive_integer(&mut self, arena: &Arena, e: ExprId) -> bool {
        let a = self.compute(arena, e);
        a.query(Props::INTEGER) == Some(true) && a.query(Props::NONPOSITIVE) == Some(true)
    }

    /// Is the real `e` known to lie in `[−1, 1]` (`closed`) or `(−1, 1)`?
    /// A rational literal, `sin`/`cos` of a real (closed only), `tanh` of a
    /// real (open).  Nothing else is decided: there are no interval bounds
    /// in the assumption system.
    fn known_in_unit_interval(&mut self, arena: &Arena, e: ExprId, closed: bool) -> bool {
        let one = crate::base::numeric::qi(1);
        match arena.node(e) {
            ExprNode::Num(nid) => {
                let r = num_traits::Signed::abs(arena.num(*nid));
                if closed { r <= one } else { r < one }
            }
            ExprNode::Sin(arg) | ExprNode::Cos(arg) if closed => {
                self.compute(arena, *arg).query(Props::REAL) == Some(true)
            }
            ExprNode::Tanh(arg) => self.compute(arena, *arg).query(Props::REAL) == Some(true),
            _ => false,
        }
    }

    /// Is `e` known to be a real number `≥ 1`?  A rational literal, or
    /// `cosh` of a real.
    fn known_at_least_one(&mut self, arena: &Arena, e: ExprId) -> bool {
        match arena.node(e) {
            ExprNode::Num(nid) => *arena.num(*nid) >= crate::base::numeric::qi(1),
            ExprNode::Cosh(arg) => self.compute(arena, *arg).query(Props::REAL) == Some(true),
            _ => false,
        }
    }

    /// `conjugate(z)` shares realness/imaginariness/finiteness with `z`
    /// (and is zero/non-zero exactly when `z` is).
    fn compute_conjugate(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        let inner_a = self.compute(arena, inner);
        let mut a = Assumptions::default();
        for p in [
            Props::REAL,
            Props::COMPLEX,
            Props::IMAGINARY,
            Props::FINITE,
            Props::INFINITE,
            Props::ZERO,
            Props::NONZERO,
            Props::RATIONAL,
            Props::INTEGER,
            Props::ALGEBRAIC,
            Props::POSITIVE,
            Props::NEGATIVE,
            Props::NONNEGATIVE,
            Props::NONPOSITIVE,
        ] {
            match inner_a.query(p) {
                Some(true) => a.known_true |= p,
                Some(false) => a.known_false |= p,
                None => {}
            }
        }
        a.forward_chain();
        a
    }

    /// A function by its entry in the function table: real on its
    /// [`RealOn`] domain, finite complex where the variant says so, and
    /// nothing at all where an argument is known to be at a pole
    /// ([`Poles`]: `Γ(n)`, `ψ(n)`, `ln Γ(n)`, `ψ⁽ᵏ⁾(n)` for an integer
    /// `n ≤ 0`, `Ei 0`, `Ci 0` are `zoo` or `±oo`, nowhere real or finite,
    /// which up to 0.40 they were called).  The one handler of the special
    /// functions without a handler of their own: up to 0.48 a hand list of
    /// node variants, which the library functions were missing from
    /// (`erfi(x)`, `Shi(x)`, `besselj(2, x)` for a real `x` were not known
    /// real).
    ///
    /// Realness is claimed on finite arguments only (`ln Γ(oo) = oo`,
    /// called real up to 0.40); a real order of `ψ⁽ⁿ⁾` is required
    /// (`polygamma(i, 2)`, SymPy's generalised polygamma `1.0747 + 1.9380i`,
    /// was called real up to 0.40).
    ///
    /// A function of constant arguments whose special values the
    /// constructors do not all fold ([`Constants::Evaluated`]) gets no
    /// claim: it is a number for evaluation to decide, and an unfolded
    /// exact zero (`subfactorial(1)`, `bernoulli(7)`, `chebyshev_t(3, 0)`,
    /// `rising_factorial(−3, 7)`, `B(1/2, −1/2)`) called real would let the
    /// generic rules for `1/c` and for the poles of `Γ` and `B` treat a
    /// hidden 0 as a nonzero real (`√2/subfactorial(1)` called real).
    fn compute_func(&mut self, arena: &Arena, f: Func, args: &[ExprId]) -> Assumptions {
        let spec = f.spec();
        let Some((&last, init)) = args.split_last() else {
            return Assumptions::default();
        };
        if !is_tabled(spec.real_on) || self.at_pole(arena, spec.poles, args) {
            return Assumptions::default();
        }
        if spec.constants == Constants::Evaluated && args.iter().all(|&c| is_constant(arena, c)) {
            return Assumptions::default();
        }
        let facts: smallvec::SmallVec<[Assumptions; 4]> =
            args.iter().map(|&c| self.compute(arena, c)).collect();
        let holds = |a: &Assumptions, p: Props| a.query(p) == Some(true);
        let all = |p: Props| facts.iter().all(|a| holds(a, p));
        let init_real = facts[..init.len()].iter().all(|a| holds(a, Props::REAL));
        let last_a = facts[init.len()];
        let (real, complex) = match spec.real_on {
            RealOn::Reals => (all(Props::REAL), all(Props::COMPLEX)),
            RealOn::RealLine => (all(Props::REAL), false),
            RealOn::PositiveReals => (
                init_real && holds(&last_a, Props::POSITIVE) && !self.may_be_infinite(arena, last),
                holds(&last_a, Props::COMPLEX),
            ),
            RealOn::NonNegativeReals => (
                init_real
                    && holds(&last_a, Props::NONNEGATIVE)
                    && !self.may_be_infinite(arena, last),
                holds(&last_a, Props::COMPLEX),
            ),
            RealOn::BelowOne => (
                init_real && holds(&last_a, Props::REAL) && self.known_below_one(arena, last),
                holds(&last_a, Props::COMPLEX),
            ),
            RealOn::UnitInterval { closed } => (
                all(Props::REAL) && self.known_in_unit_interval(arena, last, closed),
                false,
            ),
            RealOn::Polynomial { degree } => {
                let d = usize::from(degree);
                let degree_ok = facts
                    .get(d)
                    .is_some_and(|a| holds(a, Props::INTEGER) && holds(a, Props::NONNEGATIVE));
                let others =
                    |p: Props| facts.iter().enumerate().all(|(i, a)| i == d || holds(a, p));
                (
                    degree_ok && others(Props::REAL),
                    degree_ok && others(Props::COMPLEX),
                )
            }
            RealOn::BesselOrder => {
                let order = facts[0];
                let integer_order = holds(&order, Props::INTEGER) && holds(&last_a, Props::REAL);
                let positive_x = holds(&order, Props::REAL)
                    && holds(&last_a, Props::POSITIVE)
                    && !self.may_be_infinite(arena, last);
                (
                    args.len() == 2 && (integer_order || positive_x),
                    all(Props::COMPLEX),
                )
            }
            RealOn::NonNegativeIntegers => (all(Props::INTEGER) && all(Props::NONNEGATIVE), false),
            RealOn::AtLeastOne
            | RealOn::IntegerValued
            | RealOn::Everywhere
            | RealOn::Custom
            | RealOn::Unclaimed => (false, false),
        };
        let mut a = Assumptions::default();
        if real {
            a.known_true |= Props::REAL;
        }
        // Where the poles are not located, no argument can be known off them.
        if complex && spec.poles != Poles::Other {
            a.known_true |= Props::COMPLEX;
        }
        a.forward_chain();
        a
    }

    /// `min`/`max`: the table's claims ([`compute_func`](Self::compute_func):
    /// real when every argument is), and, for real arguments, what follows
    /// from the value being one of them (SymPy `MinMaxBase`,
    /// `Min._eval_is_positive`, …): a property every argument has
    /// (integer, rational, nonzero), `min` positive (non-negative) when
    /// every argument is and negative (non-positive) when one is, `max` the
    /// other way round.  Up to 0.50 no sign was known (`min(x, y)` for
    /// positive `x`, `y`; `sign(max(γ, 4))` stayed).
    fn compute_min_max(&mut self, arena: &Arena, args: &[ExprId], is_min: bool) -> Assumptions {
        let f = if is_min { Func::Min } else { Func::Max };
        let mut a = self.compute_func(arena, f, args);
        if !a.known_true.contains(Props::REAL) {
            return a;
        }
        let facts: smallvec::SmallVec<[Assumptions; 4]> =
            args.iter().map(|&c| self.compute(arena, c)).collect();
        let all = |p: Props| facts.iter().all(|s| s.known_true.contains(p));
        let any = |p: Props| facts.iter().any(|s| s.known_true.contains(p));
        // A bound below 0 needs one argument for a `min`, every argument
        // for a `max`; a bound above 0 the other way round.
        let below = |p: Props| if is_min { any(p) } else { all(p) };
        let above = |p: Props| if is_min { all(p) } else { any(p) };
        for (p, holds) in [
            (Props::NEGATIVE, below(Props::NEGATIVE)),
            (Props::NONPOSITIVE, below(Props::NONPOSITIVE)),
            (Props::POSITIVE, above(Props::POSITIVE)),
            (Props::NONNEGATIVE, above(Props::NONNEGATIVE)),
            (Props::INTEGER, all(Props::INTEGER)),
            (Props::RATIONAL, all(Props::RATIONAL)),
            (Props::NONZERO, all(Props::NONZERO)),
        ] {
            if holds {
                a.known_true |= p;
            }
        }
        a.forward_chain();
        a
    }

    /// Is an argument known to be at a pole of `poles`?
    fn at_pole(&mut self, arena: &Arena, poles: Poles, args: &[ExprId]) -> bool {
        let arg = |i: u8| args.get(usize::from(i)).copied();
        match poles {
            Poles::NonPositiveIntegers(which) => which
                .iter()
                .filter_map(|&i| arg(i))
                .any(|c| self.is_nonpositive_integer(arena, c)),
            Poles::Zero(i) => {
                arg(i).is_some_and(|c| self.compute(arena, c).query(Props::ZERO) == Some(true))
            }
            Poles::One(i) => arg(i).is_some_and(|c| {
                arena
                    .as_num(c)
                    .is_some_and(|q| *q == crate::base::numeric::qi(1))
            }),
            // (at the `zero` place the value is finite only for `re s > 0`)
            Poles::NonPositiveIntegerOrZero { integer, zero } => arg(integer).is_some_and(|s| {
                self.is_nonpositive_integer(arena, s)
                    || (arg(zero).is_some_and(|z| {
                        Truth::from(self.compute(arena, z).query(Props::ZERO)).is_true()
                    }) && !Truth::from(self.compute(arena, s).query(Props::POSITIVE)).is_true())
            }),
            Poles::None | Poles::Other => false,
        }
    }

    /// Is the real `e` known to be below 1?  Known non-positive, or a
    /// rational literal `< 1`.
    fn known_below_one(&mut self, arena: &Arena, e: ExprId) -> bool {
        if let Some(q) = arena.as_num(e) {
            return *q < crate::base::numeric::qi(1);
        }
        self.compute(arena, e).query(Props::NONPOSITIVE) == Some(true)
    }

    /// `re z`, `im z`: real for a finite `z`, extended real always (`re oo =
    /// oo`, called real up to 0.40).
    fn compute_re_im(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        self.compute(arena, inner);
        if !self.may_be_infinite(arena, inner) {
            return compute_real_valued();
        }
        let mut a = Assumptions::default();
        a.known_true |= Props::EXTENDED_REAL;
        a.known_false |= Props::IMAGINARY;
        a.forward_chain();
        a
    }

    /// Functions that are integer-valued on the reals (`floor`, `ceiling`, `sign`).
    fn compute_real_to_integer(&mut self, arena: &Arena, inner: ExprId) -> Assumptions {
        let inner_a = self.compute(arena, inner);
        let mut a = Assumptions::default();
        if inner_a.query(Props::REAL) == Some(true) {
            a.known_true |= Props::INTEGER | Props::REAL | Props::FINITE;
        }
        if inner_a.query(Props::COMPLEX) == Some(true) {
            a.known_true |= Props::COMPLEX;
        }
        a.forward_chain();
        a
    }

    /// Multi-argument functions that are real when every argument is real.
    fn compute_all_real_to_real(&mut self, arena: &Arena, args: &[ExprId]) -> Assumptions {
        let mut all_real = true;
        let mut all_complex = true;
        for &c in args {
            let ca = self.compute(arena, c);
            if ca.query(Props::REAL) != Some(true) {
                all_real = false;
            }
            if ca.query(Props::COMPLEX) != Some(true) {
                all_complex = false;
            }
        }
        let mut a = Assumptions::default();
        if all_real {
            a.known_true |= Props::REAL;
        }
        if all_complex {
            a.known_true |= Props::COMPLEX;
        }
        a.forward_chain();
        a
    }

    /// Store user-supplied symbol assumptions in the cache.
    ///
    /// The set is normalised with [`Assumptions::normalize_declared`].  A
    /// self-contradictory set (e.g. `Positive` together with `Negative`)
    /// is not stored: the public entry points (`Context::symbol_with`,
    /// `Ex::assume`, `Ex::refine_with`) reject one with
    /// [`SymplexError::ContradictoryAssumptions`](crate::base::errors::SymplexError::ContradictoryAssumptions)
    /// before calling this, so meeting one here is an internal bug (a
    /// `debug_assert!`).
    pub fn set_symbol_assumptions(&mut self, id: ExprId, assumptions: Assumptions) {
        self.set_all_symbol_assumptions([(id, assumptions)]);
    }

    /// [`set_symbol_assumptions`](Self::set_symbol_assumptions) for several
    /// symbols, in time linear in their number.  One at a time each would
    /// refill the cache with all that are declared: 50,000 symbols, which a
    /// JSON document of 2 MB can declare, take 9 s that way.
    pub(crate) fn set_all_symbol_assumptions(
        &mut self,
        sets: impl IntoIterator<Item = (ExprId, Assumptions)>,
    ) {
        let mut changed = false;
        for (id, mut assumptions) in sets {
            assumptions.normalize_declared();
            let consistent = !assumptions.is_contradictory();
            debug_assert!(
                consistent,
                "contradictory assumptions declared on symbol {id:?}: {assumptions}"
            );
            if consistent && self.declared.get(&id) != Some(&assumptions) {
                self.declared.insert(id, assumptions);
                changed = true;
            }
        }
        if !changed {
            return;
        }
        // Every derived entry may depend on this symbol: `z + 1` cached as
        // "sign unknown" stayed so after `z.assume(Positive)` (up to 0.29),
        // since a cached entry is returned without recomputation.  Drop
        // them all and keep only the stored declarations.
        self.cache.clear();
        self.pinned.clear();
        self.cache
            .extend(self.declared.iter().map(|(&k, &v)| (k, v)));
    }
}

/// Is `e` free of symbols (a number, a constant, a function of them)?
/// No `Symbol` node at all, bound or free: O(1) from the node's facts.
fn is_constant(arena: &Arena, e: ExprId) -> bool {
    !arena.facts(e).has_symbol()
}

/// Is the symbol-free `x` nonzero by a certified value
/// ([`Arena::part_signs`])?  Memoised in the arena
/// ([`FactKey::NonzeroValue`](crate::base::arena::FactKey::NonzeroValue)):
/// every `AssumptionCache` is fresh, and `eval`, `canon` and the complex
/// decomposition ask about the same powers again and again (unmemoised,
/// the `fuzz_roundtrip` corpus took 48% longer in 0.51 development).
fn certified_nonzero(arena: &Arena, x: ExprId) -> bool {
    use crate::base::arena::FactKey;
    use crate::base::truth::SignSet;
    if let Some(signs) = arena.constant_fact(x, FactKey::NonzeroValue) {
        return signs.is_subset(SignSet::NONZERO);
    }
    let nonzero = arena
        .part_signs(x)
        .is_some_and(|s| s.re.is_some() || s.im.is_some());
    let signs = if nonzero {
        SignSet::NONZERO
    } else {
        SignSet::UNKNOWN
    };
    arena.remember_constant_fact(x, FactKey::NonzeroValue, signs);
    nonzero
}

/// Does [`AssumptionCache::compute_func`] claim anything for functions
/// real on `real_on` (the variants it reads; the others have handlers of
/// their own, or no claim)?
fn is_tabled(real_on: RealOn) -> bool {
    match real_on {
        RealOn::Reals
        | RealOn::RealLine
        | RealOn::PositiveReals
        | RealOn::NonNegativeReals
        | RealOn::BelowOne
        | RealOn::UnitInterval { .. }
        | RealOn::Polynomial { .. }
        | RealOn::BesselOrder
        | RealOn::NonNegativeIntegers => true,
        RealOn::AtLeastOne
        | RealOn::IntegerValued
        | RealOn::Everywhere
        | RealOn::Custom
        | RealOn::Unclaimed => false,
    }
}

/// The children of `node` whose assumptions [`AssumptionCache::compute`]
/// asks for (its dispatch, mirrored), in the order the handler reads them.
/// A child missing here is still computed, by a recursive call.
fn queried_children(arena: &Arena, node: &ExprNode) -> smallvec::SmallVec<[ExprId; 6]> {
    use smallvec::smallvec;
    match node {
        ExprNode::Add(args) | ExprNode::Mul(args) => args.clone(),
        ExprNode::Pow(a, b) => smallvec![*a, *b],
        ExprNode::DefiniteIntegral(body, _, lo, hi) => smallvec![*body, *lo, *hi],
        ExprNode::Neg(x) => smallvec![*x],
        // The functions with a handler of their own (their argument) and
        // those of the table (`compute_func`): every argument.
        _ => match node.func(arena) {
            Some((f, args)) if has_own_handler(f) || is_tabled(f.spec().real_on) => {
                args.into_iter().collect()
            }
            _ => smallvec::SmallVec::new(),
        },
    }
}

/// The one-argument functions [`AssumptionCache::compute`] dispatches to a
/// handler of their own rather than to the table: the elementary functions
/// and `|·|`, `re`, `im`, `conjugate`, `⌊·⌋`, `⌈·⌉`, `sign`.
fn has_own_handler(f: crate::base::func::Func) -> bool {
    use crate::base::func::Func;
    f.elementary().is_some()
        || matches!(
            f,
            Func::Abs
                | Func::Re
                | Func::Im
                | Func::Conjugate
                | Func::Floor
                | Func::Ceiling
                | Func::Sign
        )
}

/// Is a symbol with the stored set `a` declared so that it may be
/// infinite?  Only a declaration that admits `±oo`/`zoo` does:
/// `Infinite`, `NotFinite`, `NotComplex`, or `ExtendedReal` without a
/// finiteness.  A symbol without such a declaration is a complex number
/// (decision D4), finite, even though its `finite` stays unknown as in
/// SymPy.
fn symbol_may_be_infinite(a: &Assumptions) -> bool {
    a.query(Props::FINITE) != Some(true)
        && (a.query(Props::INFINITE) == Some(true)
            || a.query(Props::FINITE) == Some(false)
            || a.query(Props::COMPLEX) == Some(false)
            || a.query(Props::EXTENDED_REAL) == Some(true))
}

/// `γ` and `G`: positive real constants whose (ir)rationality is unproven.
fn compute_positive_real_constant() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::POSITIVE
        | Props::NONNEGATIVE
        | Props::NONZERO
        | Props::REAL
        | Props::COMPLEX
        | Props::FINITE;
    a.known_false |= Props::NEGATIVE
        | Props::NONPOSITIVE
        | Props::ZERO
        | Props::INTEGER
        | Props::IMAGINARY
        | Props::INFINITE
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    // Deliberately unknown: RATIONAL, IRRATIONAL, ALGEBRAIC, TRANSCENDENTAL.
    a
}

/// `φ = (1+√5)/2`: positive, algebraic, irrational.
fn compute_golden_ratio() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::POSITIVE
        | Props::NONNEGATIVE
        | Props::NONZERO
        | Props::REAL
        | Props::COMPLEX
        | Props::FINITE
        | Props::ALGEBRAIC
        | Props::IRRATIONAL;
    a.known_false |= Props::NEGATIVE
        | Props::NONPOSITIVE
        | Props::ZERO
        | Props::INTEGER
        | Props::RATIONAL
        | Props::TRANSCENDENTAL
        | Props::IMAGINARY
        | Props::INFINITE
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    a
}

/// `re`, `im`, `arg`: real-valued by definition.
fn compute_real_valued() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::REAL | Props::COMPLEX;
    a.known_false |= Props::IMAGINARY;
    a
}

/// `δᵢⱼ ∈ {0, 1}`: a non-negative integer.
fn compute_kronecker_delta() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::INTEGER | Props::NONNEGATIVE | Props::FINITE;
    a.known_false |= Props::NEGATIVE;
    a.forward_chain();
    a
}

// ═══════════════════════════════════════════════════════════════════════════
// Constant property handlers (no arena access needed)
// ═══════════════════════════════════════════════════════════════════════════

fn compute_symbol(arena: &Arena, sid: SymbolId) -> Assumptions {
    // What was declared on it, in the symbol table.
    arena.symbol_assumptions(sid)
}

fn compute_pi() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::POSITIVE
        | Props::NONNEGATIVE
        | Props::NONZERO
        | Props::REAL
        | Props::EXTENDED_REAL
        | Props::COMPLEX
        | Props::FINITE
        | Props::TRANSCENDENTAL
        | Props::IRRATIONAL;
    a.known_false |= Props::NEGATIVE
        | Props::NONPOSITIVE
        | Props::ZERO
        | Props::INTEGER
        | Props::RATIONAL
        | Props::ALGEBRAIC
        | Props::IMAGINARY
        | Props::INFINITE
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    a
}

fn compute_e() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::POSITIVE
        | Props::NONNEGATIVE
        | Props::NONZERO
        | Props::REAL
        | Props::EXTENDED_REAL
        | Props::COMPLEX
        | Props::FINITE
        | Props::TRANSCENDENTAL
        | Props::IRRATIONAL;
    a.known_false |= Props::NEGATIVE
        | Props::NONPOSITIVE
        | Props::ZERO
        | Props::INTEGER
        | Props::RATIONAL
        | Props::ALGEBRAIC
        | Props::IMAGINARY
        | Props::INFINITE
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    a
}

fn compute_imaginary_unit() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |=
        Props::IMAGINARY | Props::ALGEBRAIC | Props::COMPLEX | Props::FINITE | Props::NONZERO;
    a.known_false |= Props::REAL
        | Props::EXTENDED_REAL
        | Props::RATIONAL
        | Props::INTEGER
        | Props::POSITIVE
        | Props::NEGATIVE
        | Props::NONNEGATIVE
        | Props::NONPOSITIVE
        | Props::ZERO
        | Props::INFINITE
        | Props::TRANSCENDENTAL
        | Props::IRRATIONAL
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    a
}

/// `oo`: positive, extended real, infinite — and therefore not finite, not
/// real and not complex (ℂ is finite).  Matches SymPy's model of `oo`
/// (`extended_positive`, `infinite`, `!finite`, `!real`, `!complex`).
fn compute_infinity() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::INFINITE
        | Props::EXTENDED_REAL
        | Props::POSITIVE
        | Props::NONNEGATIVE
        | Props::NONZERO;
    a.known_false |= Props::FINITE
        | Props::REAL
        | Props::COMPLEX
        | Props::NEGATIVE
        | Props::NONPOSITIVE
        | Props::ZERO
        | Props::INTEGER
        | Props::RATIONAL
        | Props::IRRATIONAL
        | Props::ALGEBRAIC
        | Props::TRANSCENDENTAL
        | Props::IMAGINARY
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    a.forward_chain();
    debug_assert!(!a.is_contradictory(), "oo: {a}");
    a
}

/// `-oo`: the mirror image of [`compute_infinity`].
fn compute_neg_infinity() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::INFINITE
        | Props::EXTENDED_REAL
        | Props::NEGATIVE
        | Props::NONPOSITIVE
        | Props::NONZERO;
    a.known_false |= Props::FINITE
        | Props::REAL
        | Props::COMPLEX
        | Props::POSITIVE
        | Props::NONNEGATIVE
        | Props::ZERO
        | Props::INTEGER
        | Props::RATIONAL
        | Props::IRRATIONAL
        | Props::ALGEBRAIC
        | Props::TRANSCENDENTAL
        | Props::IMAGINARY
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    a.forward_chain();
    debug_assert!(!a.is_contradictory(), "-oo: {a}");
    a
}

/// `zoo`: infinite with no direction — not extended real, so no sign.
fn compute_complex_infinity() -> Assumptions {
    let mut a = Assumptions::default();
    a.known_true |= Props::INFINITE | Props::NONZERO;
    a.known_false |= Props::FINITE
        | Props::EXTENDED_REAL
        | Props::REAL
        | Props::COMPLEX
        | Props::POSITIVE
        | Props::NEGATIVE
        | Props::NONNEGATIVE
        | Props::NONPOSITIVE
        | Props::ZERO
        | Props::INTEGER
        | Props::RATIONAL
        | Props::IRRATIONAL
        | Props::ALGEBRAIC
        | Props::TRANSCENDENTAL
        | Props::IMAGINARY
        | Props::EVEN
        | Props::ODD
        | Props::PRIME
        | Props::COMPOSITE;
    a.forward_chain();
    debug_assert!(!a.is_contradictory(), "zoo: {a}");
    a
}

/// `nan`: nothing can be said about it (it is not even `infinite`).
fn compute_nan() -> Assumptions {
    Assumptions::default()
}

// ═══════════════════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Simple primality test for small numbers.
/// Is the `u64` `n` prime?  Trial division by the primes below 40, then the
/// Miller–Rabin test with the first twelve primes as witnesses, which is
/// deterministic for every `n < 3.3·10²⁴` (Sorenson–Webster 2015), so for
/// all of `u64`.  Up to 0.33 this was trial division up to `√n`: half a
/// billion divisions for a 20-digit exponent, which the sign of
/// `sin(10^10321809999995599999)·∞` asks about (0.8 s to build it, 9.5 s
/// in a local `fuzz_roundtrip` run before 0.34).
fn is_small_prime(n: u64) -> bool {
    const WITNESSES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for p in WITNESSES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let mul = |a: u64, b: u64| ((u128::from(a) * u128::from(b)) % u128::from(n)) as u64;
    let pow = |mut b: u64, mut e: u64| {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = mul(r, b);
            }
            b = mul(b, b);
            e >>= 1;
        }
        r
    };
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    WITNESSES.iter().all(|&a| {
        let mut x = pow(a, d);
        if x == 1 || x == n - 1 {
            return true;
        }
        for _ in 1..s {
            x = mul(x, x);
            if x == n - 1 {
                return true;
            }
        }
        false
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════════════════
// Polynomial sign fallback (Sturm)
// ═══════════════════════════════════════════════════════════════════════════

/// Largest degree for which the Sturm-based sign fallback is attempted.
const POLY_SIGN_MAX_DEGREE: usize = 24;

/// Sign facts for `id` when it is a polynomial with rational coefficients
/// in exactly one symbol whose assumptions place it on a known part of the
/// real line.  Decided exactly with square-free factoring and Sturm
/// sequences; returns an empty set when not applicable or undecidable.
fn polynomial_sign_facts(arena: &Arena, id: ExprId) -> Assumptions {
    use crate::api::expr_poly_ext::poly_sign_on_interval;
    use crate::base::extended::Extended;
    use num_rational::Ratio;

    let mut facts = Assumptions::default();
    let syms = crate::base::walk::free_symbols(arena, id);
    let [var] = syms.as_slice() else {
        return facts;
    };
    let ExprNode::Symbol(sid) = arena.node(*var) else {
        return facts;
    };
    let sym = compute_symbol(arena, *sid);
    if sym.query(Props::REAL) != Some(true) {
        return facts;
    }
    let Some(f) = crate::poly::polybridge::expr_to_poly(arena, id, *var) else {
        return facts;
    };
    let deg = f.degree().unwrap_or(0);
    if deg == 0 || deg > POLY_SIGN_MAX_DEGREE {
        return facts;
    }

    // The symbol's domain as a closed interval plus whether the finite
    // endpoint is excluded (`x > 0` rather than `x ≥ 0`).
    let zero = Ratio::from_integer(BigInt::from(0));
    let (lo, hi, open_at) = if sym.query(Props::POSITIVE) == Some(true) {
        (
            Extended::Finite(zero.clone()),
            Extended::PosInf,
            Some(zero.clone()),
        )
    } else if sym.query(Props::NONNEGATIVE) == Some(true) {
        (Extended::Finite(zero.clone()), Extended::PosInf, None)
    } else if sym.query(Props::NEGATIVE) == Some(true) {
        (
            Extended::NegInf,
            Extended::Finite(zero.clone()),
            Some(zero.clone()),
        )
    } else if sym.query(Props::NONPOSITIVE) == Some(true) {
        (Extended::NegInf, Extended::Finite(zero.clone()), None)
    } else {
        (Extended::NegInf, Extended::PosInf, None)
    };

    // A polynomial that is positive (≥ 0) on the closed domain is so on the
    // open one; for strict positivity on an open-ended domain the excluded
    // endpoint may be a root, so re-count roots away from it.
    let strict_on_domain = |g: &crate::poly::Poly| -> bool {
        if poly_sign_on_interval(g, &lo, &hi, true) {
            return true;
        }
        let Some(a) = &open_at else {
            return false;
        };
        // g ≥ 0 on the closed domain, g(a) = 0, and no other root inside.
        if !poly_sign_on_interval(g, &lo, &hi, false) || !g.eval(a).is_zero() {
            return false;
        }
        let bound = crate::poly::sturm::cauchy_bound(g) + Ratio::from_integer(BigInt::from(1));
        let chain = crate::poly::sturm::SturmChain::new(g);
        let roots_closed = match (&lo, &hi) {
            (Extended::Finite(l), Extended::PosInf) => chain.count_roots_in_closed(l, &bound),
            (Extended::NegInf, Extended::Finite(h)) => chain.count_roots_in_closed(&(-bound), h),
            _ => return false,
        };
        roots_closed == 1
    };

    let neg_f = f.neg();
    if strict_on_domain(&f) {
        facts.assert_true(Props::POSITIVE);
    } else if poly_sign_on_interval(&f, &lo, &hi, false) {
        facts.assert_true(Props::NONNEGATIVE);
    } else if strict_on_domain(&neg_f) {
        facts.assert_true(Props::NEGATIVE);
    } else if poly_sign_on_interval(&neg_f, &lo, &hi, false) {
        facts.assert_true(Props::NONPOSITIVE);
    }
    if facts != Assumptions::default() {
        facts.assert_true(Props::REAL);
    }
    facts
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Assumptions basics ──────────────────────────────────────────

    #[test]
    fn default_assumptions_are_all_unknown() {
        let a = Assumptions::default();
        assert_eq!(a.query(Props::REAL), None);
        assert_eq!(a.query(Props::POSITIVE), None);
        assert_eq!(a.query(Props::INTEGER), None);
    }

    #[test]
    fn assert_true_and_query() {
        let mut a = Assumptions::default();
        a.assert_true(Props::POSITIVE);
        assert_eq!(a.query(Props::POSITIVE), Some(true));
    }

    #[test]
    fn assert_false_and_query() {
        let mut a = Assumptions::default();
        a.assert_false(Props::REAL);
        assert_eq!(a.query(Props::REAL), Some(false));
    }

    #[test]
    fn contradiction_detection() {
        let a = Assumptions {
            known_true: Props::POSITIVE,
            known_false: Props::POSITIVE,
        };
        assert!(a.is_contradictory());
    }

    // ── Forward chaining ────────────────────────────────────────────

    #[test]
    fn integer_implies_rational_real_complex() {
        let mut a = Assumptions::default();
        a.assert_true(Props::INTEGER);
        assert_eq!(a.query(Props::RATIONAL), Some(true));
        assert_eq!(a.query(Props::REAL), Some(true));
        assert_eq!(a.query(Props::COMPLEX), Some(true));
        assert_eq!(a.query(Props::FINITE), Some(true));
        assert_eq!(a.query(Props::ALGEBRAIC), Some(true));
        assert_eq!(a.query(Props::IMAGINARY), Some(false));
        assert_eq!(a.query(Props::INFINITE), Some(false));
    }

    #[test]
    fn positive_implies_extended_real_nonneg_nonzero() {
        let mut a = Assumptions::default();
        a.assert_true(Props::POSITIVE);
        assert_eq!(a.query(Props::NONNEGATIVE), Some(true));
        assert_eq!(a.query(Props::NONZERO), Some(true));
        assert_eq!(a.query(Props::EXTENDED_REAL), Some(true));
        assert_eq!(a.query(Props::REAL), None, "could be +oo");
        assert_eq!(a.query(Props::FINITE), None, "could be +oo");
        assert_eq!(a.query(Props::NEGATIVE), Some(false));
        assert_eq!(a.query(Props::ZERO), Some(false));
        // With finiteness the real line is recovered.
        a.assert_true(Props::FINITE);
        assert_eq!(a.query(Props::REAL), Some(true));
        assert_eq!(a.query(Props::COMPLEX), Some(true));
        assert!(!a.is_contradictory());
    }

    #[test]
    fn positive_and_infinite_is_consistent() {
        let mut a = Assumptions::default();
        a.assert_true(Props::POSITIVE);
        a.assert_true(Props::INFINITE);
        assert!(!a.is_contradictory(), "{a}");
        assert_eq!(a.query(Props::REAL), Some(false));
        assert_eq!(a.query(Props::COMPLEX), Some(false));
        assert_eq!(a.query(Props::EXTENDED_REAL), Some(true));
        // ¬ real ∧ extended_real → infinite
        let mut b = Assumptions::default();
        b.assert_true(Props::EXTENDED_REAL);
        b.assert_false(Props::REAL);
        assert_eq!(b.query(Props::INFINITE), Some(true));
    }

    #[test]
    fn normalize_declared_makes_signed_symbols_finite() {
        let mut pos = Assumptions::default();
        pos.assert_true(Props::POSITIVE);
        pos.normalize_declared();
        assert_eq!(pos.query(Props::FINITE), Some(true));
        assert_eq!(pos.query(Props::REAL), Some(true));
        pos.normalize_declared();
        assert_eq!(pos.query(Props::REAL), Some(true), "idempotent");

        let mut ext = Assumptions::default();
        ext.assert_true(Props::EXTENDED_REAL);
        ext.normalize_declared();
        assert_eq!(ext.query(Props::FINITE), None);

        let mut pos_inf = Assumptions::default();
        pos_inf.assert_true(Props::POSITIVE);
        pos_inf.assert_true(Props::INFINITE);
        pos_inf.normalize_declared();
        assert_eq!(pos_inf.query(Props::FINITE), Some(false));
        assert!(!pos_inf.is_contradictory());

        let mut not_real = Assumptions::default();
        not_real.assert_false(Props::REAL);
        not_real.normalize_declared();
        assert_eq!(not_real.query(Props::POSITIVE), Some(false));
    }

    #[test]
    fn zero_implies_even_integer_nonneg_nonpos() {
        let mut a = Assumptions::default();
        a.assert_true(Props::ZERO);
        assert_eq!(a.query(Props::EVEN), Some(true));
        assert_eq!(a.query(Props::INTEGER), Some(true));
        assert_eq!(a.query(Props::NONNEGATIVE), Some(true));
        assert_eq!(a.query(Props::NONPOSITIVE), Some(true));
        assert_eq!(a.query(Props::NONZERO), Some(false));
        assert_eq!(a.query(Props::POSITIVE), Some(false));
        assert_eq!(a.query(Props::NEGATIVE), Some(false));
    }

    #[test]
    fn not_complex_implies_not_real_not_integer() {
        let mut a = Assumptions::default();
        a.assert_false(Props::COMPLEX);
        assert_eq!(a.query(Props::REAL), Some(false));
        assert_eq!(a.query(Props::INTEGER), Some(false));
        assert_eq!(a.query(Props::RATIONAL), Some(false));
    }

    #[test]
    fn nonneg_and_nonzero_implies_positive() {
        let mut a = Assumptions::default();
        a.assert_true(Props::NONNEGATIVE);
        a.assert_true(Props::NONZERO);
        assert_eq!(a.query(Props::POSITIVE), Some(true));
    }

    #[test]
    fn nonneg_and_nonpos_implies_zero() {
        let mut a = Assumptions::default();
        a.assert_true(Props::NONNEGATIVE);
        a.assert_true(Props::NONPOSITIVE);
        assert_eq!(a.query(Props::ZERO), Some(true));
    }

    #[test]
    fn integer_and_not_even_implies_odd() {
        let mut a = Assumptions::default();
        a.assert_true(Props::INTEGER);
        a.assert_false(Props::EVEN);
        assert_eq!(a.query(Props::ODD), Some(true));
    }

    #[test]
    fn prime_implies_integer_positive() {
        let mut a = Assumptions::default();
        a.assert_true(Props::PRIME);
        assert_eq!(a.query(Props::INTEGER), Some(true));
        assert_eq!(a.query(Props::POSITIVE), Some(true));
        assert_eq!(a.query(Props::COMPOSITE), Some(false));
        assert_eq!(a.query(Props::RATIONAL), Some(true));
        assert_eq!(a.query(Props::NONZERO), Some(true));
    }

    // ── 0.2 forward-chain rules ─────────────────────────────────────────

    #[test]
    fn even_and_odd_imply_integer() {
        let mut e = Assumptions::default();
        e.assert_true(Props::EVEN);
        assert_eq!(e.query(Props::INTEGER), Some(true));
        assert_eq!(e.query(Props::RATIONAL), Some(true));
        assert_eq!(e.query(Props::ODD), Some(false));
        let mut o = Assumptions::default();
        o.assert_true(Props::ODD);
        assert_eq!(o.query(Props::INTEGER), Some(true));
        assert_eq!(o.query(Props::EVEN), Some(false));
        assert_eq!(o.query(Props::NONZERO), Some(true));
        assert_eq!(o.query(Props::ZERO), Some(false));
    }

    #[test]
    fn zero_full_chain() {
        let mut a = Assumptions::default();
        a.assert_true(Props::ZERO);
        for p in [
            Props::EVEN,
            Props::NONNEGATIVE,
            Props::NONPOSITIVE,
            Props::FINITE,
            Props::ALGEBRAIC,
            Props::RATIONAL,
            Props::INTEGER,
            Props::REAL,
            Props::COMPLEX,
            Props::EXTENDED_REAL,
        ] {
            assert_eq!(a.query(p), Some(true), "zero ⇒ {p}");
        }
        for p in [
            Props::NONZERO,
            Props::POSITIVE,
            Props::NEGATIVE,
            Props::ODD,
            Props::PRIME,
            Props::IRRATIONAL,
            Props::TRANSCENDENTAL,
            Props::IMAGINARY,
            Props::INFINITE,
        ] {
            assert_eq!(a.query(p), Some(false), "zero ⇒ ¬{p}");
        }
    }

    #[test]
    fn integer_rational_algebraic_complex_tower() {
        let mut i = Assumptions::default();
        i.assert_true(Props::INTEGER);
        assert_eq!(i.query(Props::RATIONAL), Some(true));
        let mut r = Assumptions::default();
        r.assert_true(Props::RATIONAL);
        assert_eq!(r.query(Props::ALGEBRAIC), Some(true));
        assert_eq!(r.query(Props::IRRATIONAL), Some(false));
        assert_eq!(r.query(Props::TRANSCENDENTAL), Some(false));
        let mut al = Assumptions::default();
        al.assert_true(Props::ALGEBRAIC);
        assert_eq!(al.query(Props::COMPLEX), Some(true));
        assert_eq!(al.query(Props::TRANSCENDENTAL), Some(false));
        // algebraic does not imply real (i is algebraic)
        assert_eq!(al.query(Props::REAL), None);
    }

    #[test]
    fn irrational_implies_real_nonzero_nonint() {
        let mut a = Assumptions::default();
        a.assert_true(Props::IRRATIONAL);
        assert_eq!(a.query(Props::REAL), Some(true));
        assert_eq!(a.query(Props::NONZERO), Some(true));
        assert_eq!(a.query(Props::ZERO), Some(false));
        assert_eq!(a.query(Props::INTEGER), Some(false));
        assert_eq!(a.query(Props::RATIONAL), Some(false));
        assert_eq!(a.query(Props::EVEN), Some(false));
        assert_eq!(a.query(Props::PRIME), Some(false));
        // √2 is irrational and algebraic: neither algebraic nor transcendental is decided
        assert_eq!(a.query(Props::ALGEBRAIC), None);
        assert_eq!(a.query(Props::TRANSCENDENTAL), None);
    }

    #[test]
    fn transcendental_real_implies_irrational_but_complex_alone_does_not() {
        let mut t = Assumptions::default();
        t.assert_true(Props::TRANSCENDENTAL);
        assert_eq!(
            t.query(Props::IRRATIONAL),
            None,
            "transcendental alone: unknown"
        );
        assert_eq!(t.query(Props::RATIONAL), Some(false));
        t.assert_true(Props::REAL);
        assert_eq!(t.query(Props::IRRATIONAL), Some(true));
        assert_eq!(t.query(Props::NONZERO), Some(true));
        // asserting the opposite order also works
        let mut t2 = Assumptions::default();
        t2.assert_true(Props::REAL);
        t2.assert_true(Props::TRANSCENDENTAL);
        assert_eq!(t2.query(Props::IRRATIONAL), Some(true));
    }

    #[test]
    fn positive_full_chain() {
        let mut a = Assumptions::default();
        a.assert_true(Props::POSITIVE);
        assert_eq!(a.query(Props::NONNEGATIVE), Some(true));
        assert_eq!(a.query(Props::NONZERO), Some(true));
        assert_eq!(a.query(Props::EXTENDED_REAL), Some(true));
        assert_eq!(a.query(Props::NONPOSITIVE), Some(false));
        assert_eq!(a.query(Props::NEGATIVE), Some(false));
        assert_eq!(a.query(Props::ZERO), Some(false));
        assert_eq!(a.query(Props::IMAGINARY), Some(false));
    }

    #[test]
    fn imaginary_implies_nonzero_complex_not_real() {
        let mut a = Assumptions::default();
        a.assert_true(Props::IMAGINARY);
        assert_eq!(a.query(Props::NONZERO), Some(true));
        assert_eq!(a.query(Props::ZERO), Some(false));
        assert_eq!(a.query(Props::COMPLEX), Some(true));
        assert_eq!(a.query(Props::REAL), Some(false));
        assert_eq!(a.query(Props::EXTENDED_REAL), Some(false));
        assert_eq!(a.query(Props::INTEGER), Some(false));
        assert_eq!(a.query(Props::POSITIVE), Some(false));
        assert_eq!(a.query(Props::EVEN), Some(false));
    }

    #[test]
    fn extended_real_rules() {
        let mut r = Assumptions::default();
        r.assert_true(Props::REAL);
        assert_eq!(r.query(Props::EXTENDED_REAL), Some(true));

        let mut ef = Assumptions::default();
        ef.assert_true(Props::EXTENDED_REAL);
        assert_eq!(ef.query(Props::REAL), None, "could be ±∞");
        ef.assert_true(Props::FINITE);
        assert_eq!(ef.query(Props::REAL), Some(true));

        let mut ne = Assumptions::default();
        ne.assert_false(Props::EXTENDED_REAL);
        assert_eq!(ne.query(Props::REAL), Some(false));
        assert_eq!(ne.query(Props::POSITIVE), Some(false));

        let mut nr = Assumptions::default();
        nr.assert_false(Props::REAL);
        assert_eq!(nr.query(Props::EXTENDED_REAL), None, "could be ±∞");
        nr.assert_true(Props::FINITE);
        assert_eq!(nr.query(Props::EXTENDED_REAL), Some(false));

        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        assert_eq!(
            cache.query(&arena, arena.infinity, Props::EXTENDED_REAL),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.neg_infinity, Props::EXTENDED_REAL),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.complex_infinity, Props::EXTENDED_REAL),
            Some(false)
        );
        assert_eq!(
            cache.query(&arena, arena.i_unit, Props::EXTENDED_REAL),
            Some(false)
        );
        assert_eq!(
            cache.query(&arena, arena.pi, Props::EXTENDED_REAL),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.one, Props::EXTENDED_REAL),
            Some(true)
        );
    }

    #[test]
    fn contradictions_from_new_chains() {
        let mut a = Assumptions::default();
        a.assert_true(Props::IRRATIONAL);
        a.assert_true(Props::ZERO);
        assert!(a.is_contradictory(), "irrational ∧ zero");

        let mut b = Assumptions::default();
        b.assert_true(Props::IMAGINARY);
        b.assert_true(Props::ZERO);
        assert!(b.is_contradictory(), "imaginary ∧ zero");

        let mut c = Assumptions::default();
        c.assert_true(Props::TRANSCENDENTAL);
        c.assert_true(Props::REAL);
        c.assert_true(Props::RATIONAL);
        assert!(c.is_contradictory(), "transcendental ∧ real ∧ rational");

        let mut d = Assumptions::default();
        d.assert_true(Props::EXTENDED_REAL);
        d.assert_true(Props::FINITE);
        d.assert_false(Props::REAL);
        assert!(d.is_contradictory(), "extended_real ∧ finite ∧ ¬real");

        let mut e = Assumptions::default();
        e.assert_true(Props::EVEN);
        e.assert_false(Props::INTEGER);
        assert!(e.is_contradictory(), "even ∧ ¬integer");

        let mut f = Assumptions::default();
        f.assert_true(Props::PRIME);
        f.assert_true(Props::NEGATIVE);
        assert!(f.is_contradictory(), "prime ∧ negative");

        let mut ok = Assumptions::default();
        ok.assert_true(Props::IRRATIONAL);
        ok.assert_true(Props::POSITIVE);
        assert!(!ok.is_contradictory());
    }

    // ── implies / negate / Display ─────────────────────────────────────────────

    #[test]
    fn implies_uses_derived_facts() {
        let mut pos = Assumptions::default();
        pos.assert_true(Props::POSITIVE);
        let real = Assumptions {
            known_true: Props::REAL,
            known_false: Props::empty(),
        };
        let ext_real = Assumptions {
            known_true: Props::EXTENDED_REAL,
            known_false: Props::empty(),
        };
        let not_neg = Assumptions {
            known_true: Props::empty(),
            known_false: Props::NEGATIVE,
        };
        assert!(pos.implies(&ext_real));
        assert!(pos.implies(&not_neg));
        assert!(!pos.implies(&real), "positive alone could be +oo");
        assert!(!real.implies(&pos));
        assert!(
            pos.implies(&Assumptions::default()),
            "everything implies nothing"
        );
        assert!(pos.implies(&pos));
        // unchained self still works
        let raw = Assumptions {
            known_true: Props::INTEGER,
            known_false: Props::empty(),
        };
        assert!(raw.implies(&real));
        // contradictory implies everything
        let bad = Assumptions {
            known_true: Props::ZERO,
            known_false: Props::ZERO,
        };
        assert!(bad.implies(&pos));
    }

    /// The order in which `generators` drops implied facts: were a fact
    /// before one it implies, both could be written down.
    #[test]
    fn weakest_first_lists_every_property_before_what_implies_it() {
        let set = |a: Assumption| Assumptions::default().with(a);
        let listed = WEAKEST_FIRST
            .iter()
            .fold(Props::empty(), |all, a| all | a.to_prop_value().0);
        assert_eq!(
            listed,
            PROP_NAMES.iter().fold(Props::empty(), |all, p| all | p.0)
        );
        for (i, &weaker) in WEAKEST_FIRST.iter().enumerate() {
            for &stronger in &WEAKEST_FIRST[i + 1..] {
                assert!(
                    !set(weaker).implies(&set(stronger)) || set(stronger).implies(&set(weaker)),
                    "{weaker:?} implies {stronger:?}, which stands after it"
                );
            }
        }
    }

    /// Every set that up to three assumptions declare is that of its
    /// generators, none of which can be left out, and every assumption is
    /// read back from its keyword.
    #[test]
    fn generators_say_all_and_nothing_twice() {
        let all: Vec<Assumption> = WEAKEST_FIRST
            .into_iter()
            .flat_map(|a| [a, a.negate()])
            .collect();
        for &a in &all {
            assert_eq!(Assumption::from_keyword(&a.keyword()), Some(a));
        }
        assert_eq!(Assumption::from_keyword("not positive"), None);
        assert_eq!(Assumption::from_keyword(""), None);

        let closure = |facts: &[Assumption]| {
            facts
                .iter()
                .fold(Assumptions::default(), |set, &a| set.with(a))
        };
        let mut seen = std::collections::HashSet::new();
        for &a in &all {
            for &b in &all {
                for &c in &all {
                    let mut set = closure(&[a, b, c]);
                    set.normalize_declared();
                    if set.is_contradictory() || !seen.insert(set) {
                        continue;
                    }
                    let facts = set.generators();
                    assert_eq!(closure(&facts), set, "{facts:?}");
                    for i in 0..facts.len() {
                        let mut fewer = facts.clone();
                        fewer.remove(i);
                        assert_ne!(closure(&fewer), set, "{facts:?} without {i}");
                    }
                }
            }
        }
        assert!(seen.len() > 200, "{}", seen.len());
        let mut positive = closure(&[Assumption::Positive]);
        positive.normalize_declared();
        assert_eq!(
            positive.generators(),
            [Assumption::Real, Assumption::Positive]
        );
    }

    #[test]
    fn negate_is_an_involution_and_flips_value() {
        let all = [
            Assumption::Complex,
            Assumption::Real,
            Assumption::Rational,
            Assumption::Integer,
            Assumption::Algebraic,
            Assumption::Transcendental,
            Assumption::Irrational,
            Assumption::Imaginary,
            Assumption::Positive,
            Assumption::Negative,
            Assumption::NonNegative,
            Assumption::NonPositive,
            Assumption::Zero,
            Assumption::NonZero,
            Assumption::Even,
            Assumption::Odd,
            Assumption::Prime,
            Assumption::Composite,
            Assumption::Finite,
            Assumption::Infinite,
            Assumption::ExtendedReal,
        ];
        for a in all {
            let n = a.negate();
            assert_ne!(a, n);
            assert_eq!(n.negate(), a, "{a:?}");
            let (p, v) = a.to_prop_value();
            let (np, nv) = n.to_prop_value();
            assert_eq!(p, np, "{a:?}");
            assert_eq!(v, !nv, "{a:?}");
        }
        assert_eq!(Assumption::NotZero.negate(), Assumption::Zero);
        assert_eq!(
            Assumption::NotExtendedReal.to_prop_value(),
            (Props::EXTENDED_REAL, false)
        );
    }

    #[test]
    fn display_lists_active_props() {
        assert_eq!(Assumptions::default().to_string(), "unknown");
        let a = Assumptions {
            known_true: Props::POSITIVE | Props::REAL,
            known_false: Props::ZERO,
        };
        assert_eq!(a.to_string(), "real, positive, !zero");
        let mut chained = Assumptions::default();
        chained.assert_true(Props::PRIME);
        let s = chained.to_string();
        assert!(s.starts_with("complex, real, rational, integer"), "{s}");
        assert!(s.contains("prime") && s.contains("!composite"), "{s}");
        assert_eq!(Props::empty().to_string(), "none");
        assert_eq!((Props::EVEN | Props::INTEGER).to_string(), "integer, even");
    }

    // ── Numeric assumptions ─────────────────────────────────────────

    #[test]
    fn zero_value_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let zero = arena.zero;
        assert_eq!(cache.query(&arena, zero, Props::ZERO), Some(true));
        assert_eq!(cache.query(&arena, zero, Props::INTEGER), Some(true));
        assert_eq!(cache.query(&arena, zero, Props::EVEN), Some(true));
        assert_eq!(cache.query(&arena, zero, Props::POSITIVE), Some(false));
    }

    #[test]
    fn one_value_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let one = arena.one;
        assert_eq!(cache.query(&arena, one, Props::POSITIVE), Some(true));
        assert_eq!(cache.query(&arena, one, Props::INTEGER), Some(true));
        assert_eq!(cache.query(&arena, one, Props::ODD), Some(true));
        assert_eq!(cache.query(&arena, one, Props::ZERO), Some(false));
    }

    #[test]
    fn neg_one_value_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let neg_one = arena.neg_one;
        assert_eq!(cache.query(&arena, neg_one, Props::NEGATIVE), Some(true));
        assert_eq!(cache.query(&arena, neg_one, Props::INTEGER), Some(true));
        assert_eq!(cache.query(&arena, neg_one, Props::ODD), Some(true));
    }

    #[test]
    fn rational_value_assumptions() {
        let mut arena = Arena::new();
        let r = arena.rational(1, 3);
        let mut cache = AssumptionCache::new();
        assert_eq!(cache.query(&arena, r, Props::RATIONAL), Some(true));
        assert_eq!(cache.query(&arena, r, Props::REAL), Some(true));
        assert_eq!(cache.query(&arena, r, Props::POSITIVE), Some(true));
        assert_eq!(cache.query(&arena, r, Props::INTEGER), Some(false));
    }

    #[test]
    fn prime_detection() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let seven = arena.int(7);
        assert_eq!(cache.query(&arena, seven, Props::PRIME), Some(true));
        let four = arena.int(4);
        assert_eq!(cache.query(&arena, four, Props::PRIME), Some(false));
        assert_eq!(cache.query(&arena, four, Props::COMPOSITE), Some(true));
    }

    // ── Constant assumptions ────────────────────────────────────────

    #[test]
    fn pi_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        assert_eq!(cache.query(&arena, arena.pi, Props::POSITIVE), Some(true));
        assert_eq!(cache.query(&arena, arena.pi, Props::REAL), Some(true));
        assert_eq!(
            cache.query(&arena, arena.pi, Props::TRANSCENDENTAL),
            Some(true)
        );
        assert_eq!(cache.query(&arena, arena.pi, Props::IRRATIONAL), Some(true));
        assert_eq!(cache.query(&arena, arena.pi, Props::RATIONAL), Some(false));
    }

    #[test]
    fn e_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        assert_eq!(
            cache.query(&arena, arena.e_const, Props::POSITIVE),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.e_const, Props::TRANSCENDENTAL),
            Some(true)
        );
    }

    #[test]
    fn imaginary_unit_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        assert_eq!(
            cache.query(&arena, arena.i_unit, Props::IMAGINARY),
            Some(true)
        );
        assert_eq!(cache.query(&arena, arena.i_unit, Props::REAL), Some(false));
        assert_eq!(
            cache.query(&arena, arena.i_unit, Props::COMPLEX),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.i_unit, Props::ALGEBRAIC),
            Some(true)
        );
    }

    #[test]
    fn infinity_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        assert_eq!(
            cache.query(&arena, arena.infinity, Props::INFINITE),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.infinity, Props::POSITIVE),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.infinity, Props::FINITE),
            Some(false)
        );
    }

    #[test]
    fn neg_infinity_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        assert_eq!(
            cache.query(&arena, arena.neg_infinity, Props::INFINITE),
            Some(true)
        );
        assert_eq!(
            cache.query(&arena, arena.neg_infinity, Props::NEGATIVE),
            Some(true)
        );
    }

    #[test]
    fn nan_assumptions() {
        let arena = Arena::new();
        let mut cache = AssumptionCache::new();
        // NaN: everything is unknown.
        for (prop, name) in PROP_NAMES {
            assert_eq!(cache.query(&arena, arena.nan, prop), None, "{name}");
        }
    }

    // ── Add propagation ─────────────────────────────────────────────

    #[test]
    fn add_positive_positive_is_positive() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();

        // Use known-positive constants (1 + 1 = 2).
        let two = arena.add(&[arena.one, arena.one]);
        assert_eq!(cache.query(&arena, two, Props::POSITIVE), Some(true));
        assert_eq!(cache.query(&arena, two, Props::INTEGER), Some(true));
    }

    // ── Mul propagation ─────────────────────────────────────────────

    #[test]
    fn mul_positive_negative_is_negative() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();

        let one = arena.one;
        let neg_one = arena.neg_one;
        let prod = arena.mul(&[one, neg_one]);
        // 1 * (-1) = -1
        assert_eq!(cache.query(&arena, prod, Props::NEGATIVE), Some(true));
    }

    // ── Pow propagation ─────────────────────────────────────────────

    #[test]
    fn pow_real_even_is_nonneg() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();

        let neg_one = arena.neg_one;
        let two = arena.int(2);
        let result = arena.pow(neg_one, two);
        // (-1)^2 = 1 — we know the exponent is even, base is real.
        assert_eq!(cache.query(&arena, result, Props::NONNEGATIVE), Some(true));
    }

    // ── is_small_prime ──────────────────────────────────────────────

    #[test]
    fn small_prime_test() {
        assert!(!is_small_prime(0));
        assert!(!is_small_prime(1));
        assert!(is_small_prime(2));
        assert!(is_small_prime(3));
        assert!(!is_small_prime(4));
        assert!(is_small_prime(5));
        assert!(is_small_prime(7));
        assert!(!is_small_prime(9));
        assert!(is_small_prime(11));
        assert!(is_small_prime(97));
        assert!(!is_small_prime(100));
        // Against trial division below 20,000, and at the top of u64.
        let trial = |n: u64| {
            n >= 2
                && (2..)
                    .take_while(|d| d * d <= n)
                    .all(|d| !n.is_multiple_of(d))
        };
        for n in 0..20_000u64 {
            assert_eq!(is_small_prime(n), trial(n), "{n}");
        }
        assert!(is_small_prime(18_446_744_073_709_551_557)); // largest u64 prime
        assert!(!is_small_prime(18_446_744_073_709_551_559)); // 41·163·269·8807·1165112831
        assert!(!is_small_prime(3_215_031_751)); // strong pseudoprime to 2, 3, 5, 7
        assert!(!is_small_prime(4_294_967_297)); // 641·6700417
    }

    // ── Hyperbolic / inverse trig propagation ───────────────────────

    #[test]
    fn sinh_of_real_is_real() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        // Use pi as a known-real value.
        let expr = arena.sinh(arena.pi);
        assert_eq!(cache.query(&arena, expr, Props::REAL), Some(true));
    }

    #[test]
    fn cosh_of_real_is_positive() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let expr = arena.cosh(arena.pi);
        assert_eq!(cache.query(&arena, expr, Props::POSITIVE), Some(true));
    }

    #[test]
    fn tanh_of_real_is_real() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let expr = arena.tanh(arena.pi);
        assert_eq!(cache.query(&arena, expr, Props::REAL), Some(true));
    }

    #[test]
    fn asin_of_real_is_real() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let expr = arena.asin(arena.one);
        assert_eq!(cache.query(&arena, expr, Props::REAL), Some(true));
    }

    #[test]
    fn product_with_i_is_imaginary() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let three = arena.int(3);
        let prod = arena.mul(&[three, arena.i_unit]); // 3*i
        assert_eq!(cache.query(&arena, prod, Props::IMAGINARY), Some(true));
    }

    #[test]
    fn product_i_times_i_is_real() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        // i*i canonicalizes to i^2 = -1 via canon_mul/canon_pow,
        // so check the assumption on that result.
        let prod = arena.mul(&[arena.i_unit, arena.i_unit]);
        assert_eq!(cache.query(&arena, prod, Props::REAL), Some(true));
    }

    /// A raw `Neg(p)` of a prime `p` copied `prime` (which implies
    /// `positive`) next to the flipped sign, a contradictory set: `−p` was
    /// "prime" (`−2` is not, SymPy `Integer(-2).is_prime` → `False`).
    /// Canonical construction folds `Neg` into `Mul(−1, …)`; the handler is
    /// still reachable through `intern`.
    #[test]
    fn neg_of_prime_is_not_prime() {
        let mut arena = Arena::new();
        let mut cache = AssumptionCache::new();
        let p = arena.symbol("p_neg_prime");
        let ExprNode::Symbol(sid) = *arena.node(p) else {
            unreachable!()
        };
        arena.set_symbol_assumptions(sid, Assumptions::default().with(Assumption::Prime));
        let neg = arena.intern(ExprNode::Neg(p));
        assert_eq!(cache.query(&arena, neg, Props::NEGATIVE), Some(true));
        assert_eq!(cache.query(&arena, neg, Props::PRIME), None);
        assert_eq!(cache.query(&arena, neg, Props::POSITIVE), Some(false));
        assert_eq!(cache.query(&arena, neg, Props::INTEGER), Some(true));
    }

    /// `queried_children` asks for the argument of exactly the functions of
    /// its 0.49 or-pattern besides the table (W6d: the list became
    /// `has_own_handler`).
    #[test]
    fn has_own_handler_is_the_old_list() {
        use crate::base::func::{Func::*, selected};
        let old = [
            Sin, Cos, Tan, Exp, Ln, Abs, Sinh, Tanh, Asinh, Atanh, Cosh, Asin, Acos, Atan, Acosh,
            Re, Im, Conjugate, Floor, Ceiling, Sign,
        ];
        assert_eq!(selected(has_own_handler), old.into_iter().collect());
    }
}
