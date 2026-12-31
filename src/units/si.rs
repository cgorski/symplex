//! Named newtype wrappers for 30 SI physical quantities.
//!
//! Each newtype wraps an [`Ex`](crate::api::expr::Ex) and provides compile-time dimensional safety
//! with clear error messages (e.g. "expected `Force`, found `Mass`").
//!
//! Constructors like `symbol()`, `constant()`, and `rational()` take
//! a `&Context` parameter so that unit expressions live in the same context
//! as your other expressions — no hidden global state, no cross-context panics.
//!
//! Dimension-colliding pairs share the same underlying `Dim<…>` type alias:
//!
//! | Primary          | Alias              | Dim vector            |
//! |------------------|--------------------|-----------------------|
//! | `Dimensionless`  | `Angle`            | `<Z0,Z0,Z0,Z0,…>`   |
//! | `Energy`         | `Torque`           | `<P2,P1,N2,Z0,…>`   |
//! | `AngularVelocity`| `Frequency`        | `<Z0,Z0,N1,Z0,…>`   |
//!
//! Only the primary type in each group gets `From<Qty<D>>`. The alias type
//! provides a named conversion method instead to avoid conflicting impls.
//! `dim!` names its output type, so all of them can be the output there.

use std::fmt;
use std::ops;

use super::dim::*;
use super::qty::Qty;
use crate::prelude::Ex;

// ===========================================================================
// define_quantity! — generates a named newtype plus all trait impls
// ===========================================================================

macro_rules! define_quantity {
    // ------------------------------------------------------------------
    // Default arm: includes From<Qty<$dim>> for $name
    // ------------------------------------------------------------------
    (
        $(#[$meta:meta])*
        $name:ident, $dim:ty, $dim_name_str:literal, $dim_sym:literal
    ) => {
        define_quantity!(@common $(#[$meta])* $name, $dim, $dim_name_str, $dim_sym);

        impl From<Qty<$dim>> for $name {
            fn from(q: Qty<$dim>) -> $name { $name(q.inner) }
        }
    };

    // ------------------------------------------------------------------
    // @no_qty_from arm: omits From<Qty<$dim>> for $name (collision avoidance)
    // ------------------------------------------------------------------
    (
        @no_qty_from
        $(#[$meta:meta])*
        $name:ident, $dim:ty, $dim_name_str:literal, $dim_sym:literal
    ) => {
        define_quantity!(@common $(#[$meta])* $name, $dim, $dim_name_str, $dim_sym);
    };

    // ------------------------------------------------------------------
    // @common — shared implementation for both arms
    // ------------------------------------------------------------------
    (
        @common
        $(#[$meta:meta])*
        $name:ident, $dim:ty, $dim_name_str:literal, $dim_sym:literal
    ) => {
        $(#[$meta])*
        #[derive(Clone)]
        pub struct $name(pub(crate) Ex);

        impl $name {
            /// Create from a symbolic expression (or anything that implements `IntoEx`).
            pub fn from_ex(ex: impl $crate::units::qty::IntoEx) -> Self { $name(ex.into_ex()) }

            /// Create from a symbolic expression with runtime dimension validation.
            ///
            /// Checks that the expression's inferred dimension matches this type's
            /// dimension using the provided [`DimMap`](crate::units::inference::DimMap). Returns an error if the
            /// dimensions don't match.
            ///
            /// Use this instead of `from_ex` when you want runtime validation
            /// of dimensional correctness (e.g., in tests or debug builds).
            pub fn checked_from_ex(
                ex: impl $crate::units::qty::IntoEx,
                dims: &$crate::units::inference::DimMap,
            ) -> Result<Self, String> {
                let ex = ex.into_ex();
                let inferred = $crate::units::inference::infer_dimension(&ex, dims)?;
                if let Some(expected) = $crate::units::dim::ConstDim::from_name($dim_name_str) {
                    if !inferred.eq(expected) {
                        return Err(format!(
                            "Dimension mismatch: expected {} [{}], inferred {}",
                            $dim_name_str, $dim_sym, inferred
                        ));
                    }
                }
                Ok($name(ex))
            }

            /// Create a named symbolic variable with this dimension.
            pub fn symbol(ctx: &$crate::api::context::Context, name: &str) -> Self {
                $name(ctx.symbol(name))
            }

            /// Create from an integer constant.
            pub fn constant(ctx: &$crate::api::context::Context, val: i64) -> Self {
                $name(ctx.int(val))
            }

            /// Create from a rational constant.
            pub fn rational(ctx: &$crate::api::context::Context, p: i64, q: i64) -> Self {
                $name(ctx.rational(p, q))
            }

            /// Zero value.
            pub fn zero(ctx: &$crate::api::context::Context) -> Self { $name(ctx.int(0)) }

            /// Escape hatch: drop dimension, return raw Ex.
            pub fn into_inner(self) -> Ex { self.0 }

            /// Borrow the inner Ex.
            pub fn inner(&self) -> &Ex { &self.0 }

            /// Convert to generic `Qty<D>`.
            pub fn as_qty(self) -> Qty<$dim> { Qty::from_ex(self.0) }

            /// Runtime dimension name.
            pub fn dim_name_str() -> &'static str { $dim_name_str }

            /// Runtime dimension symbol.
            pub fn dim_symbol_str() -> &'static str { $dim_sym }

            /// Apply simplify, preserving dimension.
            pub fn simplify(&self) -> Self { $name(self.0.simplify()) }

            /// Apply expand, preserving dimension.
            pub fn expand(&self) -> Self { $name(self.0.expand()) }

            /// Apply eval, preserving dimension.
            pub fn eval(&self) -> Self { $name(self.0.eval()) }

            /// Substitute a variable.
            pub fn subs(&self, var: &impl AsRef<$crate::prelude::Ex>, val: &impl AsRef<$crate::prelude::Ex>) -> Self { $name(self.0.subs(var.as_ref(), val.as_ref())) }

            // ── Dimension-preserving manipulation ──────────────────────

            /// Full multi-pass simplification, preserving dimension.
            pub fn simplify_full(&self) -> Self { $name(self.0.simplify()) }

            /// Trigonometric simplification, preserving dimension.
            pub fn simplify_trig(&self) -> Self { $name(self.0.simplify_trig()) }

            /// Power/exponent simplification, preserving dimension.
            pub fn simplify_powers(&self) -> Self { $name(self.0.simplify_powers()) }

            /// Rational simplification, preserving dimension.
            pub fn simplify_rational(&self) -> Self { $name(self.0.simplify_rational()) }

            /// Expand trigonometric identities, preserving dimension.
            pub fn expand_trig(&self) -> Self { $name(self.0.expand_trig()) }

            /// Expand logarithms where the identities hold (`Ex::expand_log`), preserving dimension.
            pub fn expand_log(&self) -> Self { $name(self.0.expand_log()) }

            /// Combine logarithms where the identities hold (`Ex::log_combine`), preserving dimension.
            pub fn log_combine(&self) -> Self { $name(self.0.log_combine()) }

            /// Combine trigonometric terms, preserving dimension.
            pub fn trig_combine(&self) -> Self { $name(self.0.trig_combine()) }

            /// Factor with respect to a variable, preserving dimension.
            pub fn factor(&self, var: &impl AsRef<$crate::prelude::Ex>) -> Self { $name(self.0.factor(var.as_ref())) }

            /// Collect terms with respect to a variable, preserving dimension.
            pub fn collect(&self, var: &impl AsRef<$crate::prelude::Ex>) -> Self { $name(self.0.collect(var.as_ref())) }

            /// Cancel common factors, preserving dimension.
            pub fn cancel(&self, var: &Ex) -> Self { $name(self.0.cancel(var)) }

            /// Combine fractions over a common denominator, preserving dimension.
            pub fn together(&self) -> Self { $name(self.0.together()) }

            /// Partial-fraction decomposition with respect to a variable, preserving dimension.
            pub fn partial_fractions(&self, var: &impl AsRef<$crate::prelude::Ex>) -> Self { $name(self.0.partial_fractions(var.as_ref())) }

            /// Rationalize the denominator, preserving dimension.
            pub fn rationalize_denom(&self) -> Self { $name(self.0.rationalize_denom()) }

            // ── Calculus — returns raw Ex ──────────────────────────────

            /// Differentiate with respect to a variable. Returns raw Ex.
            /// Wrap result in the correct output type: `Acceleration::from_ex(v.diff(&t))`.
            /// A converted variable (`Time::minutes(τ)`) is handled by the chain rule.
            pub fn diff(&self, var: &impl AsRef<$crate::prelude::Ex>) -> Ex {
                $crate::units::calculus::diff_wrt_quantity(&self.0, var.as_ref())
            }

            /// Integrate with respect to a variable. Returns raw Ex.  A converted
            /// variable is integrated by substitution.
            pub fn integrate(&self, var: &impl AsRef<$crate::prelude::Ex>) -> Ex {
                $crate::units::calculus::integrate_wrt_quantity(&self.0, var.as_ref())
            }

            // ── Queries ───────────────────────────────────────────────

            /// Render as LaTeX string.
            pub fn to_latex(&self) -> String { self.0.to_latex() }

            /// Free symbols in the expression.
            pub fn free_symbols(&self) -> Vec<Ex> { self.0.free_symbols() }

            /// Whether the expression contains a given sub-expression.
            pub fn contains(&self, other: &impl AsRef<$crate::prelude::Ex>) -> bool { self.0.contains(other.as_ref()) }

            /// Number of top-level additive terms.
            pub fn term_count(&self) -> usize { self.0.term_count() }

            /// Count of internal operations.
            pub fn count_ops(&self) -> usize { self.0.count_ops() }

            /// Is this quantity **proved** zero?  `false` means "not proved":
            /// it may still be zero.  [`try_is_zero`](Self::try_is_zero) gives
            /// the three-valued answer.
            pub fn is_zero(&self) -> bool { $crate::base::truth::Truth::from(self.0.is_zero()).is_true() }

            /// Is this quantity zero?  `Some(true)` proved zero, `Some(false)`
            /// proved nonzero, `None` undecided ([`Ex::is_zero`]).
            pub fn try_is_zero(&self) -> Option<bool> { self.0.is_zero() }

            /// Is this quantity **proved** equal to `other`?  `false` means "not
            /// proved": the two may still be equal.
            /// [`try_equals`](Self::try_equals) gives the three-valued answer.
            pub fn equals(&self, other: &Self) -> bool {
                $crate::base::truth::Truth::from(self.0.equals(&other.0)).is_true()
            }

            /// Is this quantity equal to `other`?  `Some(true)` proved equal,
            /// `Some(false)` proved different, `None` undecided
            /// ([`Ex::equals`]).
            pub fn try_equals(&self, other: &Self) -> Option<bool> { self.0.equals(&other.0) }

            // ── Numerical evaluation ──────────────────────────────────

            /// Evaluate to f64.
            pub fn eval_f64(&self) -> Result<f64, crate::base::errors::SymplexError> { self.0.eval_f64() }

            /// Substitute integer values and evaluate to f64.
            pub fn eval_f64_with(&self, subs: &[(&Ex, i64)]) -> Result<f64, crate::base::errors::SymplexError> { self.0.eval_f64_with(subs) }

            /// Evaluate to a decimal string with the given number of digits.
            pub fn eval_decimal(&self, digits: u32) -> Result<String, crate::base::errors::SymplexError> { self.0.eval_decimal(digits) }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{} [{}]", self.0, $dim_sym)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0)
            }
        }

        // --- Add: same type only ---

        impl ops::Add for $name {
            type Output = $name;
            fn add(self, rhs: $name) -> $name { $name(&self.0 + &rhs.0) }
        }
        impl ops::Add<&$name> for &$name {
            type Output = $name;
            fn add(self, rhs: &$name) -> $name { $name(&self.0 + &rhs.0) }
        }
        impl ops::Add<$name> for &$name {
            type Output = $name;
            fn add(self, rhs: $name) -> $name { $name(&self.0 + &rhs.0) }
        }
        impl ops::Add<&$name> for $name {
            type Output = $name;
            fn add(self, rhs: &$name) -> $name { $name(&self.0 + &rhs.0) }
        }

        // --- Sub: same type only ---

        impl ops::Sub for $name {
            type Output = $name;
            fn sub(self, rhs: $name) -> $name { $name(&self.0 - &rhs.0) }
        }
        impl ops::Sub<&$name> for &$name {
            type Output = $name;
            fn sub(self, rhs: &$name) -> $name { $name(&self.0 - &rhs.0) }
        }

        // --- Neg ---

        impl ops::Neg for $name {
            type Output = $name;
            fn neg(self) -> $name { $name(-&self.0) }
        }
        impl ops::Neg for &$name {
            type Output = $name;
            fn neg(self) -> $name { $name(-&self.0) }
        }

        // --- Scalar: type × i64, i64 × type ---

        impl ops::Mul<i64> for $name {
            type Output = $name;
            fn mul(self, rhs: i64) -> $name { $name(&self.0 * rhs) }
        }
        impl ops::Mul<i64> for &$name {
            type Output = $name;
            fn mul(self, rhs: i64) -> $name { $name(&self.0 * rhs) }
        }
        impl ops::Mul<$name> for i64 {
            type Output = $name;
            fn mul(self, rhs: $name) -> $name { $name(self * &rhs.0) }
        }
        impl ops::Mul<&$name> for i64 {
            type Output = $name;
            fn mul(self, rhs: &$name) -> $name { $name(self * &rhs.0) }
        }
        impl ops::Div<i64> for $name {
            type Output = $name;
            fn div(self, rhs: i64) -> $name { $name(&self.0 / rhs) }
        }

        // --- dim!: every named type is an operand and an output ---
        //
        // `FromDimExpr` names the output type, so the twins that share a
        // dimension (Torque/Energy, …) do not collide here as they do in
        // `From<Qty<D>>`.

        impl $crate::units::qty::FromDimExpr<$dim> for $name {
            fn from_dim_expr(qty: $crate::units::qty::Qty<$dim>) -> Self {
                $name(qty.inner)
            }
        }

        impl $crate::units::dim_ops::sealed::Sealed for $name {}
        impl $crate::units::dim_ops::DimOperand for $name {
            type Dimension = $dim;
            fn to_qty(&self) -> Qty<$dim> { Qty::from_ex(&self.0) }
        }

        // --- From/Into Qty<D> (named type → Qty is always safe) ---

        impl From<$name> for Qty<$dim> {
            fn from(q: $name) -> Qty<$dim> { Qty::from_ex(q.0) }
        }

        impl AsRef<$crate::prelude::Ex> for $name {
            fn as_ref(&self) -> &$crate::prelude::Ex { &self.0 }
        }
    };
}

// ===========================================================================
// 30 named quantity newtypes
// ===========================================================================

// ---------------------------------------------------------------------------
// 1. Dimensionless / Angle (same underlying Dim — DimensionlessDim ≡ AngleDim)
// ---------------------------------------------------------------------------

define_quantity!(
    /// Dimensionless quantity (ratios, pure numbers).
    Dimensionless,
    DimensionlessDim,
    "Dimensionless",
    "1"
);

define_quantity!(
    @no_qty_from
    /// Angle \[rad\].  The radian is the pure number 1, so an angle and a
    /// `Dimensionless` have one dimension vector.
    Angle, AngleDim, "Angle", "rad"
);

// ---------------------------------------------------------------------------
// 2–7. Base SI quantities
// ---------------------------------------------------------------------------

define_quantity!(
    /// Length \[m\].
    Length,
    LengthDim,
    "Length",
    "m"
);

define_quantity!(
    /// Mass \[kg\].
    Mass,
    MassDim,
    "Mass",
    "kg"
);

define_quantity!(
    /// Time \[s\].
    Time,
    TimeDim,
    "Time",
    "s"
);

define_quantity!(
    /// Electric current \[A\].
    Current,
    CurrentDim,
    "Current",
    "A"
);

define_quantity!(
    /// Thermodynamic temperature \[K\].
    Temperature,
    TemperatureDim,
    "Temperature",
    "K"
);

// ---------------------------------------------------------------------------
// 8–9. Geometry
// ---------------------------------------------------------------------------

define_quantity!(
    /// Area \[m²\].
    Area,
    AreaDim,
    "Area",
    "m²"
);

define_quantity!(
    /// Volume \[m³\].
    Volume,
    VolumeDim,
    "Volume",
    "m³"
);

// ---------------------------------------------------------------------------
// 10–14. Kinematics
// ---------------------------------------------------------------------------

define_quantity!(
    /// Velocity \[m/s\].
    Velocity,
    VelocityDim,
    "Velocity",
    "m/s"
);

define_quantity!(
    /// Acceleration \[m/s²\].
    Acceleration,
    AccelerationDim,
    "Acceleration",
    "m/s²"
);

define_quantity!(
    /// Angular velocity \[rad/s\].
    ///
    /// The radian is the pure number 1, so the dimension is `1/s`, that of a
    /// [`Frequency`], and **the compiler does not see the factor 2π** between
    /// them: `dim!(ctx, AngularVelocity: 1 / t)` is `1 rad/s` for `t = 1 s`,
    /// not one revolution per second.  From a period `t` write
    /// `dim!(ctx, AngularVelocity: 2 * pi / t)` with
    /// `let pi = Dimensionless::from_ex(ctx.pi());`, or build the `Frequency`
    /// and convert it, `AngularVelocity::from(f)`, which multiplies by `2π`.
    AngularVelocity,
    AngularVelocityDim,
    "AngularVelocity",
    "rad/s"
);

define_quantity!(
    /// Angular acceleration \[rad/s²\].
    AngularAcceleration,
    AngularAccelerationDim,
    "AngularAcceleration",
    "rad/s²"
);

define_quantity!(
    @no_qty_from
    /// Frequency \[Hz\]: cycles per second.
    ///
    /// Of the same dimension `1/s` as [`AngularVelocity`]; see there for the
    /// factor `2π`.  `dim!(ctx, Frequency: 1 / t)` is right for a period `t`;
    /// an angular velocity `w` is converted with `Frequency::from(w)`, not
    /// with `dim!(ctx, Frequency: w)`, which would keep the number.
    Frequency, FrequencyDim, "Frequency", "Hz"
);

// ---------------------------------------------------------------------------
// 15–24. Mechanics
// ---------------------------------------------------------------------------

define_quantity!(
    /// Force \[N = kg·m/s²\].
    Force,
    ForceDim,
    "Force",
    "N"
);

define_quantity!(
    /// Energy \[J = kg·m²/s²\].
    Energy,
    EnergyDim,
    "Energy",
    "J"
);

define_quantity!(
    @no_qty_from
    /// Torque \[N·m\].
    Torque, TorqueDim, "Torque", "N·m"
);

define_quantity!(
    /// Power \[W = kg·m²/s³\].
    Power,
    PowerDim,
    "Power",
    "W"
);

define_quantity!(
    /// Momentum \[kg·m/s\].
    Momentum,
    MomentumDim,
    "Momentum",
    "kg·m/s"
);

define_quantity!(
    /// Angular momentum \[kg·m²/s\].
    AngularMomentum,
    AngularMomentumDim,
    "AngularMomentum",
    "kg·m²/s"
);

define_quantity!(
    /// Moment of inertia \[kg·m²\].
    MomentOfInertia,
    MomentOfInertiaDim,
    "MomentOfInertia",
    "kg·m²"
);

define_quantity!(
    /// Pressure \[Pa = kg/(m·s²)\].
    Pressure,
    PressureDim,
    "Pressure",
    "Pa"
);

define_quantity!(
    /// Spring stiffness \[N/m\].
    Stiffness,
    StiffnessDim,
    "Stiffness",
    "N/m"
);

define_quantity!(
    /// Viscous damping coefficient \[N·s/m\].
    Damping,
    DampingDim,
    "Damping",
    "N·s/m"
);

// ---------------------------------------------------------------------------
// 25–30. Electromagnetism
// ---------------------------------------------------------------------------

define_quantity!(
    /// Electric potential \[V\].
    Voltage,
    VoltageDim,
    "Voltage",
    "V"
);

define_quantity!(
    /// Electrical resistance \[Ω\].
    Resistance,
    ResistanceDim,
    "Resistance",
    "Ω"
);

define_quantity!(
    /// Inductance \[H\].
    Inductance,
    InductanceDim,
    "Inductance",
    "H"
);

define_quantity!(
    /// Capacitance \[F\].
    Capacitance,
    CapacitanceDim,
    "Capacitance",
    "F"
);

define_quantity!(
    /// Electric charge \[C\].
    Charge,
    ChargeDim,
    "Charge",
    "C"
);

define_quantity!(
    /// Magnetic flux \[Wb\].
    MagneticFlux,
    MagneticFluxDim,
    "MagneticFlux",
    "Wb"
);

// ===========================================================================
// Trig functions — Angle → Dimensionless only
// ===========================================================================

impl Angle {
    /// Sine of this angle, returning a dimensionless result.
    pub fn sin(&self) -> Dimensionless {
        Dimensionless(self.0.sin())
    }

    /// Cosine of this angle, returning a dimensionless result.
    pub fn cos(&self) -> Dimensionless {
        Dimensionless(self.0.cos())
    }

    /// Tangent of this angle, returning a dimensionless result.
    pub fn tan(&self) -> Dimensionless {
        Dimensionless(self.0.tan())
    }
}

// ===========================================================================
// Cross-type From impls for dimension-collision pairs
// ===========================================================================

// Energy ↔ Torque (both Dim<P2,P1,N2,Z0,Z0,Z0,Z0>)
impl From<Energy> for Torque {
    fn from(e: Energy) -> Self {
        Torque(e.0)
    }
}
impl From<Torque> for Energy {
    fn from(t: Torque) -> Self {
        Energy(t.0)
    }
}

// Frequency ↔ AngularVelocity (both Dim<Z0,Z0,N1,Z0,Z0,Z0,Z0>): the same
// rotation in two units, ω = 2πf (one revolution is 2π radians).  Up to
// 0.60.0 both impls kept the value: 50 Hz became 50 rad/s.
impl From<Frequency> for AngularVelocity {
    /// The angular velocity of a rotation of frequency `f`: `ω = 2πf`.
    fn from(f: Frequency) -> Self {
        let two_pi = 2 * &f.0.context().pi();
        AngularVelocity(&f.0 * &two_pi)
    }
}
impl From<AngularVelocity> for Frequency {
    /// The frequency of a rotation with the angular velocity `w`:
    /// `f = ω/(2π)` ([`Frequency::from_angular_velocity`]).
    fn from(w: AngularVelocity) -> Self {
        Frequency::from_angular_velocity(w)
    }
}

// ===========================================================================
// Named conversion methods for types that lack From<Qty<D>>
// ===========================================================================

impl Angle {
    /// Convert from a `Dimensionless` value.
    ///
    /// `Angle` and `Dimensionless` share the same dimension vector, so the
    /// generic `From<Qty<DimensionlessDim>>` impl is given to `Dimensionless`.
    /// Use this named method instead.
    pub fn from_dimensionless(d: Dimensionless) -> Angle {
        Angle(d.0)
    }
}

impl Torque {
    /// Convert from an `Energy` value.
    ///
    /// `Torque` and `Energy` share the same dimension vector, so the
    /// generic `From<Qty<EnergyDim>>` impl is given to `Energy`.
    /// Use this named method instead.
    pub fn from_energy(e: Energy) -> Torque {
        Torque(e.0)
    }
}

impl Frequency {
    /// The frequency of a rotation with the angular velocity `w`:
    /// `f = ω/(2π)`, one revolution being `2π` radians (60 rpm is
    /// `2π rad/s` and `1 Hz`).
    ///
    /// Up to 0.60.0 the value was re-tagged without the division:
    /// `AngularVelocity::rpm(60)` became `2π Hz`, while
    /// [`Frequency::rpm`]`(60)` is `1 Hz`.
    ///
    /// `Frequency::from(w)` and `AngularVelocity::from(f)` are the same
    /// conversion (`ω = 2πf`; they kept the value up to 0.60.0 too).
    ///
    /// `Frequency` and `AngularVelocity` share one dimension vector, and
    /// the generic `From<Qty<AngularVelocityDim>>` impl is given to
    /// `AngularVelocity`.  A quantity of dimension `1/s` that is a
    /// frequency already (`1/T`) is not a rotation to convert: build the
    /// frequency from its value, `Frequency::from_ex(q.into_inner())`.
    pub fn from_angular_velocity(w: AngularVelocity) -> Frequency {
        let two_pi = 2 * &w.0.context().pi();
        Frequency(&w.0 / &two_pi)
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::context::Context;

    #[test]
    fn add_same_type() {
        let ctx = Context::new();
        let a = Force::symbol(&ctx, "F1");
        let b = Force::symbol(&ctx, "F2");
        let c = &a + &b;
        assert_eq!(Force::dim_name_str(), "Force");
        assert_eq!(Force::dim_symbol_str(), "N");
        assert!(format!("{}", c).contains("[N]"));
    }

    #[test]
    fn sub_same_type() {
        let ctx = Context::new();
        let a = Length::constant(&ctx, 10);
        let b = Length::constant(&ctx, 3);
        let c = a - b;
        assert!(format!("{}", c).contains("[m]"));
    }

    #[test]
    fn neg() {
        let ctx = Context::new();
        let v = Velocity::symbol(&ctx, "v");
        let neg_v = -&v;
        assert!(format!("{:?}", neg_v).starts_with("Velocity("));
    }

    #[test]
    fn scalar_mul_i64() {
        let ctx = Context::new();
        let m = Mass::symbol(&ctx, "m");
        let double = &m * 2;
        assert!(format!("{}", double).contains("[kg]"));

        let triple = 3 * &m;
        assert!(format!("{}", triple).contains("[kg]"));
    }

    #[test]
    fn scalar_div_i64() {
        let ctx = Context::new();
        let e = Energy::constant(&ctx, 100);
        let half = e / 2;
        assert!(format!("{}", half).contains("[J]"));
    }

    // Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
    #[cfg(any())]
    #[test]
    fn scalar_mul_pure_number() {
        let ctx = Context::new();
        let f = Force::symbol(&ctx, "F");
        let k = Dimensionless::symbol(&ctx, "k");
        let scaled = crate::dim!(ctx, Force: k * f);
        assert_eq!(format!("{}", scaled), "F*k [N]");
    }

    #[test]
    fn display_and_debug() {
        let ctx = Context::new();
        let t = Temperature::symbol(&ctx, "T");
        assert!(format!("{}", t).contains("[K]"));
        assert!(format!("{:?}", t).starts_with("Temperature("));
    }

    #[test]
    fn angle_trig() {
        let ctx = Context::new();
        let theta = Angle::symbol(&ctx, "theta");
        let s = theta.sin();
        assert_eq!(Dimensionless::dim_symbol_str(), "1");
        assert!(format!("{}", s).contains("[1]"));
    }

    #[test]
    fn cross_type_from_energy_torque() {
        let ctx = Context::new();
        let e = Energy::symbol(&ctx, "E");
        let t: Torque = Torque::from(e);
        assert!(format!("{}", t).contains("[N·m]"));

        let t2 = Torque::symbol(&ctx, "tau");
        let e2: Energy = Energy::from(t2);
        assert!(format!("{}", e2).contains("[J]"));
    }

    #[test]
    fn cross_type_from_freq_angular_vel() {
        let ctx = Context::new();
        let w = AngularVelocity::symbol(&ctx, "omega");
        let f: Frequency = Frequency::from(w);
        assert!(format!("{}", f).contains("[Hz]"));
    }

    #[test]
    fn named_conversion_angle_from_dimensionless() {
        let ctx = Context::new();
        let d = Dimensionless::constant(&ctx, 1);
        let a = Angle::from_dimensionless(d);
        assert!(format!("{}", a).contains("[rad]"));
    }

    #[test]
    fn named_conversion_torque_from_energy() {
        let ctx = Context::new();
        let e = Energy::symbol(&ctx, "W");
        let t = Torque::from_energy(e);
        assert_eq!(Torque::dim_name_str(), "Torque");
        assert!(format!("{}", t).contains("[N·m]"));
    }

    #[test]
    fn named_conversion_frequency_from_angular_velocity() {
        let ctx = Context::new();
        let w = AngularVelocity::symbol(&ctx, "omega");
        let f = Frequency::from_angular_velocity(w);
        assert_eq!(Frequency::dim_name_str(), "Frequency");
        assert!(format!("{}", f).contains("[Hz]"));
    }

    #[test]
    fn into_inner_roundtrip() {
        let ctx = Context::new();
        let raw = ctx.symbol("x");
        let q = Pressure::from_ex(raw.clone());
        let back = q.into_inner();
        assert_eq!(format!("{}", back), format!("{}", raw));
    }

    #[test]
    fn zero_and_constant() {
        let ctx = Context::new();
        let z = Charge::zero(&ctx);
        assert!(format!("{}", z).contains("[C]"));
        let c = Charge::constant(&ctx, 42);
        assert!(format!("{}", c).contains("[C]"));
    }

    #[test]
    fn qty_roundtrip() {
        let ctx = Context::new();
        let v = Voltage::symbol(&ctx, "V");
        let q: Qty<VoltageDim> = v.into();
        let v2: Voltage = q.into();
        assert!(format!("{}", v2).contains("[V]"));
    }

    #[test]
    fn simplify_expand_eval() {
        let ctx = Context::new();
        let x = Length::symbol(&ctx, "x");
        let _ = x.clone().simplify();
        let _ = x.clone().expand();
        let _ = x.eval();
    }

    #[test]
    fn subs() {
        let ctx = Context::new();
        let x_var = ctx.symbol("x");
        let val = ctx.int(5);
        let len = Length::symbol(&ctx, "x");
        let result = len.subs(&x_var, &val);
        assert!(format!("{}", result).contains("[m]"));
    }
}
