//! Compile-time dimensional analysis for physical quantities.
//!
//! This module provides type-safe physical quantity tracking using phantom types
//! and typenum type-level integers. Named newtypes like [`Force`](crate::units::si::Force),
//! [`Voltage`](crate::units::si::Voltage), and [`Energy`](crate::units::si::Energy) produce
//! clear compiler error messages ("expected Force, found Mass") while the generic
//! [`Qty`](crate::units::qty::Qty) type handles exotic dimension combinations.
//!
//! # Architecture
//!
//! - **Named newtypes** (30 types): `Force`, `Voltage`, `Energy`, etc. — best error messages
//! - **Generic `Qty<D>`**: Fallback for intermediate/exotic dimensions — uses typenum Dim
//! - **Blanket `Mul`/`Div`**: Any `Qty<D1> * Qty<D2>` computes output dimension via typenum.
//!   The named types add and subtract, but do not multiply each other: write a formula with
//!   `dim!`, or go through `as_qty()`
//! - **`dim!` macro**: Ergonomic dimension-checked arithmetic: `dim!(ctx, Force: m * a)`
//! - **`assert_dim!`**: Compile-time checkpoint assertions
//! - **`const_assert_dim!`**: Compile-time formula verification with custom error messages
//!
//! # Formulas
//!
//! In [`dim!`](crate::dim) every identifier is your variable, a named quantity or a `Qty<D>`.
//! There are no reserved names: a constant such as π is bound to a name as a pure number.
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::units::*;
//!
//! let ctx = Context::new();
//! let l = Length::symbol(&ctx, "l");
//! let g = Acceleration::symbol(&ctx, "g");
//! let theta = Angle::symbol(&ctx, "theta");
//! let m = Mass::symbol(&ctx, "m");
//! let pi = Dimensionless::from_ex(ctx.pi());
//!
//! // Roots and powers compute the dimension, functions need a pure number or an angle.
//! let period = symplex::dim!(ctx, Time: 2 * pi * sqrt(l / g));
//! let torque = symplex::dim!(ctx, Torque: -(m * g * l * sin(theta)));
//! assert_eq!(torque.to_string(), "-g*l*m*sin(theta) [N·m]");
//! let one_metre = period.subs(&l, &ctx.int(1)).subs(&g, &ctx.rational(981, 100));
//! assert!((one_metre.eval_f64().unwrap() - 2.006).abs() < 1e-3);
//! ```
//!
//! What has no consistent dimension does not compile:
//!
//! ```compile_fail,E0277
//! use symplex::prelude::*;
//! use symplex::units::*;
//!
//! let ctx = Context::new();
//! let l = Length::symbol(&ctx, "l");
//! let _ = symplex::dim!(ctx, Dimensionless: sin(l));
//! ```
//!
//! # Raw expressions
//!
//! A raw `Ex` has no dimension.  It enters by naming its type, `Length::from_ex(ex)` (taken on
//! trust) or `Length::checked_from_ex(ex, &dims)` (checked at run time), and a quantity is not
//! multiplied with one directly.  A symbolic factor is a pure number by its type:
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::units::*;
//!
//! let ctx = Context::new();
//! let f = Force::symbol(&ctx, "F");
//! let k = Dimensionless::from_ex(ctx.symbol("k"));
//! let scaled = symplex::dim!(ctx, Force: k * f);
//! assert_eq!(scaled.to_string(), "F*k [N]");
//! ```
//!
//! # The radian
//!
//! The radian is the pure number 1.  So the types cannot see a missing factor 2π: see
//! [`AngularVelocity`](crate::units::si::AngularVelocity).

/// Compile-time dimension-assertion macros (`assert_dim!`, `const_assert_dim!`).
pub mod assert_macros;
/// Dimensional calculus: differentiation and integration that track dimensions.
pub mod calculus;
/// Physical constants as dimension-typed symbolic expressions.
pub mod constants;
/// Exact conversion factor constants with derivation verification tests.
pub mod conv_factors;
/// Unit-conversion helpers between SI prefixes and common non-SI units.
pub mod conversions;
/// Dimension vectors: phantom-typed compile-time SI dimension tracking.
pub mod dim;
/// What `dim!` expands to; not for direct use.
#[doc(hidden)]
pub mod dim_ops;
/// Runtime dimension inference for expression trees.
pub mod inference;
/// Generic dimensioned quantity wrapper and arithmetic operators.
pub mod qty;
/// Named SI newtypes (e.g. `Force`, `Voltage`, `Energy`) with constructor helpers.
pub mod si;

// Re-export all public items for `use symplex::units::*`
pub use dim::*;
pub use qty::*;
pub use si::*;

// conversions adds impls, no new public types to re-export
// calculus re-exports its own items
pub use calculus::*;
pub use inference::*;
