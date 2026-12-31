//! Vectors of quantities in space.

use std::fmt;
use std::iter;
use std::ops;
use std::slice::{Iter, IterMut};

use serde::{Deserialize, Serialize};

use super::any::AnyQuantity;
use super::compiled::{Compiled, compile};
use super::dim::{DimDiv, DimMul};
use super::kinds::{
    AddKind, Compatible, DimOf, Factor, MeasuredIn, Opposite, QuantityKind, SubKind,
};
use super::quantity::{Quantity, unit_of};
use super::refused::{Nothing, UnitAfterQuantity, UnitUnderQuantity};
use super::storage::Storage;
use super::text::{self, Style};
use super::tuple::{Entries, Entry, Numbers, Quantities, Slot};
use super::units::Unit;
use super::{Angle, AngularAcceleration, AngularVelocity};
use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::api::symbol::Symbol;
use crate::base::assumptions::Assumption;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;
use crate::base::node::ExprNode;
use crate::base::symbol::{Declaration, Measure};
use crate::output::codegen::UnitLabel;
use crate::base::walk;

/// A vector in space: three quantities of one kind, `Vector3<Force<f64>>`.
///
/// ```
/// use symplex::quantities::{unit::*, *};
///
/// // A crane: the arm from the joint to the hook, and the load.
/// let arm = [3.0, 4.0, 0.0] * METER;
/// let load = [0.0, -2.0, 0.0] * KILONEWTON;
/// let torque = Vector3::<Torque<f64>>::of(arm.cross(&load));
/// assert_eq!(torque.to_string(), "(0, 0, -6000) N·m");
/// assert_eq!(arm.norm(), 5.0 * METER);
/// assert_eq!(arm.x, 3.0 * METER);
/// ```
///
/// The components are the fields `x`, `y` and `z`, in one frame of right-handed
/// Cartesian axes; which frame that is, the type does not know.  The rules are
/// those of the quantities: a force and a length have no sum, a product has no
/// name until [`of`](Self::of) gives it one.  Vectors of one kind add, a
/// quantity or a number stretches a vector, and a vector has two products with
/// another one, [`dot`](Self::dot) and [`cross`](Self::cross), so that `a * b`
/// does not compile.
///
/// It works in both storages.  With formulas:
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// // The force on a charge that moves through a magnetic field.
/// let ctx = Context::new();
/// quantities!(ctx; q: Charge, v: Velocity, B: MagneticFluxDensity);
/// let (rest, none) = (Velocity::zero(&ctx), MagneticFluxDensity::zero(&ctx));
/// let velocity = Vector3::new(v, rest.clone(), rest);
/// let field = Vector3::new(none.clone(), none, B);
/// let force = Vector3::<Force>::of(&q * &velocity.cross(&field));
/// assert_eq!(force.to_string(), "(0, -B*q*v, 0) [N]");
/// # Ok::<(), SymplexError>(())
/// ```
///
/// A vector goes wherever [`Quantities`] go, as one of the arguments or results
/// of [`compile`](super::compile):
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// let ctx = Context::new();
/// let r = Vector3::<Length>::symbol(&ctx, "r")?; // r_x, r_y, r_z
/// let f = Vector3::<Force>::symbol(&ctx, "F")?;
/// let torque = Vector3::<Torque>::of(r.cross(&f));
/// assert_eq!(torque.x.to_string(), "-F_y*r_z + F_z*r_y [N·m]");
///
/// let torque = compile(&torque, (&r, &f))?;
/// let t = torque.call(([3.0, 4.0, 0.0] * METER, [0.0, -2.0, 0.0] * KILONEWTON));
/// assert_eq!(t, [0.0, 0.0, -6.0] * (KILONEWTON * METER));
/// # Ok::<(), SymplexError>(())
/// ```
///
/// Three places on a scale, `Vector3<Temperature<f64>>`, have a difference, and
/// enter no product.
///
/// In a file a vector is written as a map of its quantities, and read as such a
/// map or as a list, with any unit of the kind:
///
/// ```
/// use symplex::quantities::{unit::*, *};
///
/// let r: Vector3<Length<f64>> = serde_json::from_str(r#"["3 m", "40 cm", "0 m"]"#)?;
/// assert_eq!(r, [3.0, 0.4, 0.0] * METER);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub struct Vector3<Q> {
    /// The component along the first axis.
    pub x: Q,
    /// The component along the second axis.
    pub y: Q,
    /// The component along the third axis.
    pub z: Q,
}

/// The type of a product of two quantities.
type Product<A, B, V> =
    Quantity<<<A as QuantityKind>::Dim as DimMul<<B as QuantityKind>::Dim>>::Out, V>;
/// The type of a quotient of two quantities.
type Quotient<A, B, V> =
    Quantity<<<A as QuantityKind>::Dim as DimDiv<<B as QuantityKind>::Dim>>::Out, V>;

impl<Q> Vector3<Q> {
    /// A vector from its components.  `[3.0, 4.0, 0.0] * METER` is shorter
    /// where they are numbers in one unit.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Vector3};
    ///
    /// let r = Vector3::new(3.0 * METER, 40.0 * CENTIMETER, 0.0 * METER);
    /// assert_eq!(r.to_string(), "(3, 0.4, 0) m");
    /// ```
    #[inline]
    pub const fn new(x: Q, y: Q, z: Q) -> Self {
        Vector3 { x, y, z }
    }

    /// The vector of what `f` makes of each component: the way to every method
    /// of a quantity that a vector does not have.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // A turning wheel: where is the point after a quarter of a second?
    /// let ctx = Context::new();
    /// quantities!(ctx; t: Time);
    /// let w = AngularVelocity::radians(ctx.pi() * (RADIAN / SECOND));
    /// let radius = ctx.int(2) * METER;
    /// let angle = &w * &t;
    /// let r = Vector3::new(&radius * &angle.cos(), &radius * &angle.sin(), &radius * &Ratio::zero(&ctx));
    /// let quarter = ctx.rational(1, 4) * SECOND;
    /// let at = Vector3::<Length>::of(r).map(|c| c.subs(&t, &quarter).simplify());
    /// assert_eq!(at.to_string(), "(sqrt(2), sqrt(2), 0) [m]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[inline]
    pub fn map<R>(&self, f: impl Fn(&Q) -> R) -> Vector3<R> {
        Vector3::new(f(&self.x), f(&self.y), f(&self.z))
    }
}

impl<K: QuantityKind, V: Storage> Vector3<Quantity<K, V>> {
    #[inline]
    fn numbers(&self) -> [&V; 3] {
        [&self.x.value, &self.y.value, &self.z.value]
    }

    #[inline]
    fn from_numbers([x, y, z]: [V; 3]) -> Self {
        Vector3::new(Quantity::raw(x), Quantity::raw(y), Quantity::raw(z))
    }

    /// Names an unnamed product, as [`Quantity::of`]; the compiler checks the
    /// dimension.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Force, Vector3};
    ///
    /// // A rope pulls with 500 N towards an anchor.
    /// let to_anchor = [2.0, 0.0, 1.5] * METER;
    /// let pull = Vector3::<Force<f64>>::of(500.0 * NEWTON * to_anchor / to_anchor.norm());
    /// assert_eq!(pull.to_string(), "(400, 0, 300) N");
    /// ```
    ///
    /// A vector in 1/s becomes an angular velocity by
    /// [`radians`](Vector3::radians), as a quantity does:
    ///
    /// ```
    /// use symplex::quantities::{unit::*, AngularVelocity, Vector3};
    ///
    /// // How fast does a point turn about the origin?
    /// let (r, v) = ([2.0, 0.0, 0.0] * METER, [0.0, 6.0, 0.0] * (METER / SECOND));
    /// let turning = Vector3::<AngularVelocity<f64>>::radians(r.cross(&v) / r.dot(&r));
    /// assert_eq!(turning.to_string(), "(0, 0, 3) rad/s");
    /// ```
    #[inline]
    pub fn of<A: Compatible<K>>(v: Vector3<Quantity<A, V>>) -> Self {
        Vector3::new(
            Quantity::raw(v.x.value),
            Quantity::raw(v.y.value),
            Quantity::raw(v.z.value),
        )
    }

    /// The scalar product, `a.x*b.x + a.y*b.y + a.z*b.z`: work, power, flux.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Energy};
    ///
    /// let (force, way) = ([3.0, 4.0, 0.0] * NEWTON, [10.0, 0.0, 5.0] * METER);
    /// assert_eq!(Energy::of(force.dot(&way)), 30.0 * JOULE);
    /// ```
    #[inline]
    pub fn dot<B: QuantityKind + Factor>(&self, other: &Vector3<Quantity<B, V>>) -> Product<K, B, V>
    where
        K: Factor,
        K::Dim: DimMul<B::Dim>,
    {
        Quantity::raw(dot(self.numbers(), other.numbers()))
    }

    /// The vector product: torque `r.cross(&f)`, angular momentum, the force on
    /// a current.  It is perpendicular to both, `x × y = z`, and changes its
    /// sign with the order.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Torque, Vector3};
    ///
    /// let (r, f) = ([1.0, 0.0, 0.0] * METER, [0.0, 5.0, 0.0] * NEWTON);
    /// let t = Vector3::<Torque<f64>>::of(r.cross(&f));
    /// assert_eq!(t.to_string(), "(0, 0, 5) N·m");
    /// assert_eq!(f.cross(&r), -t);
    /// ```
    #[inline]
    pub fn cross<B: QuantityKind + Factor>(
        &self,
        other: &Vector3<Quantity<B, V>>,
    ) -> Vector3<Product<K, B, V>>
    where
        K: Factor,
        K::Dim: DimMul<B::Dim>,
    {
        Vector3::from_numbers(cross(self.numbers(), other.numbers()))
    }

    /// The length of the vector, `√(x² + y² + z²)`, a quantity of the same
    /// kind; for an `f64` without overflow on the way.
    ///
    /// In a formula the components stand for real numbers.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// assert_eq!(([1.0, 2.0, 2.0] * NEWTON).norm(), 3.0 * NEWTON);
    /// assert!(([3e200, 4e200, 0.0] * NEWTON).norm().is_close(5e200 * NEWTON, 1e-15));
    /// ```
    #[inline]
    pub fn norm(&self) -> Quantity<K, V>
    where
        K: Factor,
    {
        Quantity::raw(norm(self.numbers()))
    }

    /// The angle between two vectors, from 0 to π, which may be of different
    /// kinds.  Small angles are as exact as large ones, which they are not when
    /// they come from the cosine.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// let (force, way) = ([1.0, 1.0, 0.0] * NEWTON, [2.0, 0.0, 0.0] * METER);
    /// assert_eq!(force.angle_to(&way).in_unit(DEGREE), 45.0);
    /// ```
    ///
    /// A vector of length zero has no direction, and the angle with it is
    /// undefined: NaN for an `f64`.
    #[inline]
    pub fn angle_to<B: QuantityKind + Factor>(&self, other: &Vector3<Quantity<B, V>>) -> Angle<V>
    where
        K: Factor,
    {
        // The angle does not depend on the lengths: brought near 1, their
        // products neither overflow nor vanish.
        let (a, _) = V::balanced(self.numbers());
        let (b, _) = V::balanced(other.numbers());
        let (a, b) = (a.each_ref(), b.each_ref());
        Quantity::raw(V::angle_of(&norm(cross(a, b).each_ref()), &dot(a, b)))
    }

    /// The three numbers of `unit`s.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// let v = [10.0, 0.0, -5.0] * (METER / SECOND);
    /// assert_eq!(v.in_unit(KILOMETER / HOUR), [36.0, 0.0, -18.0]);
    /// ```
    #[inline]
    pub fn in_unit<U>(&self, unit: Unit<U>) -> [V; 3]
    where
        K: MeasuredIn<U>,
    {
        self.numbers().map(|value| value.count_in(&unit))
    }

    /// The components as quantities whose kinds are known when the program
    /// runs: a column for
    /// [`QuantityMatrix::try_apply`](super::QuantityMatrix::try_apply), which
    /// has an example, and [`solve`](super::QuantityMatrix::solve).  The way back
    /// from their results is `try_into`.
    pub fn entries(&self) -> [AnyQuantity<V>; 3] {
        [&self.x, &self.y, &self.z].map(|c| c.clone().into())
    }

    /// Times a plain number, as [`Quantity::scaled`]: for generic code, and for
    /// an exact number that is no integer, `r.scaled(&ctx.pi())`.
    #[inline]
    pub fn scaled(&self, by: &V) -> Self
    where
        K: Factor,
    {
        Self::from_numbers(self.numbers().map(|value| value.mul(by)))
    }
}

/// What `subs` puts in the place of a `T`: a quantity for a quantity, a vector
/// for a vector.
#[diagnostic::on_unimplemented(
    message = "a quantity takes the place of a quantity, and a vector that of a vector",
    label = "one of the two is a vector, or a number and no formula"
)]
pub trait StandsFor<T> {
    fn put_into(&self, formula: &Ex, var: &T) -> Ex;
}

/// `formula` with other values in the place of names, all at once.  A number
/// is no name: the 2 of a height of 2 m is also the exponent of a square.
fn replaced(formula: &Ex, pairs: &[(&Ex, &Ex)]) -> Ex {
    let pairs: Vec<(&Ex, &Ex)> = pairs
        .iter()
        .copied()
        .filter(|(var, _)| !is_number(var))
        .collect();
    formula.subs_map(&pairs)
}

/// Is there no name in it: no symbol, no unknown function (`x(0)`), and no
/// constant of nature, for whose name `subs` puts in the value?
fn is_number(e: &Ex) -> bool {
    let (inner, id) = (e.inner.read(), e.raw_id());
    !walk::post_order_ids(&inner.arena, id)
        .into_iter()
        .any(|part| {
            matches!(
                inner.arena.node(part),
                ExprNode::Symbol(..) | ExprNode::Apply(..) | ExprNode::PhysicalConstant(..)
            )
        })
}

impl<X, B: Compatible<X>> StandsFor<Quantity<X>> for Quantity<B> {
    fn put_into(&self, formula: &Ex, var: &Quantity<X>) -> Ex {
        replaced(formula, &[(&var.value, &self.value)])
    }
}

impl<X, B: Compatible<X>> StandsFor<Vector3<Quantity<X>>> for Vector3<Quantity<B>> {
    fn put_into(&self, formula: &Ex, var: &Vector3<Quantity<X>>) -> Ex {
        let pairs = [
            (&var.x.value, &self.x.value),
            (&var.y.value, &self.y.value),
            (&var.z.value, &self.z.value),
        ];
        replaced(formula, &pairs)
    }
}

#[inline]
fn dot<V: Storage>([ax, ay, az]: [&V; 3], [bx, by, bz]: [&V; 3]) -> V {
    ax.mul(bx).add(&ay.mul(by)).add(&az.mul(bz))
}

#[inline]
fn cross<V: Storage>([ax, ay, az]: [&V; 3], [bx, by, bz]: [&V; 3]) -> [V; 3] {
    [
        ay.mul(bz).sub(&az.mul(by)),
        az.mul(bx).sub(&ax.mul(bz)),
        ax.mul(by).sub(&ay.mul(bx)),
    ]
}

#[inline]
fn norm<V: Storage>(v: [&V; 3]) -> V {
    let (v, back) = V::balanced(v);
    let v = v.each_ref();
    let length = dot(v, v).sqrt();
    match back {
        Some(factor) => length.mul(&factor),
        None => length,
    }
}

impl<V: Storage> Vector3<AngularVelocity<V>> {
    /// An unnamed vector in 1/s that counts radians: `r × v / r²`.
    #[inline]
    pub fn radians(v: Vector3<Quantity<DimOf<AngularVelocity>, V>>) -> Self {
        v.map(|c| Quantity::raw(c.value.clone()))
    }
}

impl<V: Storage> Vector3<AngularAcceleration<V>> {
    /// An unnamed vector in 1/s² that counts radians.
    #[inline]
    pub fn radians(v: Vector3<Quantity<DimOf<AngularAcceleration>, V>>) -> Self {
        v.map(|c| Quantity::raw(c.value.clone()))
    }
}

/// The exact storage: formulas.
impl<K: QuantityKind> Vector3<Quantity<K>> {
    /// Three symbols, `r_x`, `r_y` and `r_z` for the name `r`, as
    /// [`Quantity::symbol`].
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Length, Vector3, quantities};
    ///
    /// let ctx = Context::new();
    /// let r = Vector3::<Length>::symbol(&ctx, "r")?;
    /// assert_eq!(r.to_string(), "(r_x, r_y, r_z) [m]");
    /// // The same among others:
    /// quantities!(ctx; s: Vector3<Length>, l: Length);
    /// assert_eq!((s * 2).x.to_string(), "2*s_x [m]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Quantity::symbol`].
    pub fn symbol(ctx: &Context, name: &str) -> Result<Self, SymplexError> {
        Self::symbol_with(ctx, name, &[])
    }

    /// Three symbols with assumptions, which hold for each, as
    /// [`Quantity::symbol_with`].
    ///
    /// # Errors
    ///
    /// Those of [`Quantity::symbol_with`], for any of the three names.  None of
    /// them is declared then.
    pub fn symbol_with(
        ctx: &Context,
        name: &str,
        assumptions: &[Assumption],
    ) -> Result<Self, SymplexError> {
        let component = |name: &str| Quantity::symbol_with(ctx, name, assumptions);
        if name.is_empty() {
            component(name)?; // the error for every symbol
        }
        let names = ["x", "y", "z"].map(|axis| format!("{name}_{axis}"));
        let declarations = names.each_ref().map(|name| Declaration {
            name: name.clone(),
            facts: assumptions.to_vec(),
            measure: Some(Measure::of_kind(K::NAME, K::DIM)),
        });
        // All three or none.
        ctx.inner.write().declare_all(&declarations)?;
        let [x, y, z] = &names;
        Ok(Vector3::new(component(x)?, component(y)?, component(z)?))
    }

    /// The vector of length zero.
    pub fn zero(ctx: &Context) -> Self {
        Self::from_numbers([ctx.zero(), ctx.zero(), ctx.zero()])
    }

    /// The derivative of each component with respect to a symbol: velocity from
    /// position.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // Thrown at speed u, upwards at speed w.
    /// let ctx = Context::new();
    /// quantities!(ctx; u: Velocity, w: Velocity, g: Acceleration, t: Time);
    /// let height = Length::of(&w * &t - &g * &t.pow::<2>() / 2);
    /// let r = Vector3::new(Length::of(&u * &t), Length::zero(&ctx), height);
    /// let v = Vector3::<Velocity>::of(r.diff(&t));
    /// assert_eq!(v.to_string(), "(u, 0, -g*t + w) [m/s]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use = "returns the derivative as a new vector"]
    pub fn diff<X: QuantityKind>(&self, var: &Quantity<X>) -> Vector3<Quotient<K, X, Ex>>
    where
        K::Dim: DimDiv<X::Dim>,
    {
        self.map(|c| c.diff(var))
    }

    /// Puts a value, or another formula, in the place of a symbol, as
    /// [`Quantity::subs`]; or a vector in the place of a vector, its three
    /// components at once.
    ///
    /// A component of `var` that is a number, such as the height of a point on
    /// the ground, is not replaced.  If two components are one symbol, the
    /// value for the last of them counts.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // A spring pulls the point r towards the origin.
    /// let ctx = Context::new();
    /// quantities!(ctx; k: Stiffness, r: Vector3<Length>);
    /// let pull = Vector3::<Force>::of(-&k * &r);
    /// let point = Vector3::from([3, 0, 4].map(|n| ctx.int(n) * METER));
    /// let pull = pull.subs(&r, &point).subs(&k, &(ctx.int(10) * (NEWTON / METER)));
    /// assert_eq!(pull.to_string(), "(-30, 0, -40) [N]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use = "returns a new vector; does not modify in place"]
    pub fn subs<T, B: StandsFor<T>>(&self, var: &T, by: &B) -> Self {
        self.map(|c| Quantity::raw(by.put_into(&c.value, var)))
    }

    /// Compiles the vector to a fast function of the given symbols, as
    /// [`Quantity::compile`].
    ///
    /// # Errors
    ///
    /// Those of [`compile`](super::compile).
    pub fn compile<In>(
        &self,
        args: impl Quantities<Fast = In>,
    ) -> Result<Compiled<In, Vector3<Quantity<K, f64>>>, SymplexError> {
        compile(self, args)
    }

    /// The value as a fast vector of the same kind, as [`Quantity::eval_f64`].
    ///
    /// # Errors
    ///
    /// Those of [`Quantity::eval_f64`]: a symbol without a value, or a value
    /// that is not real.
    pub fn eval_f64(&self) -> Result<Vector3<Quantity<K, f64>>, SymplexError> {
        Ok(Vector3::new(
            self.x.eval_f64()?,
            self.y.eval_f64()?,
            self.z.eval_f64()?,
        ))
    }
}

/// The fast storage.
impl<K> Vector3<Quantity<K, f64>> {
    /// The vector of length zero.
    pub const ZERO: Self = Vector3::new(Quantity::ZERO, Quantity::ZERO, Quantity::ZERO);

    /// Do the two agree within a **relative** tolerance: is the length of
    /// their difference at most `relative` times that of the longer one?  For
    /// tests, as [`Quantity::is_close`]:
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// let weight = 3.0 * KILOGRAM * ([0.0, 0.0, -9.81] * (METER / SECOND.pow::<2>()));
    /// assert!(weight.is_close([0.0, 0.0, -29.43] * NEWTON, 1e-12), "{weight}");
    /// ```
    ///
    /// A component that is small beside the others may differ by more than
    /// `relative` times itself.
    pub fn is_close<B>(self, other: Vector3<Quantity<B, f64>>, relative: f64) -> bool
    where
        K: Compatible<B>,
    {
        let (a, b) = (<[_; 3]>::from(self), <[_; 3]>::from(other));
        let (a, b) = (a.map(|c| c.value), b.map(|c| c.value));
        let apart = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let length = |v: [f64; 3]| norm(v.each_ref());
        // Equal infinities are close, and their difference is NaN.
        a == b || length(apart) <= relative * length(a).max(length(b)) && length(apart).is_finite()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Conversions, comparison, text
// ═══════════════════════════════════════════════════════════════════════════

impl<Q> From<[Q; 3]> for Vector3<Q> {
    #[inline]
    fn from([x, y, z]: [Q; 3]) -> Self {
        Vector3::new(x, y, z)
    }
}

/// `x`, `y`, `z`, to go through them in a loop.
impl<Q> From<Vector3<Q>> for [Q; 3] {
    #[inline]
    fn from(v: Vector3<Q>) -> Self {
        [v.x, v.y, v.z]
    }
}

/// A column that came out of a [`QuantityMatrix`](super::QuantityMatrix), each
/// component by the rules of [`AnyQuantity::try_into_kind`].
impl<K: QuantityKind, V: Storage> TryFrom<Vec<AnyQuantity<V>>> for Vector3<Quantity<K, V>> {
    type Error = SymplexError;
    fn try_from(column: Vec<AnyQuantity<V>>) -> Result<Self, SymplexError> {
        const OP: &str = "Vector3::try_from";
        let [x, y, z] = column.as_slice() else {
            return Err(SymplexError::invalid_argument(
                OP,
                format!("a vector has three components, not {}", column.len()),
            ));
        };
        let named = |c: &AnyQuantity<V>, axis: &str| {
            c.named_or(|| (format!("component {axis}"), String::new()), OP)
        };
        Ok(Vector3::new(named(x, "x")?, named(y, "y")?, named(z, "z")?))
    }
}

/// Of one kind, or one side an unnamed product of the dimension.
impl<A: PartialEq<B>, B> PartialEq<Vector3<B>> for Vector3<A> {
    #[inline]
    fn eq(&self, other: &Vector3<B>) -> bool {
        self.x == other.x && self.y == other.y && self.z == other.z
    }
}

/// `(3, 4, 0) m`, in SI units, with the formats of a [`Quantity`]: `{:.2}`
/// rounds each number, `{:#}` writes the unit in ASCII.
impl<K: QuantityKind> fmt::Display for Vector3<Quantity<K, f64>> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [x, y, z] = self
            .numbers()
            .map(|value| text::number(*value, f.precision()));
        let numbers = format!("({x}, {y}, {z})");
        text::pad(f, &text::with_unit(numbers, &unit_of::<K>(Style::of(f))))
    }
}

/// The formulas, and the unit apart from them: `(v*t, 0, 0) [m]`.
impl<K: QuantityKind> fmt::Display for Vector3<Quantity<K>> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [x, y, z] = self.numbers();
        let mut out = format!("({x}, {y}, {z})");
        let unit = unit_of::<K>(Style::of(f));
        if !unit.is_empty() {
            out.push_str(" [");
            out.push_str(&unit);
            out.push(']');
        }
        text::pad(f, &out)
    }
}

/// As `{}`.
impl<Q> fmt::Debug for Vector3<Q>
where
    Self: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Operators
// ═══════════════════════════════════════════════════════════════════════════

/// Calls `$op` for the four ways to hand over two operands.
macro_rules! by_value_and_by_reference {
    ($op:ident! { $($head:tt)* } [$L:ty] [$R:ty]) => {
        $op!($($head)* [$L] [$R]);
        $op!($($head)* [$L] [&$R]);
        $op!($($head)* [&$L] [$R]);
        $op!($($head)* [&$L] [&$R]);
    };
}

macro_rules! vector_sum {
    ($Tr:ident $f:ident $Rule:ident [$L:ty] [$R:ty]) => {
        impl<A: $Rule<B>, B, V: Storage> ops::$Tr<$R> for $L {
            type Output = Vector3<Quantity<A::Out, V>>;
            #[inline]
            fn $f(self, r: $R) -> Self::Output {
                Vector3::new(
                    Quantity::raw(self.x.value.$f(&r.x.value)),
                    Quantity::raw(self.y.value.$f(&r.y.value)),
                    Quantity::raw(self.z.value.$f(&r.z.value)),
                )
            }
        }
    };
}
by_value_and_by_reference!(vector_sum! { Add add AddKind }
    [Vector3<Quantity<A, V>>] [Vector3<Quantity<B, V>>]);
by_value_and_by_reference!(vector_sum! { Sub sub SubKind }
    [Vector3<Quantity<A, V>>] [Vector3<Quantity<B, V>>]);

macro_rules! vector_by_quantity {
    ($Tr:ident $f:ident $Dim:ident $Out:ident [$L:ty] [$R:ty]) => {
        impl<A: QuantityKind + Factor, B: QuantityKind + Factor, V: Storage> ops::$Tr<$R> for $L
        where
            A::Dim: $Dim<B::Dim>,
        {
            type Output = Vector3<$Out<A, B, V>>;
            #[inline]
            fn $f(self, q: $R) -> Self::Output {
                self.map(|c| Quantity::raw(c.value.$f(&q.value)))
            }
        }
    };
}
by_value_and_by_reference!(vector_by_quantity! { Mul mul DimMul Product }
    [Vector3<Quantity<A, V>>] [Quantity<B, V>]);
by_value_and_by_reference!(vector_by_quantity! { Div div DimDiv Quotient }
    [Vector3<Quantity<A, V>>] [Quantity<B, V>]);

macro_rules! quantity_by_vector {
    ([$L:ty] [$R:ty]) => {
        impl<A: QuantityKind + Factor, B: QuantityKind + Factor, V: Storage> ops::Mul<$R> for $L
        where
            A::Dim: DimMul<B::Dim>,
        {
            type Output = Vector3<Product<A, B, V>>;
            #[inline]
            fn mul(self, v: $R) -> Self::Output {
                v.map(|c| Quantity::raw(self.value.mul(&c.value)))
            }
        }
    };
}
by_value_and_by_reference!(quantity_by_vector! {}
    [Quantity<A, V>] [Vector3<Quantity<B, V>>]);

/// A plain number, as for a quantity: an integer for formulas, an `f64` for
/// the fast storage.
macro_rules! vector_by_number {
    ($($Number:ty, $V:ty, [$Vector:ty];)*) => { $(
        impl<K: QuantityKind + Factor> ops::Mul<$Number> for $Vector {
            type Output = Vector3<Quantity<K, $V>>;
            #[inline]
            fn mul(self, n: $Number) -> Self::Output {
                self.map(|c| c * n)
            }
        }
        impl<K: QuantityKind + Factor> ops::Mul<$Vector> for $Number {
            type Output = Vector3<Quantity<K, $V>>;
            #[inline]
            fn mul(self, v: $Vector) -> Self::Output {
                v.map(|c| self * c)
            }
        }
        impl<K: QuantityKind + Factor> ops::Div<$Number> for $Vector {
            type Output = Vector3<Quantity<K, $V>>;
            #[inline]
            fn div(self, n: $Number) -> Self::Output {
                self.map(|c| c / n)
            }
        }
    )* };
}
vector_by_number! {
    f64, f64, [Vector3<Quantity<K, f64>>];
    f64, f64, [&Vector3<Quantity<K, f64>>];
    i64, Ex, [Vector3<Quantity<K>>];
    i64, Ex, [&Vector3<Quantity<K>>];
}

impl<K: Opposite, V: Storage> ops::Neg for Vector3<Quantity<K, V>> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.map(|c| -c)
    }
}

impl<K: Opposite, V: Storage> ops::Neg for &Vector3<Quantity<K, V>> {
    type Output = Vector3<Quantity<K, V>>;
    #[inline]
    fn neg(self) -> Self::Output {
        self.map(|c| -c)
    }
}

impl<A: ops::AddAssign<B>, B> ops::AddAssign<Vector3<B>> for Vector3<A> {
    #[inline]
    fn add_assign(&mut self, r: Vector3<B>) {
        self.x += r.x;
        self.y += r.y;
        self.z += r.z;
    }
}

impl<A: ops::SubAssign<B>, B> ops::SubAssign<Vector3<B>> for Vector3<A> {
    #[inline]
    fn sub_assign(&mut self, r: Vector3<B>) {
        self.x -= r.x;
        self.y -= r.y;
        self.z -= r.z;
    }
}

impl<K: Factor> ops::MulAssign<f64> for Vector3<Quantity<K, f64>> {
    #[inline]
    fn mul_assign(&mut self, r: f64) {
        self.x *= r;
        self.y *= r;
        self.z *= r;
    }
}

impl<K: Factor> ops::DivAssign<f64> for Vector3<Quantity<K, f64>> {
    #[inline]
    fn div_assign(&mut self, r: f64) {
        self.x /= r;
        self.y /= r;
        self.z /= r;
    }
}

/// The resultant of a list of forces.
///
/// ```
/// use symplex::quantities::{unit::*, *};
///
/// let forces = [[3.0, 0.0, 0.0] * NEWTON, [0.0, 4.0, 0.0] * NEWTON];
/// let total: Vector3<Force<f64>> = forces.iter().sum();
/// assert_eq!(total.norm(), 5.0 * NEWTON);
/// ```
impl<K: AddKind<K, Out = K>> iter::Sum for Vector3<Quantity<K, f64>> {
    fn sum<I: Iterator<Item = Self>>(items: I) -> Self {
        items.fold(Self::ZERO, |sum, v| sum + v)
    }
}

impl<'a, K: AddKind<K, Out = K>> iter::Sum<&'a Self> for Vector3<Quantity<K, f64>> {
    fn sum<I: Iterator<Item = &'a Self>>(items: I) -> Self {
        items.copied().sum()
    }
}

/// `[3.0, 4.0, 0.0] * NEWTON`.
impl<K> ops::Mul<Unit<K>> for [f64; 3] {
    type Output = Vector3<Quantity<K, f64>>;
    #[inline]
    fn mul(self, unit: Unit<K>) -> Self::Output {
        self.map(|n| n * unit).into()
    }
}

/// `[x, y, ctx.int(0)] * METER`: the expressions stand for pure numbers.
impl<K> ops::Mul<Unit<K>> for [Ex; 3] {
    type Output = Vector3<Quantity<K>>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        self.map(|n| n * unit).into()
    }
}

/// `[x, y, z] * METER`: the symbols stand for pure numbers.
impl<K> ops::Mul<Unit<K>> for [Symbol; 3] {
    type Output = Vector3<Quantity<K>>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        self.map(|n| n * unit).into()
    }
}

// Operators that are refused with a message of their own: see `refused.rs`.

/// `[3, 4, 0] * METER`.
#[diagnostic::on_unimplemented(
    message = "write `[3.0, 4.0, 0.0] * METER`, or `[ctx.int(3), ctx.int(4), ctx.int(0)] * METER` for an exact vector",
    label = "whole numbers times a unit"
)]
pub trait UnitAfterIntegers {}
// Two, so that the compiler does not take the kind of the unit from the only
// one: it would report another unit than `Unit<Nothing>` as a wrong type.
#[diagnostic::do_not_recommend]
impl UnitAfterIntegers for Unit<Nothing> {}
#[diagnostic::do_not_recommend]
impl UnitAfterIntegers for Unit<[Nothing; 3]> {}

#[doc(hidden)]
impl<K> ops::Mul<Unit<K>> for [i32; 3]
where
    Unit<K>: UnitAfterIntegers,
{
    type Output = Vector3<Quantity<K, f64>>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        self.map(f64::from) * unit
    }
}

/// `force * way`.
#[diagnostic::on_unimplemented(
    message = "two vectors have two products: write `a.dot(&b)` or `a.cross(&b)`",
    label = "a vector times a vector",
    note = "`dot` gives a quantity, such as the work of a force; `cross` gives a vector, such as its torque"
)]
pub trait DotOrCross {}
#[diagnostic::do_not_recommend]
impl DotOrCross for Vector3<Nothing> {}

macro_rules! vector_by_vector {
    ([$L:ty] [$R:ty]) => {
        #[doc(hidden)]
        impl<A, B> ops::Mul<$R> for $L
        where
            Vector3<B>: DotOrCross,
            A: Clone,
        {
            type Output = Vector3<A>;
            fn mul(self, _: $R) -> Self::Output {
                self.map(A::clone)
            }
        }
    };
}
by_value_and_by_reference!(vector_by_vector! {} [Vector3<A>] [Vector3<B>]);

/// `[1.0, 0.0, 0.0] * NEWTON * METER`.
#[doc(hidden)]
impl<K, U, V: Storage> ops::Mul<Unit<U>> for Vector3<Quantity<K, V>>
where
    Unit<U>: UnitAfterQuantity,
{
    type Output = Vector3<Quantity<K, V>>;
    fn mul(self, unit: Unit<U>) -> Self::Output {
        self.map(|c| Quantity::raw(c.value.to_si(&unit)))
    }
}

/// `[1.0, 0.0, 0.0] * KILOMETER / HOUR`.
#[doc(hidden)]
impl<K, U, V: Storage> ops::Div<Unit<U>> for Vector3<Quantity<K, V>>
where
    Unit<U>: UnitUnderQuantity,
{
    type Output = Vector3<Quantity<K, V>>;
    fn div(self, unit: Unit<U>) -> Self::Output {
        self.map(|c| Quantity::raw(c.value.count_in(&unit)))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// An argument, a result, an unknown
// ═══════════════════════════════════════════════════════════════════════════

impl<K: QuantityKind> Entries for &Vector3<Quantity<K>> {
    fn push_to<'a>(&'a self, all: &mut Vec<&'a Ex>) {
        all.extend([&self.x.value, &self.y.value, &self.z.value]);
    }
    fn push_units(all: &mut Vec<UnitLabel>) {
        all.extend((0..3).map(|_| UnitLabel::of::<K>()));
    }
}

impl<K: QuantityKind> Entry for &Vector3<Quantity<K>> {
    type Fast = Vector3<Quantity<K, f64>>;
    type Exact = Vector3<Quantity<K>>;
    fn exact(values: &mut dyn Iterator<Item = Ex>) -> Option<Self::Exact> {
        Some(Vector3::from_numbers([
            values.next()?,
            values.next()?,
            values.next()?,
        ]))
    }
    fn dimensions(all: &mut Vec<DimValue>) {
        all.extend([K::DIM; 3]);
    }
}

impl<K: QuantityKind> Quantities for &Vector3<Quantity<K>> {
    type Fast = Vector3<Quantity<K, f64>>;
    type Exact = Vector3<Quantity<K>>;
    fn exact(values: &mut dyn Iterator<Item = Ex>) -> Option<Self::Exact> {
        <Self as Entry>::exact(values)
    }
    fn dimensions(all: &mut Vec<DimValue>) {
        <Self as Entry>::dimensions(all);
    }
}

impl<K> Numbers for Vector3<Quantity<K, f64>> {
    const LEN: usize = 3;
    type Array = [f64; 3];
    #[inline(always)]
    fn put(self, to: &mut IterMut<'_, f64>) {
        self.x.put(to);
        self.y.put(to);
        self.z.put(to);
    }
    #[inline(always)]
    fn take(from: &mut Iter<'_, f64>) -> Self {
        Vector3::new(
            Quantity::take(from),
            Quantity::take(from),
            Quantity::take(from),
        )
    }
}

impl<K> Slot for Vector3<Quantity<K, f64>> {
    type Width = [f64; 3];
}
