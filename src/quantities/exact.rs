//! What only the exact storage can do: symbols, calculus, comparisons.

use super::dim::{DimDiv, DimMul};
use super::kinds::{AddKind, Compatible, Factor, MeasuredIn, QuantityKind};
use super::quantity::{Integral, Quantity};
use super::units::Unit;
use super::vector::StandsFor;
use crate::api::context::Context;
use crate::api::expr::{BoolEx, Ex};
use crate::base::assumptions::Assumption;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;
use crate::base::symbol::Measure;
use crate::base::truth::Truth;

/// The answer to a condition, as far as `eval` decides it.
fn decide(condition: &BoolEx) -> Truth {
    let (ctx, decided) = (condition.context(), condition.eval());
    if decided == ctx.bool_true() {
        Truth::True
    } else if decided == ctx.bool_false() {
        Truth::False
    } else {
        Truth::Unknown
    }
}

/// The one symbol `s` that a variable in another unit counts, and `dv/ds`:
/// `tau` and `60` for `&tau * MINUTE`.  A unit multiplies by a number and moves
/// the zero, so `dv/ds` is a number.  `None` for a symbol itself and for
/// everything else: an unknown function `x(t)` and its slope have the one
/// symbol `t` in them, and are variables of their own (Lagrange's equations).
fn counted_symbol(var: &Ex) -> Option<(Ex, Ex)> {
    if var.is_symbol() {
        return None;
    }
    let [s] = <[Ex; 1]>::try_from(var.free_symbols()).ok()?;
    let dv = var.diff(&s);
    (dv.free_symbols().is_empty() && !dv.is_zero_structural()).then_some((s, dv))
}

/// The exact storage: a formula, with everything a formula can do.
///
/// Functions without an argument that names the storage live here, so that
/// `Mass::dimension()` and `Mass::symbol(&ctx, "m")` need no annotation.
impl<K: QuantityKind> Quantity<K> {
    /// The dimension of the kind.
    pub fn dimension() -> DimValue {
        K::DIM
    }

    /// A symbol that stands for a quantity of this kind.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Acceleration, Force, Mass};
    ///
    /// let ctx = Context::new();
    /// let m = Mass::symbol(&ctx, "m")?;
    /// let a = Acceleration::symbol(&ctx, "a")?;
    /// assert_eq!(Force::of(&m * &a).to_string(), "a*m [N]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// In one context a name is one symbol, and the context remembers what it
    /// measures: a `T` declared as a time cannot become a temperature.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Temperature, Time};
    ///
    /// let ctx = Context::new();
    /// let period = Time::symbol(&ctx, "T")?;
    /// assert_eq!(Time::symbol(&ctx, "T")?.si(), period.si()); // the same symbol
    /// let e = Temperature::symbol(&ctx, "T").unwrap_err();
    /// assert_eq!(
    ///     e.to_string(),
    ///     "symbol declaration: invalid argument: `T` is already declared as a time (s) \
    ///      in this context; use another name"
    /// );
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// It remembers the kind too.  Two kinds of one dimension, such as
    /// [`Energy`](super::Energy) and [`Torque`](super::Torque),
    /// [`Frequency`](super::Frequency) and
    /// [`AngularVelocity`](super::AngularVelocity), or
    /// [`Temperature`](super::Temperature) and
    /// [`TemperatureDifference`](super::TemperatureDifference), need two
    /// names: under one they would cancel in a quotient.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Energy, Torque};
    ///
    /// let ctx = Context::new();
    /// Torque::symbol(&ctx, "E")?;
    /// let e = Energy::symbol(&ctx, "E").unwrap_err();
    /// assert_eq!(
    ///     e.to_string(),
    ///     "symbol declaration: invalid argument: `E` is already declared as a Torque \
    ///      in this context; use another name"
    /// );
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `name` is empty, or already
    /// declared with another dimension or as another kind.
    pub fn symbol(ctx: &Context, name: &str) -> Result<Self, SymplexError> {
        Self::symbol_with(ctx, name, &[])
    }

    /// A symbol with assumptions, as
    /// [`Context::symbol_with`](crate::api::context::Context::symbol_with).
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::Length;
    ///
    /// let ctx = Context::new();
    /// let l = Length::symbol_with(&ctx, "l", &[Assumption::Positive])?;
    /// assert_eq!(l.pow::<2>().sqrt().si(), l.si());
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `name` is empty, or already
    /// declared with another dimension or as another kind,
    /// [`SymplexError::ContradictoryAssumptions`] if the assumptions
    /// contradict each other or what was declared for `name` before.
    /// Nothing is declared then.
    pub fn symbol_with(
        ctx: &Context,
        name: &str,
        assumptions: &[Assumption],
    ) -> Result<Self, SymplexError> {
        let mut inner = ctx.inner.write();
        let measure = Measure::of_kind(K::NAME, K::DIM);
        let id = inner.declare_measured(name, assumptions, Some(measure))?;
        drop(inner);
        Ok(Self::raw(ctx.make_ex(id)))
    }

    /// Nothing of this kind; on an absolute scale its zero.
    pub fn zero(ctx: &Context) -> Self {
        Self::raw(ctx.zero())
    }

    /// Infinitely much: the upper end of an integral.
    pub fn infinity(ctx: &Context) -> Self {
        Self::raw(ctx.infinity())
    }

    /// The sum of a list; the context is for an empty one.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, Mass};
    ///
    /// let ctx = Context::new();
    /// let parts = [ctx.int(2) * KILOGRAM, ctx.int(300) * GRAM];
    /// assert_eq!(Mass::total(&ctx, &parts).to_string(), "23/10 [kg]");
    /// assert_eq!(Mass::total(&ctx, []).to_string(), "0 [kg]");
    /// ```
    pub fn total<'a>(ctx: &Context, items: impl IntoIterator<Item = &'a Self>) -> Self
    where
        K: AddKind<K, Out = K>,
    {
        let start = ctx.zero();
        Self::raw(items.into_iter().fold(start, |sum, q| sum + &q.value))
    }

    /// The value of the first arm whose condition holds.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, Force, Velocity};
    ///
    /// let ctx = Context::new();
    /// let v = Velocity::symbol(&ctx, "v")?;
    /// let limit = Velocity::of(ctx.int(90) * (KILOMETER / HOUR));
    /// let brake = Force::piecewise(&[
    ///     (&(ctx.int(500) * NEWTON), &v.gt(&limit)),
    ///     (&Force::zero(&ctx), &ctx.bool_true()),
    /// ])?;
    /// let at = brake.subs(&v, &Velocity::of(ctx.int(30) * (METER / SECOND)));
    /// assert_eq!(at.simplify().to_string(), "500 [N]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] without an arm.
    pub fn piecewise(arms: &[(&Self, &BoolEx)]) -> Result<Self, SymplexError> {
        if arms.is_empty() {
            return Err(SymplexError::invalid_argument(
                "Quantity::piecewise",
                "at least one arm is needed",
            ));
        }
        let arms: Vec<(&Ex, &BoolEx)> = arms.iter().map(|(q, c)| (&q.value, *c)).collect();
        Ok(Self::raw(Ex::piecewise(&arms)))
    }

    /// The formula simplified.
    #[must_use = "returns a new quantity; does not modify in place"]
    pub fn simplify(&self) -> Self {
        Self::raw(self.value.simplify())
    }

    /// **Taken on trust**: another form of the formula, made by `f`, which
    /// must keep the value; nothing is checked.  Every method of [`Ex`] that
    /// rewrites is reached this way:
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Area, Length};
    ///
    /// let ctx = Context::new();
    /// let (a, b) = (Length::symbol(&ctx, "a")?, Length::symbol(&ctx, "b")?);
    /// let square = Area::of((&a + &b).pow::<2>());
    /// assert_eq!(square.rewrite(|e| e.expand()).to_string(), "a^2 + 2*a*b + b^2 [m²]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// A closure that does more, `|e| e + 1`, adds 1 in SI units without a
    /// word.  Where the result may be something else, take
    /// [`try_from_ex`](Self::try_from_ex)`(&f(q.si()))`, which compares the
    /// dimensions.
    #[must_use = "returns a new quantity; does not modify in place"]
    pub fn rewrite(&self, f: impl FnOnce(&Ex) -> Ex) -> Self {
        Self::raw(f(&self.value))
    }

    /// The value as a fast quantity of the same kind; the number is that of
    /// [`Ex::eval_f64`].
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, Length, Velocity};
    ///
    /// let ctx = Context::new();
    /// let h = Length::symbol(&ctx, "h")?;
    /// let v = Velocity::of((2 * (&h * &(ctx.int(1) * STANDARD_GRAVITY))).sqrt());
    /// let v: Velocity<f64> = v.subs(&h, &(ctx.int(20) * METER)).eval_f64()?;
    /// assert_eq!(format!("{v:.3}"), "19.806 m/s");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// To compute one formula for many values, see [`compile`](Self::compile).
    ///
    /// # Errors
    ///
    /// Those of [`Ex::eval_f64`]: a symbol without a value, or a value that
    /// is not real.
    pub fn eval_f64(&self) -> Result<Quantity<K, f64>, SymplexError> {
        self.value.eval_f64().map(Quantity::raw)
    }

    /// Puts a value, or another formula, in the place of a symbol.  Both are
    /// of one kind, or one of them is an unnamed product of the dimension.  Or
    /// a vector in the place of a vector, as [`Vector3::subs`](super::Vector3::subs):
    /// `energy.subs(&r, &position)`.
    ///
    /// A number in the place of the symbol, such as `2 m`, is not looked for: the
    /// formula stays as it is.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, Acceleration, Force, Mass};
    ///
    /// let ctx = Context::new();
    /// let (m, a) = (Mass::symbol(&ctx, "m")?, Acceleration::symbol(&ctx, "a")?);
    /// let f = Force::of(&m * &a);
    /// let f = f.subs(&m, &(ctx.int(10) * KILOGRAM));
    /// let f = f.subs(&a, &(ctx.int(3) * (METER / SECOND / SECOND)));
    /// assert_eq!(f.to_string(), "30 [N]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use = "returns a new quantity; does not modify in place"]
    pub fn subs<T, B: StandsFor<T>>(&self, var: &T, by: &B) -> Self {
        Self::raw(by.put_into(&self.value, var))
    }

    /// The derivative with respect to a symbol, with its dimension.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Acceleration, Length, Time, Velocity};
    ///
    /// let ctx = Context::new();
    /// let (g, t) = (Acceleration::symbol(&ctx, "g")?, Time::symbol(&ctx, "t")?);
    /// let x = Length::of(&g * &t.pow::<2>() / 2);
    /// assert_eq!(Velocity::of(x.diff(&t)).to_string(), "g*t [m/s]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// A variable that counts in another unit goes by the chain rule:
    ///
    /// ```
    /// # use symplex::prelude::*;
    /// # use symplex::quantities::{unit::*, Velocity};
    /// # let ctx = Context::new();
    /// let tau = ctx.symbol("tau");
    /// let x = tau.powi(2) * METER;
    /// assert_eq!(Velocity::of(x.diff(&(&tau * MINUTE))).to_string(), "1/30*tau [m/s]");
    /// ```
    ///
    /// Everything else is a variable of its own, as for [`Ex::diff`]: an
    /// unknown function or its slope, as in Lagrange's equations.
    ///
    /// ```
    /// # use symplex::prelude::*;
    /// # use symplex::quantities::*;
    /// # let ctx = Context::new();
    /// quantities!(ctx; m: Mass, k: Stiffness, t: Time);
    /// let x = Length::function(&ctx, "x", &t)?;
    /// let v = Velocity::of(x.diff(&t));
    /// let lagrangian = Energy::of(&m * &v.pow::<2>() / 2 - &k * &x.pow::<2>() / 2);
    /// assert_eq!(lagrangian.diff(&x).si(), &-(k.si() * x.si()));
    /// assert_eq!(lagrangian.diff(&v).si(), &(m.si() * v.si()));
    /// # Ok::<(), SymplexError>(())
    /// ```
    #[must_use = "returns the derivative as a new quantity"]
    pub fn diff<X: QuantityKind>(
        &self,
        var: &Quantity<X>,
    ) -> Quantity<<K::Dim as DimDiv<X::Dim>>::Out>
    where
        K::Dim: DimDiv<X::Dim>,
    {
        Quantity::raw(match counted_symbol(&var.value) {
            Some((s, dv)) => self.value.diff(&s) / dv,
            None => self.value.diff(&var.value),
        })
    }

    /// An antiderivative with respect to a symbol, with its dimension.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Acceleration, Time, Velocity};
    ///
    /// let ctx = Context::new();
    /// let (a, t) = (Acceleration::symbol(&ctx, "a")?, Time::symbol(&ctx, "t")?);
    /// assert_eq!(Velocity::of(a.integrate(&t)).to_string(), "a*t [m/s]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// A variable that counts in another unit, `&tau * MINUTE`, is substituted,
    /// as in [`diff`](Self::diff).
    ///
    /// As [`Ex::integrate`]: without a constant of integration, and a formal
    /// integral where no antiderivative was found;
    /// [`try_integrate`](Self::try_integrate) gives an error there.
    #[must_use = "returns the antiderivative as a new quantity"]
    pub fn integrate<X>(&self, var: &Quantity<X>) -> Integral<K, X>
    where
        X: QuantityKind,
        K: Factor,
        K::Dim: DimMul<X::Dim>,
    {
        Quantity::raw(match counted_symbol(&var.value) {
            Some((s, dv)) => (&self.value * dv).integrate(&s),
            None => self.value.integrate(&var.value),
        })
    }

    /// [`integrate`](Self::integrate), with an error in the place of a formal
    /// integral.
    ///
    /// # Errors
    ///
    /// Those of [`Ex::try_integrate`]: no antiderivative was found.
    pub fn try_integrate<X>(&self, var: &Quantity<X>) -> Result<Integral<K, X>, SymplexError>
    where
        X: QuantityKind,
        K: Factor,
        K::Dim: DimMul<X::Dim>,
    {
        match counted_symbol(&var.value) {
            Some((s, dv)) => (&self.value * dv).try_integrate(&s),
            None => self.value.try_integrate(&var.value),
        }
        .map(Quantity::raw)
    }

    /// The definite integral over a symbol, with its dimension.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{Energy, Force, Length, Stiffness};
    ///
    /// let ctx = Context::new();
    /// let k = Stiffness::symbol(&ctx, "k")?;
    /// let (s, d) = (Length::symbol(&ctx, "s")?, Length::symbol(&ctx, "d")?);
    /// let work = Force::of(&k * &s).try_integrate_definite(&s, &Length::zero(&ctx), &d)?;
    /// assert_eq!(Energy::of(work).to_string(), "1/2*k*d^2 [J]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Ex::try_integrate_definite`]: the integral diverges, or no
    /// closed form was found.  The variable is a symbol here: one that counts
    /// in another unit, `&tau * MINUTE`, is an error and not substituted as in
    /// [`integrate`](Self::integrate).
    pub fn try_integrate_definite<X, A, B>(
        &self,
        var: &Quantity<X>,
        from: &Quantity<A>,
        to: &Quantity<B>,
    ) -> Result<Integral<K, X>, SymplexError>
    where
        X: QuantityKind,
        A: Compatible<X>,
        B: Compatible<X>,
        K: Factor,
        K::Dim: DimMul<X::Dim>,
    {
        self.value
            .try_integrate_definite(&var.value, &from.value, &to.value)
            .map(Quantity::raw)
    }

    /// The limit where a symbol goes to a value, from both sides.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{quantities, Time, Velocity};
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; v: Velocity [Positive], t: Time, tau: Time [Positive]);
    /// // Falling with drag: the final speed.
    /// let speed = Velocity::of(&v * &(1 - (-&t / &tau).exp()));
    /// let last = speed.try_limit(&t, &Time::infinity(&ctx))?;
    /// assert_eq!(last.to_string(), "v [m/s]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Ex::try_limit`]: there is no limit, or none was found; or
    /// the variable is no symbol (`&tau * MINUTE` is none).
    pub fn try_limit<X, A>(&self, var: &Quantity<X>, at: &Quantity<A>) -> Result<Self, SymplexError>
    where
        A: Compatible<X>,
    {
        self.value.try_limit(&var.value, &at.value).map(Self::raw)
    }

    /// The series around a value of a symbol, with the powers below `order`:
    /// the approximation for small angles, low speeds, short times.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{quantities, unit::*, Energy, Mass, Velocity};
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, v: Velocity);
    /// let c = SPEED_OF_LIGHT.constant(&ctx);
    /// // The energy of a body, for a speed far below that of light.
    /// let gamma = 1 / (1 - (&v / &c).pow::<2>()).sqrt();
    /// let energy = Energy::of(&m * &c.pow::<2>() * gamma);
    /// let slow = energy.try_series(&v, &Velocity::zero(&ctx), 4)?;
    /// let expected = Energy::of(&m * &c.pow::<2>() + &m * &v.pow::<2>() / 2);
    /// assert!(slow.equals(&expected).is_true());
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Ex::try_series`]: there is no series in powers of the
    /// symbol, or none was found; or the variable is no symbol (`&tau *
    /// MINUTE` is none).
    pub fn try_series<X, A>(
        &self,
        var: &Quantity<X>,
        at: &Quantity<A>,
        order: u32,
    ) -> Result<Self, SymplexError>
    where
        A: Compatible<X>,
    {
        self.value
            .try_series(&var.value, &at.value, order)
            .map(Self::raw)
    }

    /// The condition `self < other`, for [`piecewise`](Self::piecewise) and
    /// the solvers.  Whether it holds is
    /// [`is_less_than`](Self::is_less_than).
    #[must_use = "returns a condition"]
    pub fn lt<B>(&self, other: &Quantity<B>) -> BoolEx
    where
        K: Compatible<B>,
    {
        self.value.lt(&other.value)
    }

    /// The condition `self ≤ other`.
    #[must_use = "returns a condition"]
    pub fn le<B>(&self, other: &Quantity<B>) -> BoolEx
    where
        K: Compatible<B>,
    {
        self.value.le(&other.value)
    }

    /// The condition `self > other`.
    #[must_use = "returns a condition"]
    pub fn gt<B>(&self, other: &Quantity<B>) -> BoolEx
    where
        K: Compatible<B>,
    {
        self.value.gt(&other.value)
    }

    /// The condition `self ≥ other`.
    #[must_use = "returns a condition"]
    pub fn ge<B>(&self, other: &Quantity<B>) -> BoolEx
    where
        K: Compatible<B>,
    {
        self.value.ge(&other.value)
    }

    /// Is `self < other`?  [`Truth::Unknown`] if the values do not decide
    /// it, as for two symbols.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, Length};
    ///
    /// let ctx = Context::new();
    /// let (one, two) = (ctx.int(1) * METER, ctx.int(2) * FOOT);
    /// assert!(one.is_less_than(&two).is_false());
    /// assert!(one.is_less_than(&Length::symbol(&ctx, "l")?).is_unknown());
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn is_less_than<B>(&self, other: &Quantity<B>) -> Truth
    where
        K: Compatible<B>,
    {
        decide(&self.lt(other))
    }

    /// Is `self > other`?  [`Truth::Unknown`] if the values do not decide
    /// it.
    pub fn is_greater_than<B>(&self, other: &Quantity<B>) -> Truth
    where
        K: Compatible<B>,
    {
        decide(&self.gt(other))
    }

    /// Are the two equal, whatever their form?  As [`Ex::equals`]:
    /// [`Truth::Unknown`] if that could not be settled.  There is no `==` for
    /// exact quantities, because it would have to answer.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::unit::*;
    ///
    /// let ctx = Context::new();
    /// let speed = ctx.int(90) * (KILOMETER / HOUR);
    /// assert!(speed.equals(&(ctx.int(25) * (METER / SECOND))).is_true());
    /// ```
    pub fn equals<B>(&self, other: &Quantity<B>) -> Truth
    where
        K: Compatible<B>,
    {
        Truth::from(self.value.equals(&other.value))
    }

    /// The value in a unit, rounded to `digits` significant digits, with the
    /// symbol of the unit.  Zeros at the end are not written: `2.25 J`, also
    /// with four digits.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::unit::*;
    ///
    /// let ctx = Context::new();
    /// let e = ctx.int(1) * MEGAELECTRONVOLT;
    /// assert_eq!(e.show(JOULE, 4)?, "1.602e-13 J");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Ex::eval_decimal`]: the formula has a symbol without a
    /// value.
    pub fn show<U>(&self, unit: Unit<U>, digits: u32) -> Result<String, SymplexError>
    where
        K: MeasuredIn<U>,
    {
        let number = self.in_unit(unit).eval_decimal(digits)?;
        Ok(format!("{number} {unit}"))
    }
}

/// Declares symbols with their kinds, each as a `let` binding.
///
/// Assumptions stand in brackets behind the kind.  A declaration can fail
/// (assumptions that contradict earlier ones, a name that has another
/// dimension already), and the macro passes the error on with `?`: use it in a function that returns
/// `Result<_, E>` with `E: From<SymplexError>`.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// let ctx = Context::new();
/// quantities!(ctx; l: Length [Positive], g: Acceleration [Positive]);
/// // A pendulum.  `scaled` multiplies by an exact number that is no integer.
/// let period = Time::of((&l / &g).sqrt().scaled(&(2 * ctx.pi())));
/// let here = period
///     .subs(&l, &(ctx.int(1) * METER))
///     .subs(&g, &(ctx.int(1) * STANDARD_GRAVITY));
/// assert_eq!(here.show(SECOND, 4)?, "2.006 s");
/// # Ok::<(), SymplexError>(())
/// ```
#[macro_export]
macro_rules! quantities {
    ($ctx:expr; $($name:ident : $Q:ty $([$($fact:ident),* $(,)?])?),+ $(,)?) => {
        $(
            let $name = <$Q>::symbol_with(
                &$ctx,
                stringify!($name),
                &[$($($crate::assumptions::Assumption::$fact),*)?],
            )?;
        )+
    };
}
