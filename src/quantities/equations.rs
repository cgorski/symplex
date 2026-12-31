//! Equations, systems and differential equations between quantities.
//!
//! The two sides are compared where an equation is written
//! ([`Quantity::equation`]).  After that the library's own [`Equation`] is
//! enough: equations between forces and between energies stand in one list,
//! and the unknown says of which kind an answer is.

use std::marker::PhantomData;

use super::dim::{DimDiv, DimPow};
use super::exponent::Exp;
use super::kinds::{Compatible, QuantityKind};
use super::quantity::Quantity;
use super::tuple::{Quantities, formulas, in_one_context, names};
use crate::api::context::Context;
use crate::api::eq::Equation;
use crate::api::expr::Ex;
use crate::api::expr_solve_ext::{InitialCondition, LinearSolution, numeric_violation};
use crate::base::assumptions::Props;
use crate::base::errors::SymplexError;
use crate::base::truth::Truth;
use crate::output::lambdify::CompiledFnVec;

// ═══════════════════════════════════════════════════════════════════════════
// One equation
// ═══════════════════════════════════════════════════════════════════════════

impl<K: QuantityKind> Quantity<K> {
    /// The equation `self = rhs`.  Both sides are of one kind, or one of them
    /// is an unnamed product of the dimension; the compiler checks it.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; u: Voltage, r: Resistance, i: Current);
    /// let ohm = u.equation(&(&r * &i));
    /// assert_eq!(ohm.to_string(), "u = i*r");
    /// assert_eq!(i.solve(&ohm)?[0].to_string(), "u/r [A]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// The unknown solves it: [`solve`](Self::solve) for a formula,
    /// [`root_near`](Self::root_near) for a number, [`solve_system`] for
    /// several at once, and [`solve_ode`](Self::solve_ode) if it is a
    /// function.
    ///
    /// Zero has a kind too: `… = 0` is `sum.equation(&Force::zero(&ctx))`.
    ///
    /// If this side has a name and the other is a product without one, the
    /// compiler takes the name for both, and where a name has to be chosen it
    /// says only ``expected `&Quantity<Frequency>`, found `&Quantity<_>` ``.
    /// A 1/s is such a product: `f.equation(&Frequency::cycles(1 / &t))`.
    ///
    /// An [`Equation`] knows no kinds any more.  One that is made from bare
    /// expressions is checked by [`check_equation`](super::check_equation).
    ///
    /// # Panics
    ///
    /// If the sides belong to different contexts, as the operators do.
    pub fn equation<B>(&self, rhs: &Quantity<B>) -> Equation
    where
        K: Compatible<B>,
    {
        Equation::new(self.value.clone(), rhs.value.clone())
    }

    /// Solves an equation for this symbol; the solutions are of its kind.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, v: Velocity [Positive], g: Acceleration [Positive], h: Length [Positive]);
    /// // How fast is it after falling from the height h?
    /// let kinetic = Energy::of(&m * &v.pow::<2>() / 2);
    /// let potential = Energy::of(&m * &g * &h);
    /// let speeds: Vec<Velocity> = v.solve(&kinetic.equation(&potential))?;
    /// assert_eq!(speeds[0].to_string(), "sqrt(2*g*h) [m/s]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// The list is empty if there are solutions and none of them agrees with
    /// what is declared for the symbol: a length declared `[Positive]` that
    /// would have to be −4 m.  `[0]` panics then; `.first()` does not.
    ///
    /// # Errors
    ///
    /// Those of [`Ex::solve`]: no solution whatever the symbol is (`1 m = 2
    /// m`), infinitely many, or none that the solver can express;
    /// [`SymplexError::InvalidArgument`] if the equation belongs to another
    /// context.
    pub fn solve(&self, equation: &Equation) -> Result<Vec<Self>, SymplexError> {
        in_one_context([&self.value, equation.lhs()], "Quantity::solve")?;
        let roots = equation.solve(&self.value)?;
        Ok(roots.into_iter().map(Self::raw).collect())
    }

    /// The number for this symbol that solves an equation, found near a
    /// guess.  For equations that no formula solves; every other symbol has
    /// its value already.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // A diode behind a resistor of 1 kΩ at 5 V: I = I_s·(exp(U/U_T) − 1).
    /// let ctx = Context::new();
    /// quantities!(ctx; u: Voltage);
    /// let (volt, small) = (ctx.int(1) * VOLT, ctx.rational(1, 1000) * MICROAMPERE);
    /// let diode = Current::of(&small * &((&u / &(ctx.int(25) * MILLIVOLT)).exp() - 1));
    /// let resistor = Current::of((5 * &volt - &u) / (ctx.int(1) * KILOOHM));
    /// let drop: Voltage<f64> = u.root_near(&diode.equation(&resistor), 0.7 * VOLT)?;
    /// assert_eq!(format!("{drop:.4}"), "0.3836 V");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// Newton's method, kept in bounds once the difference of the sides has
    /// changed its sign.  Nothing in it depends on the size of the numbers:
    /// a capacitance of 10⁻¹² F is found as well as a mass of 10³⁰ kg.  The
    /// answer is as exact as `f64` computes the two sides.
    ///
    /// # Errors
    ///
    /// [`SymplexError::ComputationFailed`] if no root is found, or if what is
    /// found is none: the sides only come close to each other, or jump past
    /// each other as at a pole.  A root where the sides touch and do not
    /// cross is found only if they are equal there to the last bit.  Also if
    /// the root contradicts what was declared for the symbol (`[Positive]`).
    /// [`SymplexError::FreeSymbol`] if a symbol without a value is left,
    /// [`SymplexError::InvalidArgument`] if this is no symbol, or the equation
    /// belongs to another context.
    pub fn root_near<B>(
        &self,
        equation: &Equation,
        guess: Quantity<B, f64>,
    ) -> Result<Quantity<K, f64>, SymplexError>
    where
        B: Compatible<K>,
    {
        const OPERATION: &str = "Quantity::root_near";
        in_one_context([&self.value, equation.lhs()], OPERATION)?;
        let name = names(&self, OPERATION)?.concat();
        let slope = equation.to_expr().diff(&self.value);
        let sides = Sides(Ex::compile_many(
            &[equation.lhs(), equation.rhs(), &slope],
            &[&name],
        )?);
        let shown = |x: f64| Quantity::<K, f64>::raw(x);
        let root = sides.root_near(guess.value).map_err(|(x, gap)| {
            let why = if gap.is_finite() {
                format!(
                    "no root found near {}: the search ended at {name} = {}, where the sides \
                     differ by {gap:e}",
                    shown(guess.value),
                    shown(x)
                )
            } else {
                format!("the equation has no real value at {name} = {}", shown(x))
            };
            SymplexError::computation_failed(OPERATION, why)
        })?;
        if let Some(declared) = self.contradicts(root) {
            return Err(SymplexError::computation_failed(
                OPERATION,
                format!(
                    "found {name} = {}, which is not {declared} as declared; try another guess",
                    shown(root)
                ),
            ));
        }
        Ok(Quantity::raw(root))
    }

    /// What was declared for the symbol and does not hold for `value`.
    fn contradicts(&self, value: f64) -> Option<&'static str> {
        let declared = {
            let inner = self.value.inner.read();
            crate::transforms::solve::declared_domain(&inner.arena, self.value.raw_id())
        }?;
        // Signs without a tolerance: −10⁻¹² F is not nearly positive.
        let is = |p: Props| Truth::from(declared.query(p)).is_true();
        if is(Props::POSITIVE) && value <= 0.0 {
            Some("positive")
        } else if is(Props::NEGATIVE) && value >= 0.0 {
            Some("negative")
        } else if is(Props::NONNEGATIVE) && value < 0.0 {
            Some("nonnegative")
        } else if is(Props::NONPOSITIVE) && value > 0.0 {
            Some("nonpositive")
        } else {
            numeric_violation(&declared, value)
        }
    }
}

/// The two sides of an equation in one unknown, and the derivative of their
/// difference, compiled.
struct Sides(CompiledFnVec);

/// The most steps of [`Sides::root_near`].  Bisection from one end of the
/// range of `f64` to the other takes 2,098 (1,074 + 1,024), and a step of
/// Newton's is taken only if it is less than half of the step before: no more
/// of them either.
const STEPS: usize = 4_200;

/// How often a step is halved: after 60 times it is below the last bit.
const HALVINGS: usize = 60;

/// How far from a root the sides are looked at, as a power of 2 of the last
/// bit: 2²⁶ of them are 10⁻⁸ of the value, the exactness that is left when
/// half of the digits cancel.
const WIDENINGS: i32 = 26;

/// The two sides at one point, and the slope of their difference.
#[derive(Clone, Copy)]
struct At {
    left: f64,
    right: f64,
    slope: f64,
}

impl At {
    fn gap(self) -> f64 {
        self.left - self.right
    }

    /// Equal to the last bit.
    fn meet(self) -> bool {
        self.gap().is_finite() && self.left == self.right
    }

    fn is_other_sign(self, than: At) -> bool {
        (self.gap() < 0.0) != (than.gap() < 0.0)
    }
}

impl Sides {
    fn at(&self, x: f64) -> At {
        let mut out = [f64::NAN; 3];
        self.0.call(&[x], &mut out);
        let [left, right, slope] = out;
        At { left, right, slope }
    }

    /// A root, or where the search ended and the difference of the sides
    /// there.
    fn root_near(&self, guess: f64) -> Result<f64, (f64, f64)> {
        let (mut x, mut here) = (guess, self.at(guess));
        // Where the difference has the other sign than at `x`.
        let mut other: Option<f64> = None;
        let mut last = f64::INFINITY;
        for _ in 0..STEPS {
            let newton = x - here.gap() / here.slope;
            if here.meet() || !here.gap().is_finite() || newton == x {
                break;
            }
            let (next, there) = match other {
                Some(end) => {
                    // Between the two signs: Newton's step while the steps
                    // shrink by half, else half of the way.
                    let inside = (x.min(end)..x.max(end)).contains(&newton);
                    let next = if inside && (newton - x).abs() < last / 2.0 {
                        newton
                    } else {
                        x + (end - x) / 2.0
                    };
                    if next == x || next == end {
                        break;
                    }
                    (next, self.at(next))
                }
                None => {
                    // Newton's step, halved until the sides come closer.
                    let mut step = newton - x;
                    let closer = std::iter::repeat_with(|| {
                        let next = x + step;
                        step /= 2.0;
                        (next, self.at(next))
                    })
                    .take(HALVINGS)
                    .find(|(_, there)| {
                        let gap = there.gap();
                        gap.abs() < here.gap().abs()
                            || (gap.is_finite() && there.is_other_sign(here))
                    });
                    let Some(found) = closer else { break };
                    found
                }
            };
            if there.is_other_sign(here) {
                other = Some(x);
            }
            last = (next - x).abs();
            (x, here) = (next, there);
        }
        if self.is_root(x, here) {
            Ok(x)
        } else {
            Err((x, here.gap()))
        }
    }

    /// Is `x` a root, as exactly as the sides are computed?  Their difference
    /// has two signs around it, or they are equal there; and on both sides of
    /// `x` it grows with the distance.  At a pole it shrinks, at a jump it
    /// stays, and where `exp(-x)` has become 0 it stays 0.
    fn is_root(&self, x: f64, here: At) -> bool {
        let grows = |near: f64| {
            let (close, far) = (self.at(x + near), self.at(x + 1024.0 * near));
            let further = close.gap().abs() <= far.gap().abs() / 2.0;
            (further && !far.meet() && far.gap().is_finite()).then_some(far)
        };
        let around = |near: f64| match (grows(-near), grows(near)) {
            (Some(left), Some(right)) => here.meet() || left.is_other_sign(right),
            _ => false,
        };
        if x.is_normal() {
            (0..=WIDENINGS).any(|k| around(x.abs() * f64::EPSILON * 2f64.powi(k)))
        } else {
            // 0 has no last bit to count from: from 1 down to 2⁻¹⁰⁰⁰.
            (0..=20).any(|k| around(2f64.powi(-50 * k)))
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Systems
// ═══════════════════════════════════════════════════════════════════════════

/// The answer of [`solve_system`]: `T` is the tuple of the unknowns, each a
/// formula of its kind.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub enum Solution<T> {
    /// Exactly one solution.
    Unique(T),
    /// Infinitely many: some unknowns can be chosen freely.
    Parametric {
        /// Every unknown, in terms of the free ones.  A free one is itself.
        solution: T,
        /// The free ones, as bare symbols with the names of the unknowns.
        /// Each has its dimension still: `Current::try_from_ex(&free[0])?`.
        free: Vec<Ex>,
    },
    /// The equations contradict each other.
    Inconsistent,
}

impl<T> Solution<T> {
    /// The one solution.
    ///
    /// # Errors
    ///
    /// [`SymplexError::NoSolution`] if the equations contradict each other,
    /// [`SymplexError::InfiniteSolutions`] if some unknowns can be chosen
    /// freely; the reason names them.
    pub fn unique(self) -> Result<T, SymplexError> {
        const OPERATION: &str = "solve_system";
        match self {
            Solution::Unique(values) => Ok(values),
            Solution::Parametric { free, .. } => {
                let names: Vec<String> = free.iter().map(|e| format!("`{e}`")).collect();
                Err(SymplexError::infinite_solutions(
                    OPERATION,
                    format!("{} can be chosen freely", names.join(", ")),
                ))
            }
            Solution::Inconsistent => Err(SymplexError::no_solution(
                OPERATION,
                "the equations contradict each other",
            )),
        }
    }
}

/// Solves linear equations for several unknowns at once.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::{unit::*, *};
///
/// // Two weights on one rope over a pulley.
/// let ctx = Context::new();
/// quantities!(ctx; m1: Mass, m2: Mass, g: Acceleration, a: Acceleration, rope: Force);
/// let equations = [
///     Force::of(&m1 * &g - &rope).equation(&(&m1 * &a)),
///     Force::of(&rope - &m2 * &g).equation(&(&m2 * &a)),
/// ];
/// let (a, rope) = solve_system(&equations, (&a, &rope))?.unique()?;
///
/// // `a` is an `Acceleration` and `rope` a `Force`, both formulas.
/// let f = compile((&a, &rope), (&m1, &m2, &g))?;
/// let (a, rope) = f.call((3.0 * KILOGRAM, 2.0 * KILOGRAM, 1.0 * STANDARD_GRAVITY));
/// assert_eq!(format!("{a:.5}"), "1.96133 m/s²"); // g·(3 − 2)/(3 + 2)
/// assert_eq!(format!("{rope:.4}"), "23.5360 N"); // 2·3·2/(3 + 2)·g
/// # Ok::<(), SymplexError>(())
/// ```
///
/// The unknowns are one reference or a tuple of one to eight; a formula in
/// the coefficients is a value like any other.  The solution is the generic
/// one, as that of [`linsolve`](crate::polysys::linsolve): a denominator is
/// taken as different from zero.  What was declared for an unknown
/// (`[Positive]`) is not checked.
///
/// With too few equations some unknowns stay free.  They keep their names:
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// // Two springs side by side carry a load; how they share it is open.
/// let ctx = Context::new();
/// quantities!(ctx; load: Force, a: Force, b: Force);
/// let shared = solve_system(&[load.equation(&(&a + &b))], (&a, &b))?;
/// let Solution::Parametric { solution: (a, _), free } = shared else {
///     return Err(SymplexError::invalid_argument("example", "one is free"));
/// };
/// assert_eq!(a.to_string(), "-b + load [N]");
/// let b = Force::try_from_ex(&free[0])?; // the symbol `b` still is a force
/// assert_eq!(b.to_string(), "b [N]");
/// # Ok::<(), SymplexError>(())
/// ```
///
/// A solution with letters is right and often not in the form of a textbook.
/// `i1.rewrite(|e| e.simplify_rational())` makes one fraction of it, such as
/// `(r2*u1 - r3*u2 + r3*u1)/(r1*r2 + r1*r3 + r2*r3)` for two meshes with a
/// common resistor.
///
/// Equations that are not linear: [`Quantity::solve`] one after the other, or
/// [`Quantity::root_near`]; systems of polynomials are solved for bare
/// expressions by [`solve_system_ex`](crate::polysys::solve_system_ex).
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if there is no equation, if one is not
/// linear in the unknowns, if an unknown is no symbol or is given twice, or
/// if the quantities belong to different contexts.
/// [`SymplexError::ComputationFailed`] if it stays undecided whether the
/// equations contradict each other.
pub fn solve_system<T, U: Quantities<Exact = T>>(
    equations: &[Equation],
    unknowns: U,
) -> Result<Solution<T>, SymplexError> {
    const OPERATION: &str = "solve_system";
    let symbols = formulas(&unknowns);
    let sides = equations.iter().map(Equation::lhs);
    in_one_context(symbols.iter().copied().chain(sides), OPERATION)?;
    names(&unknowns, OPERATION)?;
    let symbols: Vec<Ex> = symbols.into_iter().cloned().collect();
    let typed = |pairs: Vec<(Ex, Ex)>| {
        U::exact(&mut pairs.into_iter().map(|(_, value)| value)).ok_or_else(|| {
            SymplexError::computation_failed(OPERATION, "the solver left out an unknown")
        })
    };
    Ok(
        match crate::api::expr_solve_ext::linsolve(equations, &symbols)? {
            LinearSolution::Unique(pairs) => Solution::Unique(typed(pairs)?),
            LinearSolution::Parametric { solution, free } => Solution::Parametric {
                solution: typed(solution)?,
                free,
            },
            LinearSolution::Inconsistent => Solution::Inconsistent,
        },
    )
}

// ═══════════════════════════════════════════════════════════════════════════
// Differential equations
// ═══════════════════════════════════════════════════════════════════════════

/// The derivative of a `K` by an `X`, `N` times.
type Derived<K, X, const N: i8> =
    <<K as QuantityKind>::Dim as DimDiv<<<X as QuantityKind>::Dim as DimPow<Exp<N>>>::Out>>::Out;

/// The orders of [`Initial::derivative`], as the type `Exp<N>`.
#[diagnostic::on_unimplemented(
    message = "a condition for a derivative of this order does not exist",
    label = "the order is a number from 0 to 8"
)]
pub trait Order {
    const ORDER: usize;
}
macro_rules! orders {
    ($($n:literal)+) => { $(
        impl Order for Exp<$n> {
            const ORDER: usize = $n;
        }
    )+ };
}
orders!(0 1 2 3 4 5 6 7 8);

/// What is known of the solution of a differential equation at one point, for
/// [`Quantity::solve_ode`]: an `x(t)` of the kind `K` over a `t` of the kind
/// `X`.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// quantity!(pub BendingStiffness(Ei) = Force * Area);
/// quantity!(pub LineLoad(Q) = Force / Length);
/// quantity!(pub Curvature(C) = Ratio / Length);
///
/// // A cantilever under its own weight q: E·I·y⁗ = q, clamped at 0, free at l.
/// let ctx = Context::new();
/// quantities!(ctx; s: Length, l: Length [Positive], ei: BendingStiffness, q: LineLoad);
/// let y = Length::function(&ctx, "y", &s)?;
/// let bent = y.diff(&s).diff(&s).diff(&s).diff(&s);
/// let start = Length::zero(&ctx);
/// let line = y.solve_ode(
///     &q.equation(&(&ei * &bent)),
///     &s,
///     &[
///         Initial::value(&start, &start),
///         Initial::slope(&start, &Ratio::zero(&ctx)),
///         Initial::derivative::<2>(&l, &Curvature::zero(&ctx)),
///         Initial::derivative::<3>(&l, &(Curvature::zero(&ctx) / &l)),
///     ],
/// )?;
/// let end = line.subs(&s, &l).simplify();
/// assert_eq!(end.to_string(), "q*l^4/(8*ei) [m]");
/// # Ok::<(), SymplexError>(())
/// ```
pub struct Initial<K, X> {
    condition: InitialCondition,
    kinds: PhantomData<fn() -> (K, X)>,
}

impl<K: QuantityKind, X: QuantityKind> Initial<K, X> {
    fn new(order: usize, at: &Ex, value: &Ex) -> Self {
        Initial {
            condition: InitialCondition {
                order,
                x: at.clone(),
                value: value.clone(),
            },
            kinds: PhantomData,
        }
    }

    /// `x(at) = value`.
    pub fn value(at: &Quantity<impl Compatible<X>>, value: &Quantity<impl Compatible<K>>) -> Self {
        Self::new(0, &at.value, &value.value)
    }

    /// `x′(at) = value`, a velocity if `x` is a length and `t` a time.
    ///
    /// The slope of an angle is a 1/s without a name, so an angular velocity
    /// goes in with `unnamed()`:
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// // A pendulum with small swings, let go at the angle phi0.
    /// let ctx = Context::new();
    /// quantities!(ctx; t: Time, g: Acceleration [Positive], l: Length [Positive], phi0: Angle);
    /// let phi = Angle::function(&ctx, "phi", &t)?;
    /// let swing = phi.diff(&t).diff(&t).equation(&-(&g / &l * &phi));
    /// let (start, rest) = (Time::zero(&ctx), AngularVelocity::zero(&ctx));
    /// let conditions = [
    ///     Initial::value(&start, &phi0),
    ///     Initial::slope(&start, &rest.unnamed()),
    /// ];
    /// let motion = phi.solve_ode(&swing, &t, &conditions)?;
    /// assert_eq!(motion.to_string(), "phi0*cos(t*sqrt(g)/sqrt(l)) [rad]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn slope(
        at: &Quantity<impl Compatible<X>>,
        value: &Quantity<impl Compatible<<K::Dim as DimDiv<X::Dim>>::Out>>,
    ) -> Self
    where
        K::Dim: DimDiv<X::Dim>,
    {
        Self::new(1, &at.value, &value.value)
    }

    /// `x⁽ᴺ⁾(at) = value` for an `N` up to 8, for equations of a higher order:
    /// `Initial::derivative::<2>(&t0, &a0)`.
    pub fn derivative<const N: i8>(
        at: &Quantity<impl Compatible<X>>,
        value: &Quantity<impl Compatible<Derived<K, X, N>>>,
    ) -> Self
    where
        Exp<N>: Order,
        X::Dim: DimPow<Exp<N>>,
        K::Dim: DimDiv<<X::Dim as DimPow<Exp<N>>>::Out>,
    {
        Self::new(<Exp<N> as Order>::ORDER, &at.value, &value.value)
    }
}

impl<K: QuantityKind> Quantity<K> {
    /// An unknown function of a quantity, `x(t)`: the unknown of a
    /// differential equation.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; t: Time);
    /// let x = Length::function(&ctx, "x", &t)?;
    /// assert_eq!(x.to_string(), "x(t) [m]");
    /// let v = Velocity::of(x.diff(&t));
    /// assert_eq!(v.to_string(), "Derivative(x(t), t) [m/s]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// The name is declared as that of a [`symbol`](Self::symbol), so the
    /// context remembers what it measures.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `name` is empty, is that of a
    /// built-in function, or is declared with another dimension; or if `of`
    /// belongs to another context.  Built in are `sin` and also `C` and `W`,
    /// and capitals make no difference: a concentration is `c1`, not `c`.
    pub fn function<X>(ctx: &Context, name: &str, of: &Quantity<X>) -> Result<Self, SymplexError> {
        in_one_context([&ctx.zero(), &of.value], "Quantity::function")?;
        let function = ctx.function(name).map_err(|e| match name {
            "" => e,
            _ => SymplexError::invalid_argument(
                "Quantity::function",
                format!(
                    "`{name}` is the name of a built-in function (capitals make no difference); \
                     give the unknown another one, `{name}1`"
                ),
            ),
        })?;
        // The symbol of that name: the two are one entry in the table, so what
        // is declared for one holds for the other.
        Self::symbol(ctx, name)?;
        Ok(Self::raw(function.apply(&[&of.value])))
    }

    /// Solves a differential equation for this unknown, an `x(t)` made by
    /// [`function`](Self::function).
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; t: Time, m: Mass [Positive], k: Stiffness [Positive], x0: Length);
    /// let x = Length::function(&ctx, "x", &t)?;
    /// // A mass on a spring, let go at x0: m·x″ = −k·x.
    /// let newton = (&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    /// let (start, rest) = (Time::zero(&ctx), Velocity::zero(&ctx));
    /// let motion = x.solve_ode(
    ///     &newton,
    ///     &t,
    ///     &[Initial::value(&start, &x0), Initial::slope(&start, &rest)],
    /// )?;
    /// assert_eq!(motion.to_string(), "x0*cos(t*sqrt(k)/sqrt(m)) [m]");
    ///
    /// // Without conditions: the general solution.
    /// let any = x.solve_ode(&newton, &t, &[])?;
    /// assert_eq!(any.to_string(), "C1*cos(t*sqrt(k/m)) + C2*sin(t*sqrt(k/m)) [m]");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// **`[Positive]` matters.**  A stiffness and a mass are positive, and the
    /// solver does not know it: without the word the same motion comes out as
    /// a sum of `exp(±t*sqrt(-k/m))`, which is right for every sign and has no
    /// cosine.
    ///
    /// The sizes matter in the same way.  A damped oscillator with open numbers
    /// has `sqrt(c^2 - 4*k*m)` in its answer.  Where the damping is weak that
    /// root is not real, and [`compile`](Self::compile) gives NaN although the
    /// motion is real: put the numbers in before solving, and the answer has a
    /// cosine.
    ///
    /// **A real motion may come out with `I` in it**, as that of an oscillator
    /// driven at its resonance does, and [`compile`](Self::compile) refuses
    /// the `I`.  With every symbol declared, `t: Time [Real]` and so on,
    /// `motion.rewrite(|e| e.expand_complex().simplify())` is the real form,
    /// `a*t*sin(t*w)/(2*w)`.
    ///
    /// **The constants `C1`, `C2`, … have no declared dimension**, so
    /// [`dimension_of`](super::dimension_of) refuses a general solution; the
    /// answer has the kind of the unknown all the same.  Constants that the
    /// conditions leave open stay in the answer.
    ///
    /// The conditions may be given at different points ([`Initial`]).
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if this is not a function of `var`,
    /// or the equation is not an ordinary differential equation for it; the
    /// reason says what to write.  [`SymplexError::ComputationFailed`] if no
    /// method solves the equation, or the solution cannot be written as `x(t) =
    /// …`; [`SymplexError::NoSolution`] if the conditions contradict each
    /// other.
    pub fn solve_ode<X: QuantityKind>(
        &self,
        ode: &Equation,
        var: &Quantity<X>,
        start: &[Initial<K, X>],
    ) -> Result<Self, SymplexError> {
        const OPERATION: &str = "Quantity::solve_ode";
        let conditions: Vec<InitialCondition> = start.iter().map(|i| i.condition.clone()).collect();
        in_one_context(
            [&self.value, &var.value, ode.lhs()]
                .into_iter()
                .chain(conditions.iter().flat_map(|c| [&c.x, &c.value])),
            OPERATION,
        )?;
        // A bare symbol stands for a function there, with formal
        // derivatives; those of a quantity were 0 when the equation was made.
        if self.value.as_symbol().is_some() {
            let (x, t) = (&self.value, &var.value);
            return Err(SymplexError::invalid_argument(
                OPERATION,
                format!(
                    "`{x}` is a symbol and does not depend on `{t}`: make the unknown `{x}({t})` \
                     with `function(&ctx, \"{x}\", &{t})`"
                ),
            ));
        }
        let ode = ode.to_expr();
        if !ode.contains(&self.value) {
            return Err(SymplexError::invalid_argument(
                OPERATION,
                format!("the equation does not contain the unknown `{}`", self.value),
            ));
        }
        let solution = if conditions.is_empty() {
            ode.try_solve_ode(&self.value, &var.value)?
        } else {
            ode.solve_ode_ivp(&self.value, &var.value, &conditions)?
        };
        if solution.contains(&self.value) {
            return Err(SymplexError::computation_failed(
                OPERATION,
                format!(
                    "the solution is known only as an equation, `{solution} = 0`, that could not \
                     be solved for `{}`",
                    self.value
                ),
            ));
        }
        Ok(Self::raw(solution))
    }
}
