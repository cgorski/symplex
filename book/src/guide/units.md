# Dimensional Analysis

> This page describes `symplex::units`. For new code use [`symplex::quantities`](./quantities.md), which replaces it; `symplex::units` goes away in a later release.

`symplex::units` provides **compile-time** dimensional analysis: a quantity's dimension is part of its Rust type, so adding a `Mass` to a `Length` does not compile, and differentiating a `Length` with respect to a `Time` yields a `Velocity`. Underneath, every quantity is an `Ex` in SI base units, so all the symbolic machinery still applies.

## Quantity types

`Qty<D>` is generic over a type-level dimension `Dim<L, M, T, I, Θ, N, J>` (powers of length, mass, time, current, temperature, amount, luminous intensity, as `typenum` integers). Thirty named aliases cover the common cases: `Length`, `Mass`, `Time`, `Current`, `Temperature`, `Area`, `Volume`, `Velocity`, `Acceleration`, `AngularVelocity`, `Frequency`, `Force`, `Energy`, `Torque`, `Power`, `Momentum`, `AngularMomentum`, `MomentOfInertia`, `Pressure`, `Stiffness`, `Damping`, `Voltage`, `Resistance`, `Inductance`, `Capacitance`, `Charge`, `MagneticFlux`, `Dimensionless`, `Angle`, ….

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration, d: Length);

    // The formula has the dimension of a force, or it does not compile.
    let f = dim!(ctx, Force: m * a);
    println!("F = {f}");                          // a*m [N]

    let w = dim!(ctx, Energy: f * d);
    println!("W = {w}");                          // a*d*m [J]

    // A value has a unit.
    let here = f
        .subs(&m, &(ctx.int(10) * KILOGRAM))
        .subs(&a, &(ctx.rational(981, 100) * (METER / SECOND.pow::<2>())));
    assert_eq!(here.to_string(), "981/10 [N]");
    assert_eq!(here.show(KILONEWTON, 4)?, "0.0981 kN");
    Ok(())
}
```

`Mass + Length` is a type error. The named types do not multiply each other with `*`: `dim!` is where a product gets its name, and it computes the dimension of the whole formula at the type level. `dim!(ctx, Force: m * a)` compiles, `dim!(ctx, Energy: m * a)` does not.

The rules of a formula:

- An identifier is your variable, always. There are no reserved names, so π is bound first: `let pi = Dimensionless::from_ex(ctx.pi());`. The same line, with any expression in place of `ctx.pi()`, makes a raw `Ex` usable as a pure number. A quantity is not multiplied with a raw `Ex` directly, inside or outside `dim!`.
- `x^n` works for every integer literal, `sqrt(x)` and `x^(p/q)` when the exponents of the dimension stay whole: `sqrt(area)` is a `Length`, `sqrt(length)` does not compile. Any other exponent needs pure numbers on both sides.
- `sin`, `cos`, `tan`, `exp`, `ln`, the hyperbolic and the inverse functions take a pure number or an angle: `ln(p / p0)`, not `ln(p)`. `abs` keeps the dimension.

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length, g: Acceleration);
    let pi = Ratio::from_si(ctx.pi());

    let period = dim!(ctx, Time: 2 * pi * sqrt(l / g));
    let one_metre = period
        .subs(&l, &(ctx.int(1) * METER))
        .subs(&g, &(ctx.rational(981, 100) * (METER / SECOND.pow::<2>())));
    assert_eq!(one_metre.show(SECOND, 4)?, "2.006 s");
    Ok(())
}
```

One thing the types cannot see is a factor 2π. The radian is the pure number 1, so `AngularVelocity` and `Frequency` are both `1/s`: `dim!(ctx, AngularVelocity: 1 / t)` is 1 rad/s for a period of 1 s, although one revolution per second is 2π rad/s. Write `2 * pi / t`, or build the `Frequency` and convert it with `AngularVelocity::from(f)`, which multiplies by 2π.

## Typed calculus

`diff_wrt(&Time)` divides the dimension by time; `integrate_wrt` multiplies. Build the formula with `expr!` on raw symbols and wrap it with `from_ex`:

```rust
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; g, t);                    // raw symbols for expr!
    let t_var = Time::symbol(&ctx, "t");

    let x = Length::from_ex(expr!(ctx, 1 / 2 * g * t ^ 2));
    let v: Velocity = x.diff_wrt(&t_var);         // d(Length)/d(Time)
    let acc: Acceleration = v.diff_wrt(&t_var);
    println!("{x}\n{v}\n{acc}");                  // 1/2*g*t^2 [m]  g*t [m/s]  g [m/s²]
    println!("{}", acc.inner());                  // the underlying Ex: g
}
```

## Exact conversions

Named constructors convert from other units with **exact rational** factors: `Length::inches(&x)`, `Length::miles(&x)`, `Force::pound_force(&x)`, `Pressure::psi(&x)`, `Energy::btu(&x)`, `Volume::us_gallons(&x)`, … (about 120 constructors in total). The result is in SI.

```rust
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let one = ctx.int(1);
    println!("{}", Length::inches(&one).eval());          // 127/5000 [m]
    println!("{}", Force::pound_force(&one).eval());      // exact rational newtons
    println!("{}", Pressure::psi(&one).eval());
    println!("{}", Energy::btu(&one).eval());
    println!("{:.6}", Volume::us_gallons(&one).eval_f64().unwrap() * 1000.0);   // 3.785412 L
}
```

## Physical constants

`symplex::units::constants` provides typed constants (`speed_of_light`, `standard_gravity`, `planck_constant`, `boltzmann_constant`, `gravitational_constant`, …) as `PhysicalConstant` nodes that display by name and evaluate on demand. All but one are exact by definition (the SI of 2019, and the convention of 1901 for `g_0`); the gravitational constant `G` is measured, 6.67430(15) × 10⁻¹¹ m³/(kg·s²) in CODATA 2018, so only the first four or five digits of a result with it mean anything. `cargo run --example physics_constants` shows them.

## Compile-time assertions

`symplex::const_assert_dim!` asserts a dimensional identity at compile time (for example that `Energy` equals `Force × Length`); `symplex::units::inference` infers dimensions of an untyped expression from a `DimMap` of the dimensions of its symbols and physical constants (`constants::physical_constants_dimmap()` has the latter; one without an entry is an error). See `examples/units_physics.rs`.

## Code generation with `uom`

`CodegenOptions::with_uom()` (plus `param_units` / `return_unit`) annotates generated Rust functions with [`uom`](https://crates.io/crates/uom) quantity types at the boundary (raw `f64` inside). `cargo run --example units_engineering` shows a motor-design workflow ending in typed generated code.

## Examples

```sh
cargo run --example units_physics           # Newton, Ohm, pendulum, compile-time assertions
cargo run --example units_electrical        # Circuit analysis with units
cargo run --example units_engineering       # Motor design, imperial conversions, uom codegen
cargo run --example units_kinematics        # Kinematics with typed calculus
cargo run --example units_lagrangian        # Lagrangian mechanics with units
```
