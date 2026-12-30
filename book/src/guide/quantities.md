# Physical Quantities

A number in a program does not say what it measures: 5 can be metres, seconds or volts, and the compiler adds them all. With `symplex::quantities` a number carries a label, and a line that adds a length to a time does not compile.

```rust
use symplex::quantities::{unit::*, *};

fn braking_distance(v: Velocity<f64>, a: Acceleration<f64>) -> Length<f64> {
    Length::of(v.pow::<2>() / (2.0 * a))
}

fn main() {
    let v = Velocity::of(90.0 * (KILOMETER / HOUR));
    let a = Acceleration::of(6.25 * (METER / SECOND.pow::<2>()));
    let d = braking_distance(v, a);
    assert_eq!(d.to_string(), "50 m");
    assert_eq!(format!("{:.1}", d.in_unit(FOOT)), "164.0");
}
```

Two imports are needed: `quantities::*` has the types (`Length`, `Force`, …) and `quantities::unit::*` the units (`METER`, `HOUR`, …). The label exists only for the compiler: a `Force<f64>` is eight bytes and as fast as the bare `f64`.

This module replaces [`symplex::units`](./units.md), which goes away in a later release. The two do not mix.

## Make, calculate, name, read

There are four steps, and the example above has them all.

1. **Make** a quantity: a number times a unit, `90.0 * (KILOMETER / HOUR)`. Units multiply and divide like numbers.
2. **Calculate.** Products, quotients, powers and roots work out their dimension by themselves. The result has no name yet.
3. **Name** it with `of`: `Length::of(…)`. The compiler checks the dimension, so a formula with a forgotten square is an error here.
4. **Read** the number in the unit you want: `d.in_unit(FOOT)`. A quantity does not remember the unit it was made with; inside there are always SI units.

Why the names? An energy and a torque have the same dimension, kg·m²/s², and their sum is still a mistake:

```rust,compile_fail
use symplex::quantities::{unit::*, *};

fn main() {
    let work = 60.0 * JOULE;
    let torque = Torque::of(20.0 * NEWTON * (3.0 * METER));
    let sum = work + torque;    // error: `Energy` and `Torque` cannot be added
}
```

## Formulas

`Force<f64>` holds a number. `Force` alone holds a formula: exact numbers, symbols, derivatives, integrals, equations. The rules are the same.

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity, h: Length, g: Acceleration, t: Time);

    // A derivative divides by the unit of the variable.
    let fallen = Length::of(&g * &t.pow::<2>() / 2);
    assert_eq!(Velocity::of(fallen.diff(&t)).to_string(), "g*t [m/s]");

    // How fast is it after falling from the height h?
    let kinetic = Energy::of(&m * &v.pow::<2>() / 2);
    let potential = Energy::of(&m * &g * &h);
    assert_eq!(kinetic.solve_eq(&potential, &v)?.len(), 2);    // up and down

    // A formula becomes a fast function that takes and returns quantities.
    let speed = Velocity::of((2 * (&g * &h)).sqrt()).compile((&g, &h))?;
    let v = speed.call((1.0 * STANDARD_GRAVITY, 20.0 * METER));
    assert_eq!(format!("{v:.3}"), "19.806 m/s");
    Ok(())
}
```

`quantities!` declares symbols, each with its kind; assumptions stand in brackets, `m: Mass [Positive]`. It can fail and passes the error on with `?`, so the function returns a `Result`. `Mass::symbol(&ctx, "m")?` declares one.

**One name, one dimension.** The context remembers what a symbol measures. A `T` that was declared as a time cannot become a temperature:

```rust
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let period = Time::symbol(&ctx, "T")?;
    let refused = Temperature::symbol(&ctx, "T").unwrap_err();
    assert!(refused.to_string().contains("`T` is already declared as a time (s)"));
    assert_eq!(period.to_string(), "T [s]");
    Ok(())
}
```

It remembers the dimension, not the name of the kind. An energy `E` and a torque `E` are one symbol, and so are an `f` in hertz and an `f` in radians per second: give such pairs two names.

## Temperatures

20 °C is a place on a scale, and "10 degrees warmer" is a distance. They are two kinds, `Temperature` and `TemperatureDifference`. The difference of two temperatures is a distance, a temperature plus a distance is a temperature, and the sum of two temperatures does not compile. A distance is written with `KELVINS`:

```rust
use symplex::quantities::{unit::*, *};

fn main() {
    let morning = 20.0 * CELSIUS;
    let noon = morning + 10.0 * KELVINS;
    assert_eq!(format!("{:.1}", noon.in_unit(CELSIUS)), "30.0");
    assert_eq!(format!("{:.1}", noon.in_unit(FAHRENHEIT)), "86.0");

    // Heating a kilogram of water BY 20 °C: a distance, `CELSIUS_DEGREES`.
    let c = 4186.0 * (JOULE / (KILOGRAM * CELSIUS));
    let heat = Energy::of(1.0 * KILOGRAM * c * (20.0 * CELSIUS_DEGREES));
    assert_eq!(format!("{:.2}", heat.in_unit(KILOJOULE)), "83.72");
}
```

Take care in products: a `Temperature` counts from absolute zero there, because the gas law needs it. With `20.0 * CELSIUS` the heat above would be 1227 kJ, and the compiler does not object.

## Hertz and radians per second

One turn per second is 1 Hz and 2π rad/s, and both are 1/s. The compiler cannot know which one a quotient means, so `of` does not work here and a word is needed:

```rust
use symplex::quantities::{unit::*, *};

fn main() {
    let wheel = AngularVelocity::radians(10.0 * METER / (1.0 * SECOND) / (2.0 * METER));
    assert_eq!(wheel.to_string(), "5 rad/s");
    let mains = Frequency::cycles(50.0 / (1.0 * SECOND));
    assert_eq!(mains.to_angular_velocity().in_unit(RPM), 3000.0);
}
```

## Units and kinds of your own

```rust
use symplex::quantities::{unit::*, *};

const FURLONG: Unit<kind::Length> = FOOT.multiple("fur", 660, 1);
quantity!(/** Paint on a wall. */ pub Coverage(CoverageKind) = Area / Volume);

fn main() {
    assert_eq!((5.0 * FURLONG).in_unit(METER), 1005.84);
    let paint = Coverage::of(12.0 * SQUARE_METER / (1.0 * LITER));
    assert!((paint * (5.0 * LITER)).is_close(60.0 * SQUARE_METER, 1e-12));
}
```

## What it does not do

- Radians count as a pure number, so an angular velocity times Planck's constant passes as an energy although a factor 2π is missing.
- `x * METER` takes any expression `x` for a number; what is inside is not checked.
- Units that are known only at run time, such as the text `"9.81 m/s^2"` in a file, and vectors of quantities are not there yet.
- Decibels, pH and measurement uncertainties are not covered.

The documentation of the module `symplex::quantities` has the full list, the tables of kinds and units, and the rules for printing.
