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

Five ideas carry the module, and this page takes them in order:

1. A quantity is a number with a **label** that says what it is: a length, a force.
2. A unit is a **ruler**. It makes a quantity from a number and reads the number back.
3. A temperature is a **place** on a scale, and the difference of two is a **distance**.
4. Hertz and radians per second are **twins**: both are 1/s, and you say which one is meant.
5. A quantity is **fast**, with an `f64` inside, or **exact**, a formula with symbols.

What arrives while the program runs has its own sections: [quantities from text](#quantities-from-text), [files and tables](#files-and-tables), [lines and plots](#lines-and-plots), and [checking formulas](#checking-formulas).

A program that used the older module `symplex::units`, gone since 0.65, moves with a script: see [From `units` to `quantities`](./units.md).

## Labels and rulers: make, calculate, name, read

There are four steps, and the example above has them all.

1. **Make** a quantity: a number times a unit, `90.0 * (KILOMETER / HOUR)`. The parentheses are needed: `90.0 * KILOMETER` alone is a quantity already, and a quantity takes no further unit.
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

## Places and distances: temperatures

20 °C is a place on a scale, and "10 degrees warmer" is a distance. They are two kinds, `Temperature` and `TemperatureDifference`. The difference of two temperatures is a distance, a temperature plus a distance is a temperature, and the sum of two temperatures does not compile. Each has its own units: `KELVIN`, `CELSIUS` and `FAHRENHEIT` for a place, `KELVINS`, `CELSIUS_DEGREES` and `FAHRENHEIT_DEGREES` for a distance.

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

A `Temperature` does not go into a product. With `20.0 * CELSIUS` the heat above would be 1227 kJ, the heat from absolute zero to 20 °C, and the compiler refuses it: "a temperature on a scale: use `.absolute()` for kelvin above zero, or `CELSIUS_DEGREES` for a difference". The gas law, radiation and efficiencies do count from absolute zero, and say so:

```rust
use symplex::quantities::{unit::*, *};

fn main() {
    let (cold, hot) = (20.0 * CELSIUS, 100.0 * CELSIUS);

    // The gas law: one mole in 24 litres.
    let gas = 1.0 * MOLE * (1.0 * MOLAR_GAS_CONSTANT) * cold.absolute();
    let p = Pressure::of(gas / (24.0 * LITER));
    assert_eq!(format!("{:.4}", p.in_unit(BAR)), "1.0156");

    // Carnot's efficiency.
    let best = 1.0 - cold.absolute() / hot.absolute();
    assert_eq!(format!("{:.1}", best.in_unit(PERCENT)), "21.4");

    // Radiation: σ·T⁴.
    let sigma = 5.670374419e-8 * (WATT / (SQUARE_METER * KELVIN.pow::<4>()));
    let glow = HeatFlux::of(sigma * hot.absolute().pow::<4>());
    assert_eq!(format!("{glow:.0}"), "1099 W/m²");
}
```

`absolute()` gives a `ThermodynamicTemperature`, which multiplies and divides like any other quantity. It cannot be read in °C, where 20 °C would come out as 293.15; `Temperature::above_zero(…)` is the way back to the scale, also for the result of a formula.

`AbsolutePressure` and `Pressure` are the same pair: a pressure above the vacuum, and a difference. Both are read in bar, `p.in_unit(BAR)`.

## Twins: hertz and radians per second

One turn per second is 1 Hz and 2π rad/s, and both are 1/s. The compiler cannot know which one a quotient means, so `of` does not compile here, and you say what was counted, `radians` or `cycles`:

```rust
use symplex::quantities::{unit::*, *};

fn main() {
    let wheel = AngularVelocity::radians(10.0 * METER / (1.0 * SECOND) / (2.0 * METER));
    assert_eq!(wheel.to_string(), "5 rad/s");
    let mains = Frequency::cycles(50.0 / (1.0 * SECOND));
    assert_eq!(mains.to_angular_velocity().in_unit(RPM), 3000.0);
}
```

A product forgets which of the two was counted. These lines compile and are wrong by 2π; the right one stands beside each:

| wrong | right |
|---|---|
| `Frequency::cycles(3000.0 * (REVOLUTION / MINUTE))`, 314 Hz: a revolution is the angle 2π | `(3000.0 * RPM).to_frequency()`, 50 Hz |
| `(f * t).sin()` | `(f.to_angular_velocity() * t).sin()` |
| `Power::of(f * torque)` | `Power::of(f.to_angular_velocity() * torque)` |
| `Velocity::of(f * radius)` | `Velocity::of(f.to_angular_velocity() * radius)` |

## Exact or fast: formulas

All quantities so far were fast: `Force<f64>` holds a number. `Force` alone is exact and holds a formula: exact numbers, symbols, derivatives, integrals, equations. The rules are the same.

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
    assert_eq!(v.solve(&kinetic.equation(&potential))?.len(), 2);    // up and down

    // A formula becomes a fast function that takes and returns quantities.
    let speed = Velocity::of((2 * (&g * &h)).sqrt()).compile((&g, &h))?;
    let v = speed.call((1.0 * STANDARD_GRAVITY, 20.0 * METER));
    assert_eq!(format!("{v:.3}"), "19.806 m/s");
    Ok(())
}
```

`quantities!` declares symbols, each with its kind; assumptions stand in brackets, `m: Mass [Positive]`. It can fail and passes the error on with `?`, so the function returns a `Result`. `Mass::symbol(&ctx, "m")?` declares one. A formula is not `Copy`: `&m * &v` leaves `m` and `v` for the next line.

### Formulas as in a book

`dim!` writes the same operators in the notation of mathematics, with the name of the result in front. It has no rules of its own: what the operators refuse, it refuses.

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity, g: Acceleration, h: Length);
    let e = dim!(ctx, Energy: 1/2 * m * v^2 + m * g * h);
    assert_eq!(e.to_string(), "g*h*m + 1/2*m*v^2 [J]");

    let pi = Ratio::from_si(ctx.pi());    // no name is reserved
    let period = dim!(ctx, Time: 2 * pi * sqrt(h / g));
    let here = period
        .subs(&h, &(ctx.int(1) * METER))
        .subs(&g, &(ctx.int(1) * STANDARD_GRAVITY));
    assert_eq!(here.show(SECOND, 4)?, "2.006 s");

    // Without a context: `f64`.
    let (m, v) = (2.0 * KILOGRAM, 3.0 * (METER / SECOND));
    assert_eq!(dim!(Energy: 1/2 * m * v^2), 9.0 * JOULE);
    Ok(())
}
```

It is worth most for exact formulas, because `1/2` is a half there. In Rust `1 / 2` is 0, and `1 / 2 * &m` compiles. A name in `dim!` is one word, and a unit or a constant of nature is bound first: `let c = SPEED_OF_LIGHT.constant(&ctx);`.

### Other forms, and numbers

What an expression can do, a quantity can do under the same name, and the result has the right dimension: `diff`, `integrate`, `try_integrate_definite`, `try_limit`, `try_series`, `subs`, `simplify`. Every other form is reached through one method, `rewrite`, and `eval_f64` makes a fast quantity of a finished formula:

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; a: Acceleration, t: Time, v0: Velocity);
    let v = Velocity::of(&v0 + &a * &t);
    let way = Length::of(v.integrate(&t)).rewrite(|e| e.expand());
    let way = way
        .subs(&a, &(ctx.int(2) * (METER / SECOND.pow::<2>())))
        .subs(&v0, &Velocity::zero(&ctx))
        .subs(&t, &(ctx.int(3) * SECOND));
    assert_eq!(way.eval_f64()?, 9.0 * METER);
    Ok(())
}
```

A constant of nature is a number, `ctx.int(1) * SPEED_OF_LIGHT`, or a name with that value, `SPEED_OF_LIGHT.constant(&ctx)`: then a rest energy prints as `m*c^2 [J]`.

### Several at once

Equations between quantities are solved for quantities. Two unknowns stand in a tuple, and so do the arguments and the results of a compiled function:

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m1: Mass [Positive], m2: Mass [Positive], g: Acceleration);
    quantities!(ctx; a: Acceleration, rope: Force);

    // Two masses on a rope over a pulley.
    let equations = [
        dim!(ctx, Force: m1 * a).equation(&dim!(ctx, Force: m1 * g - rope)),
        dim!(ctx, Force: m2 * a).equation(&dim!(ctx, Force: rope - m2 * g)),
    ];
    let (a, rope) = solve_system(&equations, (&a, &rope))?.unique()?;

    let f = compile((&a, &rope), (&m1, &m2, &g))?;
    let (a, rope) = f.call((3.0 * KILOGRAM, 2.0 * KILOGRAM, 1.0 * STANDARD_GRAVITY));
    assert_eq!(format!("{a:.3}"), "1.961 m/s²");
    assert_eq!(format!("{rope:.2}"), "23.54 N");
    Ok(())
}
```

An unknown function of time is solved for as well:

```rust
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass [Positive], k: Stiffness [Positive], x0: Length);
    let x = Length::function(&ctx, "x", &t)?;

    // A mass on a spring, let go at x0.
    let newton = (&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    let (start, rest) = (Time::zero(&ctx), Velocity::zero(&ctx));
    let conditions = [Initial::value(&start, &x0), Initial::slope(&start, &rest)];
    let motion = x.solve_ode(&newton, &t, &conditions)?;
    assert_eq!(motion.to_string(), "x0*cos(t*sqrt(k)/sqrt(m)) [m]");
    Ok(())
}
```

Say `[Positive]` for masses and stiffnesses. Without it the spring moves in `exp(±t*sqrt(-k/m))`, which is right for every sign and has no cosine. `v.solve(&equation)?` solves for one unknown, and `v.root_near(&equation, guess)?` gives a number near a guess.

### Vectors and matrices

A `Vector3` has three components of one kind, fast or exact. Two vectors have two products, `dot` and `cross`, and `a * b` does not compile:

```rust
use symplex::quantities::{unit::*, *};

fn main() {
    let (arm, load) = ([3.0, 4.0, 0.0] * METER, [0.0, -2.0, 0.0] * KILONEWTON);
    let torque = Vector3::<Torque<f64>>::of(arm.cross(&load));
    assert_eq!(torque.to_string(), "(0, 0, -6000) N·m");
    assert_eq!(Energy::of(load.dot(&arm)), -8.0 * KILOJOULE);
}
```

A stiffness matrix has N/m, N and N·m in it, and a Jacobian metres beside pure numbers. A `QuantityMatrix` has a dimension for each row and each column; it is made of exact quantities, is checked when the program runs, and names the place of an entry with a wrong unit.

### Functions for other programs

A formula can be written as a function in C or Rust, for a program that does not have symplex. The kinds say what crosses its border:

```rust
use symplex::codegen::{CodegenOptions, UnitAnnotation};
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let force = Force::of(&m * &a);

    let c = force.to_c_fn("force", (&m, &a))?;
    assert!(c.contains("double force(double m /* kg */, double a /* m/s^2 */) /* N */ {"));

    // For a chip: `f32`, `no_std`, and the types of the crate `uom`.
    let chip = CodegenOptions::embedded_f32().with_units(UnitAnnotation::Uom);
    let rust = force.to_rust_fn_with_options("force", (&m, &a), &chip)?;
    assert!(rust.contains("m: ::uom::si::f32::Mass"));
    Ok(())
}
```

The numbers that cross are in SI units; `QuantityFn` writes several formulas as one function, and `QuantityFn::with_unit` takes km/h or °C instead. In `f32` a constant that does not fit is an error that names it, but an intermediate result that depends on the arguments can still become ∞ or 0. More on generated code: [Code Generation](./code-generation.md).

### One name, one kind

The context remembers what a symbol measures. A `T` that was declared as a time cannot become a temperature:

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

It remembers the kind as well. An energy `E` and a torque `E` cannot be one symbol, and neither can an `f` in hertz and an `f` in radians per second: the second declaration is an error, so give such pairs two names. A name that was declared with a dimension alone, `ctx.declare_dimension("E", …)`, goes with each kind of that dimension.

## What the compiler says first

- `expected Quantity<Velocity, f64>, found Quantity<_, f64>`: a product has no name yet, and a parameter or a field wants one. Write `Velocity::of(…)`.
- `write the units in parentheses`: `40.0 * (NEWTON * METER)` and `90.0 * (KILOMETER / HOUR)`. A constant as a factor is a quantity, `1.0 * STANDARD_GRAVITY`.
- `expected Quantity<_, f64>, found floating-point number` in `length > 0.0`: write `length > Length::ZERO`, and for a ratio `(a / b).number() > 0.5`.
- In a formula, `2 * ctx.pi() * &q` does not compile: write `q.scaled(&(2 * ctx.pi()))`.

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

## Quantities from text

What arrives while the program runs is checked then, by the same rules. A text is read with `parse`, and the kind that is asked for is checked:

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let v: Velocity<f64> = "90 km/h".parse()?;
    assert_eq!(v.to_string(), "25 m/s");
    let refused = "9.81 m/s^2".parse::<Velocity<f64>>().unwrap_err();
    assert!(refused.to_string().contains("is an Acceleration (m/s²), expected a Velocity (m/s)"));

    // The kind is not known either: an `AnyQuantity`.
    let (mass, g): (AnyQuantity, AnyQuantity) = ("80 kg".parse()?, "9.81 m/s^2".parse()?);
    let weight = mass.try_mul(&g)?;
    assert_eq!(weight.show("lbf", 4)?, "176.4 lbf");
    let weight: Force<f64> = weight.try_into()?;    // into the types, checked once
    assert_eq!(format!("{weight:.1}"), "784.8 N");

    // What a doubtful name means in your data.
    assert!("3 ton".parse::<Mass<f64>>().is_err());
    let names = UnitNames::standard().with("ton", SHORT_TON);
    assert_eq!(names.quantity("3 ton")?.show("kg", 6)?, "2721.55 kg");
    Ok(())
}
```

An `AnyQuantity` has no operators, because each of them can fail: `a.try_mul(&b)?` stands for `a * b`. Doubtful names (`ton`, `cal`, `gal`), decimal commas and quantities of another kind are errors that say what to write. `Velocity::parse_in(&ctx, "9.81 m/s")` reads exactly, as 981/100.

This layer, with files and formulas below, is experimental: it may still change after 1.0.

## Files and tables

With serde a fast quantity is read from a settings file as a person writes it, `"5 min"`, or as a map with a value and a unit. A `Table` takes the rows of a CSV file, and its headers name the units:

```rust
use symplex::quantities::{unit::*, *};

#[derive(serde::Deserialize)]
struct Settings {
    timeout: Time<f64>,
    speed: Velocity<f64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = r#"{"timeout": "5 min", "speed": {"value": 90, "unit": "km/h"}}"#;
    let settings: Settings = serde_json::from_str(file)?;
    assert_eq!(settings.timeout, 300.0 * SECOND);
    assert_eq!(settings.speed.to_string(), "25 m/s");

    let csv = "runner,distance [km],time [min]\nAda,10,42.5\nBen,5,20\n";
    let table = Table::from_rows(csv.lines().map(|line| line.split(',')))?;
    let distance = table.column::<kind::Length>("distance")?;
    assert_eq!(distance.iter().sum::<Length<f64>>(), 15.0 * KILOMETER);
    Ok(())
}
```

A quantity is written in SI units, `{"value":300.0,"unit":"s"}`, or as a text with `#[serde(with = "symplex::quantities::as_text")]`. NaN and the infinities are not written into a text format: that is an error. A value that can be missing is an `Option<Length<f64>>`.

## Lines and plots

`fit_line` puts a straight line through two columns, and its slope has the unit that it must have. `plot_svg` draws columns with their units on the axes, and `sample` makes such columns of a formula:

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let x = Column::<kind::Length>::parse("extension [mm]", ["0", "10", "20", "30"])?;
    let f = Column::<kind::Force>::parse("force [N]", ["0.1", "2.1", "3.9", "6.1"])?;
    let fit = fit_line(&x, &f)?;
    let k = Stiffness::of(fit.slope());
    assert_eq!(format!("{:.0} ± {:.0}", k, Stiffness::of(fit.slope_error())), "198 N/m ± 5 N/m");

    let svg = plot_svg(&x, &[&f, &fit.fitted(&x)])?;    // the points and the line
    assert!(svg.contains("extension [mm]"));
    Ok(())
}
```

`plot_text` draws in a terminal, `plot_tikz` for LaTeX. A line over a temperature has no `intercept`, because each scale has its zero at another place: ask for `fit.at(0.0 * CELSIUS)`.

## Checking formulas

A formula from a paper is a text, and its symbols have dimensions. `check_formulas` says for each formula whether both sides agree, and if not, which term is wrong:

```rust
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity, g: Acceleration, h: Length, E: Energy);
    let answers = check_formulas(&ctx, &["E = m*g*h + ½·m·v²", "E = m*g*h + v^2/2"]);
    assert!(answers[0].is_ok());
    let wrong = answers[1].as_ref().unwrap_err().to_string();
    assert!(wrong.contains("the term 1/2*v^2 is a quantity in m²/s²"));

    // A parsed formula becomes a quantity, with a check.
    let height = Length::try_from_ex(&ctx.parse("v^2/(2*g)")?)?;
    assert_eq!(height.kind_name(), Some("Length"));
    Ok(())
}
```

A name that was declared with a dimension is that symbol in a text: `E` is the energy here, and Euler's number where nothing is declared. A symbol without a dimension is an error, never a pure number. `dimension_of`, `find_exponents` and `dimensionless_groups` answer the related questions. The check sees dimensions only: a wrong factor 2 or a wrong sign passes.

## What it does not do

- Radians count as a pure number, so Planck's constant times an angular velocity passes as an energy, although it is too large by 2π.
- `x * METER` takes any expression `x` for a number, and `Length::from_si(x)` for a length; what is inside is checked by `Length::try_from_ex(&x)` only.
- Decibels, pH and measurement uncertainties are not covered.

The documentation of the module `symplex::quantities` has the full list, the tables of kinds and units, and the rules for printing.
