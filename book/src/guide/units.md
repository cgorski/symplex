# From `units` to `quantities`

Up to 0.64 symplex had two modules for physical quantities. The older one, `symplex::units`, is gone since 0.65, and [`symplex::quantities`](./quantities.md) is the one that stays. This page is for programs that used the older one: a script does most of the work, and the rest is on this page.

Such a program gets one error for each `use` (two for a list with a path in it), and no others until that is repaired:

```text
error[E0432]: unresolved import `symplex::units`
 --> src/main.rs:2:14
  |
2 | use symplex::units::*;
  |              ^^^^^ could not find `units` in `symplex`
```

## The script

[`units_to_quantities.py`](https://github.com/cgorski/symplex/blob/main/scripts/units_to_quantities.py) needs Python 3 and [`units_map.tsv`](https://github.com/cgorski/symplex/blob/main/scripts/units_map.tsv) beside it, nothing else. Commit first, then:

```sh
python3 units_to_quantities.py src examples            # shows what it would do
python3 units_to_quantities.py src examples --apply    # writes the files
cargo fmt
cargo check --all-targets
```

Give it all directories of the program at once, `tests` and `benches` too: it reads which functions return a quantity, and tells you where another file uses them. It reports three things:

- **Rewritten** lines mean what they meant.
- **LOOK**: the line compiles, and you should read it. Either it is rewritten and can be said better, or the script did not find the type of a value, and *if that value is a quantity, the line gives something else now*. Nearly always this is `x.eval_f64()`. It was an `f64` and is a quantity now, which prints its unit, `1005.3 W`, and goes into JSON with it. Where you want the number, write `x.si().eval_f64()`.
- **LEFT**: the line is not rewritten, with the reason. Most of these do not compile. The script does not guess.

The numbers that the examples of symplex print were the same before and after.

## Before and after

**Symbols, a product, a value.** A symbol can be refused now, because one name is one kind of quantity; so `symbol` returns a `Result`. A value is put in with its unit.

```rust,ignore
use symplex::units::*;                                    // 0.64

let m = Mass::symbol(&ctx, "m");
let a = Acceleration::symbol(&ctx, "a");
let f = dim!(ctx, Force: m * a);
let f = f.subs(&m, &ctx.int(10)).eval();
```

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};                    // 0.65

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let f = dim!(ctx, Force: m * a);                      // or Force::of(&m * &a)
    let f = f.subs(&m, &(ctx.int(10) * KILOGRAM));
    assert_eq!(f.to_string(), "10*a [N]");
    Ok(())
}
```

**Units.** Each of the 120 constructors is a number times a unit now, and there is a way back.

```rust,ignore
let d = Length::miles(&ctx.int(26));                      // 0.64
let km = d.eval_f64()? / 1000.0;
let v = Velocity::kilometers_per_hour(&ctx.int(90));
```

```rust
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};                    // 0.65

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let d = ctx.int(26) * MILE;
    assert_eq!(d.show(KILOMETER, 5)?, "41.843 km");
    let v = Velocity::of(ctx.int(90) * (KILOMETER / HOUR));
    assert_eq!(v.to_string(), "25 [m/s]");

    // New: without a context, in `f64`.
    let d = 26.0 * MILE;
    assert_eq!(format!("{:.3}", d.in_unit(KILOMETER)), "41.843");
    Ok(())
}
```

**Calculus.** `diff` and `integrate` work out the dimension for every pair, and `of` names the result; the tables behind `diff_wrt` and `integrate_wrt` had 24 and 17 pairs.

```rust,ignore
syms!(ctx; g, t);                                         // 0.64
let t_var = Time::symbol(&ctx, "t");
let x = Length::from_ex(expr!(ctx, 1/2 * g * t^2));
let v: Velocity = x.diff_wrt(&t_var);
```

```rust
use symplex::prelude::*;
use symplex::quantities::*;                               // 0.65

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; g: Acceleration, t: Time);
    let x = dim!(ctx, Length: 1/2 * g * t^2);             // checked; `from_ex` was not
    let v = Velocity::of(x.diff(&t));
    assert_eq!(v.to_string(), "g*t [m/s]");
    Ok(())
}
```

**Checking an expression.** The dimensions stand with the symbols, not in a `DimMap`, and the message quotes the terms.

```rust,ignore
let dims = DimMap::new()                                  // 0.64
    .with("m", ConstDim::MASS)
    .with("v", ConstDim::VELOCITY);
let d = infer_dimension(&e, &dims)?;
let energy = Energy::checked_from_ex(&e, &dims)?;
```

```rust
use symplex::prelude::*;
use symplex::quantities::*;                               // 0.65

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    ctx.declare_dimension("m", Mass::dimension())?;       // or quantities!
    ctx.declare_dimension("v", Velocity::dimension())?;
    let e = ctx.parse("m*v^2/2")?;
    assert_eq!(dimension_of(&e)?, Energy::dimension());
    let energy = Energy::try_from_ex(&e)?;
    assert_eq!(energy.to_string(), "1/2*m*v^2 [J]");
    Ok(())
}
```

## What is stricter

These lines compiled before and do not now, or are an error when they run. Each could hide a wrong number.

- **One name is one quantity.** In one context a `T` that was declared as a time cannot become a temperature. Before, the two were silently one symbol: `Length::symbol(&ctx, "x")` over `Time::symbol(&ctx, "x")` was `1 [m/s]`.
- **A temperature does not go into a product.** 20 °C as a place on a scale and 20 degrees as a difference are [two kinds](./quantities.md#places-and-distances-temperatures). Write `t.absolute()` where kelvin above zero are meant, as in `k_B·T`.
- **1/s is a choice.** `dim!(ctx, AngularVelocity: 1 / t)` does not compile: say `AngularVelocity::radians(…)` or `Frequency::cycles(…)`. They [differ by 2π](./quantities.md#twins-hertz-and-radians-per-second).
- **`subs` wants a quantity.** `subs(&m, &ctx.int(3))` put a number of SI units in, whatever `m` was.
- **Dimensions count in half steps.** `sqrt(length)` is allowed now, and a third root of a volume is refused by the types. The types go up to the twelfth power, `dimension_of` up to the 63rd. Pure numbers have every power.
- **`equals` answers with a [`Truth`](https://docs.rs/symplex/latest/symplex/enum.Truth.html)**: true, false or unknown. `is_true()` counts "unknown" as no.

Some texts read differently. `eval_f64`, `diff`, `integrate` and `to_latex` carry the unit now, and so does a product without a name (the old `Qty`): `6*x` is `6*x [N]`. The script writes `.si()` before them wherever it knows the type, and then the text stays as it was. A pure number has no `[1]`, `{:?}` prints what `{}` prints, an angular momentum is in `J·s`, a damping in `kg/s`, and two constants have longer names, `h_P` and `G_N`, so that they are not taken for a height and a conductance.

## The map

| `symplex::units` | `symplex::quantities` |
|---|---|
| `Length`, `Force`, … | the same names; `Dimensionless` is `Ratio` |
| `Length::kilometers(&e)`, … | `e * KILOMETER`, … |
| `Velocity::kilometers_per_hour(&e)` | `Velocity::of(e * (KILOMETER / HOUR))` |
| `Frequency::rpm(&e)` | `(e * RPM).to_frequency()` |
| `Temperature::from_celsius(&e)` | `e * CELSIUS` |
| `T::symbol(&ctx, "x")` | `T::symbol(&ctx, "x")?`, or `quantities!(ctx; x: T)` for several |
| `T::constant(&ctx, 5)`, `T::rational(&ctx, 1, 2)` | with a unit, `ctx.int(5) * METER`, `ctx.rational(1, 2) * METER` |
| `T::from_ex(e)`, `assume_dimension(e)` | `T::try_from_ex(&e)?`, which checks; `T::from_si(e)` takes it on trust |
| `T::checked_from_ex(e, &dims)` | `T::try_from_ex(&e)?` |
| `q.inner()`, `q.into_inner()` | `q.si()`, `q.si().clone()` |
| `q.eval_f64()`, `q.eval_decimal(n)` | `q.eval_f64()?`, a `T<f64>`; `q.show(UNIT, n)?`, a text; `q.si().eval_f64()?` and `q.si().eval_decimal(n)?` for the bare number, as before |
| `q.expand()`, `q.factor(&x)`, `q.eval()`, … | `q.rewrite(\|e\| e.expand())`, …; `q.simplify()` stays |
| `q.free_symbols()`, `q.contains(&x)`, … | `q.si().free_symbols()`, … |
| `q.is_zero()`, a `bool` | `q.si().is_zero() == Some(true)`; `None` is "not known" |
| `q.to_latex()` | the same, with the unit; `q.si().to_latex()` without |
| `q.diff_wrt(&t)`, `diff_qty(&q, &t)` | `Velocity::of(q.diff(&t))` |
| `q.integrate_wrt(&t)`, `integrate_qty(&q, &t)` | `Length::of(q.integrate(&t))`; `try_integrate_definite` between two bounds |
| `Qty<D>`, `q.as_qty()` | a product without a name, `Times<A, B>`, `Per<A, B>`; `q.unnamed()` |
| `Torque::from(energy)`, `Torque::from_energy(e)` | `Torque::of(energy.unnamed())` |
| `AngularVelocity::from(f)`, `Frequency::from(w)` | `f.to_angular_velocity()`, `w.to_frequency()` |
| `constants::speed_of_light(&ctx)`, … | `SPEED_OF_LIGHT.constant(&ctx)`, which prints `c`; `ctx.int(1) * SPEED_OF_LIGHT`, the number |
| `DimMap`, `infer_dimension`, `check_dimensions` | `ctx.declare_dimension(name, dimension)?`, `dimension_of(&e)?`, [`check_formulas`](./quantities.md#checking-formulas) |
| `ConstDim::FORCE`, `ForceDim` | `Force::dimension()`, a `DimValue` with `checked_mul`, `checked_div`, `checked_pow` |
| `D: DimName`, `T::dim_name_str()` | `K: QuantityKind`, `q.kind_name()`, `<kind::Force as QuantityKind>::NAME` |
| `q.dim_symbol()`, `T::dim_symbol_str()` | the unit is a part of the text of `q`; `T::dimension()` prints base units, `kg·m/s²` |
| `CodegenOptions::with_uom()`, `.param_unit("V", "ElectricPotential")`, `.return_unit_type("Torque")` | `.with_units(UnitAnnotation::Uom)`, `.param_unit("V", VOLT)`, `.return_unit((NEWTON * METER).named::<kind::Torque>())`; or [`q.to_rust_fn(…)`](./quantities.md#functions-for-other-programs), which knows the units |
| `conv_factors::derived::MILE` | `MILE.factor(&ctx)`, `MILE.factor_f64()` |
| `assert_dim!(e, Force)` | `let _: &Force = &e;` |
| `const_assert_dim!(…)` | a unit in a `const`: `const _: Unit<kind::Force> = KILOGRAM.times(METER).per(SECOND.pow::<2>()).named();` |

The examples `units_physics`, `units_electrical`, `units_engineering`, `units_kinematics` and `units_lagrangian` are whole programs that were moved this way.
