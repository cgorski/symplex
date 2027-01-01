# Code Generation

Once you have a symbolic result — a Jacobian, a controller, a filter — you want to run it fast. symplex offers three routes:

| Route | Method | When |
|-------|--------|------|
| Compiled closure | `compile(&["x", …]) -> Result<CompiledFn>` | Evaluate now, in this process; no source code |
| Rust source | `to_rust_fn(name, &args) -> Result<String>` | `build.rs` pipelines, `no_std` firmware |
| C99 source | `to_c_fn(name, &args) -> Result<String>` | C/C++ projects, other toolchains |

All three run constant folding and common subexpression elimination first, and all three return `Err(SymplexError::FreeSymbol)` for a symbol not in the parameter list and `Err(NotImplemented)` for a node with no numerical meaning (an unevaluated `Integral`, a set, `I`).

## Compiled closures

`CompiledFn` is `Clone + Send + Sync`, callable directly (`f(&[1.0, 2.0])`), and has `arity()` and `try_call()` (arity-checked). `compile_many` compiles several expressions into one `CompiledFnVec` with a shared CSE pass — the right tool for gradients and Jacobians. Every node with an `f64` runtime routine is supported: the elementary functions, Γ, lnΓ, ψ, erf/erfc/erfi and their inverses, the exponential and trigonometric integrals `Si`/`Ci`/`Ei`/`li`/`Shi`/`Chi`, the Fresnel integrals, the complete elliptic integrals `elliptic_k`/`elliptic_e`, Lambert W, Beta, factorials, Bessel J/Y/I/K and the Legendre, Chebyshev, Hermite and Laguerre polynomials (the order or degree a literal integer), `fibonacci`, `lucas`, `harmonic`, `min`/`max`/`floor`/`sign`/`heaviside`/`atan2`, `DiracDelta` (0 off the origin, NaN at it), and piecewise with boolean conditions.  A function without such a routine is refused with `Err(NotImplemented)`: the Airy functions, `zeta`, `polygamma`, `expint`, `polylog`, `bernoulli`, and, unless literal parameters let `eval` expand them first, the incomplete gamma and beta functions and the Gegenbauer, Jacobi and associated Legendre / Laguerre polynomials.  The compiled value is `eval_f64`'s value, or NaN where that value is not real.  Which back end evaluates which function is one table (the `rt` facet of the function list), so `compile`, `to_rust_fn` and `to_c_fn` agree: the emitted Rust and C (with `cc -O2`) return the compiled closure's values bit for bit, and a function a back end cannot evaluate is refused with a message naming where it is available (for Python, the `scipy.special` routine).

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y, z);
    let f = &x.gamma() * &(&x.powi(2) + &y).erf() + &x.lambertw();

    let cf = f.compile(&["x", "y"]).unwrap();
    println!("{} {}", cf.arity(), cf(&[2.0, 1.0]));                 // 2 1.8526…
    assert!(cf.try_call(&[1.0]).is_err());                          // wrong arity
    assert!(matches!((&x + &z).compile(&["x"]), Err(SymplexError::FreeSymbol { .. })));

    let g = &x.sin().powi(2) + &(&x * 2 + &y).exp() * 3;
    let grad = Ex::compile_many(&[&g.diff(&x), &g.diff(&y)], &["x", "y"]).unwrap();
    println!("{:?}", grad.call_vec(&[0.5, 0.25]));                  // [21.78…, 10.47…]
}
```

## Rust source

`to_rust_fn` emits a `pub fn name(args: f64…) -> f64` with `mul_add` for `a*b + c`, `powi` for integer powers, `/` for quotients, and `let tN = …;` temporaries from CSE. The arguments and the function keep the names you give them; a name that the language does not take (`fn` in Rust, `double` in C, `a b`) is an error. Special functions call into an embedded `mod symplex_rt { … }` runtime that contains only the helpers the expression uses.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let g = &x.sin().powi(2) + &(&x * 2 + &y).exp() * 3;
    println!("{}", g.to_rust_fn("g", &["x", "y"]).unwrap());
    // #[must_use]
    // pub fn g(x: f64, y: f64) -> f64 {
    //     3_f64.mul_add(2_f64.mul_add(x, y).exp(), x.sin().powi(2))
    // }

    let f = &x.gamma() + &x.lambertw();
    let code = f.to_rust_fn("f", &["x"]).unwrap();
    assert!(code.starts_with("#[allow(dead_code, clippy::all)]\nmod symplex_rt {"));
    assert!(code.contains("symplex_rt::gamma(x)"));
}
```

### `CodegenOptions`

`to_rust_fn_with_options(name, &args, &opts)` takes a `CodegenOptions`:

| Field | Default | Effect |
|-------|---------|--------|
| `precision` | `F64` | `F32` emits `f32` and `f`-suffixed literals |
| `math_backend` | `Std` | `Libm` → `libm::sin(x)`; `CfgGated` → `math::sin(x)` with a cfg-gated `mod math` that picks `std` or `libm` (for `no_std`) |
| `inline` / `must_use` | `false` / `true` | attributes on the function |
| `cse` | `true` | common subexpression elimination |
| `use_mul_add` | `true` | fuse `a*b + c` into `mul_add`/`fma` (one rounding instead of two; disable for bit-exact unfused arithmetic); a sum that subtracts one product from another (`a*d - b*c`) is never fused, so that equal products leave 0 (C: clang is told so in the text; for `gcc` on a processor with fused multiply-add add `-ffp-contract=off`) |
| `checked_domain` | `false` | `debug_assert!` domain checks (`ln(x)` needs `x > 0`, `sqrt` needs `x ≥ 0`, `lambertw` needs `x ≥ −1/e`) |
| `emit_runtime` | `true` | emit the `mod symplex_rt` preamble when needed |
| `unit_annotation` | `Comments` | how the units of arguments and results are written, where they are known: `Comments`, `Symplex`, `Uom`, `None`; see [Functions for other programs](./quantities.md#functions-for-other-programs) |
| `param_units`, `return_unit` | none | the units of a bare expression or a matrix: `.param_unit("V", VOLT).return_unit(WATT)` |

Presets: `CodegenOptions::no_std()` (cfg-gated + `#[inline]`), `CodegenOptions::embedded_f32()`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let h = &x.ln() + &x.sqrt();
    let checked = CodegenOptions { checked_domain: true, ..Default::default() };
    println!("{}", h.to_rust_fn_with_options("h", &["x"], &checked).unwrap());
    // { debug_assert!(x >= 0.0_f64, "sqrt: argument {} outside domain", x); x.sqrt() } + …
    println!("{}", h.to_rust_fn_with_options("h_nostd", &["x"], &CodegenOptions::no_std()).unwrap());
    // #[cfg(feature = "std")] mod math { … }  #[cfg(not(feature = "std"))] mod math { … }
    // #[inline] #[must_use] pub fn h_nostd(x: f64) -> f64 { math::sqrt(x) + math::ln(x) }
}
```

### Many functions in one file

Each `to_rust_fn` call embeds its own runtime. When you concatenate many functions into one file, set `emit_runtime: false` and paste `CodegenOptions::runtime_module()` (the complete `mod symplex_rt` for that backend) once at the top. `symplex-build` does this for you.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let shared = CodegenOptions { emit_runtime: false, ..Default::default() };
    let mut file = CodegenOptions::default().runtime_module();
    file.push('\n');
    file.push_str(&x.gamma().to_rust_fn_with_options("g", &["x"], &shared).unwrap());
    file.push('\n');
    file.push_str(&x.lambertw().to_rust_fn_with_options("w", &["x"], &shared).unwrap());
    assert_eq!(file.matches("mod symplex_rt {").count(), 1);
    println!("{} lines", file.lines().count());
}
```

## C99 source

`to_c_fn` emits `#include <math.h>`, the `static inline symplex_*` helpers the expression needs (Lambert W, digamma, Bessel functions, orthogonal polynomials, integer sequences — everything `<math.h>` lacks), then the function with `const double tN = …;` temporaries. `tgamma`, `lgamma`, `erf`, `erfc`, `fma`, `expm1`, `log1p` are used directly; integer powers `|n| ≤ 4` become repeated multiplication; piecewise expressions become ternary chains ending in `NAN`.

`to_c_fn_with_options` honours `precision` (`float` + `sinf`/`expf`/`fmaf`), `cse`, `inline` (`static inline`), `use_mul_add` (`fma`), `checked_domain` (`assert(...)` with `#include <assert.h>`), and `emit_runtime` (pair with `CodegenOptions::c_runtime()` for a shared translation unit).

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let g = &x.sin().powi(2) + &(&x * 2 + &y).exp() * 3 + &x.powi(3) * &y;
    println!("{}", g.to_c_fn("g", &["x", "y"]).unwrap());
    // /* Generated by symplex. */
    // #include <math.h>
    //
    // double g(double x, double y) {
    //     return fma(y, (x * x * x), fma(3.0, exp(fma(2.0, x, y)), pow(sin(x), 2.0)));
    // }

    let opts = CodegenOptions { precision: Precision::F32, inline: true, checked_domain: true, ..Default::default() };
    println!("{}", (&x.ln() + &x.sqrt()).to_c_fn_with_options("h32", &["x"], &opts).unwrap());
    // static inline float h32(float x) {
    //     return (assert(x >= 0.0f), sqrtf(x)) + (assert(x > 0.0f), logf(x));
    // }

    let pw = Ex::piecewise(&[(&x.powi(2), &x.lt(&ctx.int(0))), (&x.sqrt(), &x.ge(&ctx.int(0)))]);
    println!("{}", pw.to_c_fn("pw", &["x"]).unwrap());
    // double pw(double x) { return (0.0 > x) ? (x * x) : ((x >= 0.0) ? sqrt(x) : NAN); }

    assert!(x.lambertw().to_c_fn("w0", &["x"]).unwrap().contains("static inline double symplex_lambert_w0(double x)"));
}
```

`cargo run --example c_codegen` generates C for a special-function expression, compiles it with `cc` if available, and prints the difference between the C program's values and the compiled Rust closure's.

## Matrices

`Matrix::to_rust_fn(name, &params)` returns a flat row-major `[f64; rows*cols]` with CSE shared across entries; `to_rust_fn_with_options` takes the same options. This is what `symplex-build` uses for Jacobians and forward-kinematics transforms.

## CSE

`cse()` returns `(bindings, rewritten)` for one expression, `Ex::cse_many(&[&a, &b])` shares temporaries across several. Bindings are ordered post-order (deterministic; a binding only refers to earlier bindings); trivially cheap nodes are extracted only when used three or more times, and boolean nodes never are.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let g = &x.sin().powi(2) + &(&x * 2 + &y).exp() * 3;
    let (bindings, exprs) = Ex::cse_many(&[&g.diff(&x), &g.diff(&y)]);
    for (name, value) in &bindings {
        println!("{name} = {value}");        // __cse_0 = exp(2*x + y)
    }
    println!("{:?}", exprs);
}
```

## Build-time generation and `no_std`

The [`symplex-build`](https://github.com/cgorski/symplex/tree/main/symplex-build) crate runs the CAS in `build.rs`: register scalar and matrix functions, choose `no_std`, `f32`, companion tests, and write everything to `$OUT_DIR`. Its cfg-gated `mod math` covers the elementary functions the Rust back end emits (`sin` … `atanh`, `powi`/`powf`, `atan2`, `min`/`max`, `expm1`, `log1p`, `log2`, `exp2`, `fma`, `sin_cos`).

## Other outputs

`to_latex()`, `pretty()`/`pretty_ascii()`, `to_json()`/`Context::from_json` (with the facts and dimensions declared about its symbols; the JSON of a certificate has them too), and plotting (`textplot`, `to_svg`, `to_tikz`, `plot_data`, `eval_table` — all `Result`). See `cargo run --example latex_output`.

Who saves an expression in a format of their own takes `to_tree()` (a `Result`: a formula of more than 10,000,000 nodes written out has none) and, beside it, `declarations()`: the tree has only the names of the symbols, and `Context::declare` puts what was said about them into the other context. How physical quantities are saved is in [Files and tables](./quantities.md#files-and-tables).

## More targets and interchange

### Python, NumPy and Julia

`to_python()` prints a Python 3 expression over the `math` module (SymPy: `pycode`); `to_numpy()` the vectorised `numpy.` form (SymPy: `NumPyPrinter`); `to_julia()` base Julia (SymPy: `julia_code`). The `*_fn(name, &args)` twins wrap the expression in a function definition with CSE temporaries `t0`, `t1`, … and report a symbol that is not a parameter as `Err(FreeSymbol)`. Numbers stay exact (`2`, `(1/2)`), integer powers are `x**2`/`x^2`, `x^(1/2)` is `math.sqrt(x)`, relations and connectives print as `x > 0 and 1 > x` / `numpy.logical_and(numpy.greater(x, 0), …)` / `x > 0 && 1 > x`, and piecewise as `(v if c else …)`, `numpy.select([…], […], default=numpy.nan)`, `(c ? v : …)`. Anything the target cannot express — Bessel functions, `digamma`, `LambertW`, unevaluated integrals, sets, `I`; for NumPy also `gamma`/`erf`/`factorial` (SciPy territory); for Julia `gamma`/`erf` (SpecialFunctions.jl) — is `Err(NotImplemented)`, never a silently wrong formula. The expression forms print every symbol by name; the caller supplies `import math` / `import numpy`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let g = &x.sin().powi(2) + &x.exp();
    assert_eq!(g.to_python().unwrap(), "math.sin(x)**2 + math.exp(x)");
    assert_eq!(g.to_numpy().unwrap(), "numpy.sin(x)**2 + numpy.exp(x)");
    assert_eq!(g.to_julia().unwrap(), "sin(x)^2 + exp(x)");

    let f = &x.sin().powi(2) + &x.sin() * &y;
    println!("{}", f.to_python_fn("f", &["x", "y"]).unwrap());
    // def f(x, y):
    //     t0 = math.sin(x)
    //     return t0**2 + t0*y

    let pw = Ex::piecewise(&[(&x.powi(2), &x.lt(&ctx.int(0))), (&x.sqrt(), &x.ge(&ctx.int(0)))]);
    assert_eq!(pw.to_python().unwrap(), "(x**2 if 0 > x else (math.sqrt(x) if x >= 0 else math.nan))");
    assert!(matches!(x.bessel_j(&ctx.int(0)).to_python(), Err(SymplexError::NotImplemented(_))));
}
```

### Presentation MathML

`to_mathml()` (on `Ex` and `BoolEx`; SymPy: `mathml(expr, printer='presentation')`) returns a `<math xmlns="http://www.w3.org/1998/Math/MathML">…</math>` element that browsers and MathJax render directly. Layout follows `to_latex`: `<mfrac>` for quotients and negative powers, `<msqrt>`/`<mroot>` for roots, `<msup>` for powers (`sin(x)^2` as `<msup><mi>sin</mi><mn>2</mn></msup>`), `<mi>sin</mi><mo>&#x2061;</mo>` (invisible apply) for function application, `<mo>&#x2062;</mo>` (invisible times) between factors, Greek symbol names as character references (`alpha` → `<mi>&#x3B1;</mi>`), `x_1` as `<msub>`, and explicit `<mo>(</mo>…<mo>)</mo>` wherever LaTeX would emit `\left(…\right)` — no `<mfenced>`. Every character reference is numeric, so the output is well-formed XML without a DTD. `RootOf` and `RootSum` are written as a call under their name, as in `to_latex`; `Series` and `DSolve` have no standard presentation and return `Err(NotImplemented)`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    assert_eq!(
        (&x.powi(2) + 1).to_mathml().unwrap(),
        "<math xmlns=\"http://www.w3.org/1998/Math/MathML\">\
         <mrow><msup><mi>x</mi><mn>2</mn></msup><mo>+</mo><mn>1</mn></mrow></math>"
    );
    println!("{}", (&x.sin() / 2 + &x.sqrt()).to_mathml().unwrap());
    println!("{}", x.gt(&ctx.int(0)).and(&x.lt(&ctx.int(1))).to_mathml().unwrap());
}
```

### `srepr` and DOT

`to_srepr()` (SymPy: `srepr`) is the unambiguous constructor form of the exact tree — `Add(Integer(1), Mul(Integer(2), Symbol('x')))`, `Pow(sin(Symbol('x')), Integer(2))`, `StrictGreaterThan(Symbol('x'), Integer(0))`, `Interval(a, b, false, true)` — derived from `to_tree()` (every node kind prints; of a formula too large to be written out only its size) and shows the arena's canonical child order rather than display order. `to_dot()` (SymPy: `dotprint`) is a Graphviz `digraph` with one node per tree position (labelled with the node kind, plus the value for atoms), one edge per child, and ids `n0`, `n1`, … assigned in pre-order, so the output is deterministic; render it with `dot -Tsvg`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    assert_eq!((2 * &x + 1).to_srepr(), "Add(Integer(1), Mul(Integer(2), Symbol('x')))");
    println!("{}", (2 * &x + 1).to_dot());
    // digraph {
    //     ordering=out;
    //     rankdir=TD;
    //     n0 [label="Add"];
    //     n1 [label="Integer(1)"];
    //     n2 [label="Mul"];
    //     n3 [label="Integer(2)"];
    //     n4 [label="Symbol('x')"];
    //     n0 -> n1;
    //     n0 -> n2;
    //     n2 -> n3;
    //     n2 -> n4;
    // }
}
```

### Names in quotes, and what is refused

A text means the same in every context. A symbol whose name reads as something else prints in quotes, `'i'`, `'sin'`, `'x y'`, and the parser reads `'any name'` as the symbol of that name:

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let i = ctx.symbol("i"); // an index, a current
    let e = i.powi(2) + 1;
    assert_eq!(e.to_string(), "'i'^2 + 1");
    assert_eq!(Context::new().parse("'i'^2 + 1").unwrap().to_string(), "'i'^2 + 1");
    assert_eq!(Context::new().parse("i^2 + 1").unwrap().to_string(), "0"); // the imaginary unit

    // Where names are asked for, take the name and not the text.
    let name = i.as_symbol().unwrap().name();
    assert_eq!(e.compile(&[name.as_str()]).unwrap().call(&[3.0]), 10.0);
}
```

In a context that has a symbol `i`, `e`, `E`, `I` or `pi`, the bare letter in a text is refused with both spellings; one that was declared with a dimension (`E` an energy) is that symbol.

The signs of print are read: `|x|`, `x²`, `√x`, `2·π·r`, `2πr`, `x ≤ 1` (in `parse_bool`), letters of every script, and so are SymPy's `Sum(f, (k, 1, n))`, `Integral(f, (x, a, b))`, `Piecewise((v, c), …)` and `Rational(1, 2)`. What has two readings is refused with what to write: `1 000`, `2 1/2`, `sin^-1(x)`, `sin x` in `parse`, `Li(x)`, `derivative of x^2`. `position()` of the error says where, in bytes; its kind is `ErrorKind::Syntax`.

### Parsing relations and implicit application

`Context::parse` already reads juxtaposition as multiplication (`2x`, `2 x`, `x y`, `2(x+1)`, `(x+1)(x-1)`, `2pi`) and is otherwise strict: no relations, and an identifier followed by `(` must be a known function. Two more entry points extend it without changing what `parse` accepts:

- `Context::parse_bool("x > 0 & x < 1") -> Result<BoolEx>` (SymPy: `sympify("x > 0")`) adds `<`, `<=`, `>`, `>=`, `==`, `!=`, the connectives `&`/`&&`/`and`, `|`/`||`/`or`, the prefix negation `~`/`!`/`not`, `True`/`False`, and SymPy's function forms `Eq(a, b)`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`, `And(…)`, `Or(…)`, `Not(a)`. Precedence is mathematical, loosest first: `or` < `and` < comparisons < `+ -` < `* /` < `^`; `not` applies to the following relation; comparisons do not chain (`0 < x < 1` is an error — write `0 < x & x < 1`). Note that Python's `sympify("x > 0 & x < 1")` fails because `&` binds tighter than `>` there. A numeric expression (`x + 1`) or a sort error (`(x > 0) + 1`, `x & y`) is `Err`.
- `Context::parse_implicit("2 sin x") -> Result<Ex>` (SymPy: `parse_expr(s, transformations=implicit_multiplication_application)`) additionally applies textbook function names without parentheses and treats an unknown `f(…)` as a product. The argument of `sin x` is the juxtaposed product that follows, up to the next `+`, `-`, comparison, closing parenthesis or function name: `2 sin x` is `2*sin(x)`, `sin 2x` is `sin(2*x)`, `sin x^2` is `sin(x^2)`, `sin x/2` is `sin(x/2)`, `sin x + 1` is `sin(x) + 1`, and `sin x cos y` is `sin(x)*cos(y)` (SymPy reads `sin(x*cos(y))`). Only the textbook names (trigonometric/hyperbolic and inverses, `exp`, `ln`/`log`, `sqrt`, `cbrt`, `abs`, `floor`, `ceil`, `sign`, `gamma`, `erf`, `erfc`, `factorial`) are applied implicitly; short names that double as variables (`re`, `im`, `arg`, `li`, `zeta`, …) need parentheses, and the one-letter display aliases `C`/`B`/`W` are ordinary symbols (write `binomial`, `beta`, `lambertw`). `x(x+1)` and `f(x)` are `x*(x+1)` and `f*x`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let p = ctx.parse_bool("x > 0 & x < 1").unwrap();
    assert_eq!(p, x.gt(&ctx.int(0)).and(&x.lt(&ctx.int(1))));
    assert_eq!(p.to_string(), "x > 0 & 1 > x");
    assert_eq!(p.to_lean().unwrap(), "0 < x ∧ x < 1");

    assert_eq!(ctx.parse_implicit("2x + 3(y-1)").unwrap(), 2 * &x + 3 * (&y - 1));
    assert_eq!(ctx.parse_implicit("2 sin x cos y").unwrap(), 2 * &x.sin() * &y.cos());
    assert!(ctx.parse("x > 0").is_err());
}
```
