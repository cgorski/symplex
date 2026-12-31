# Definite Integration and Quadrature

A definite integral is not `F(b) − F(a)` from an antiderivative: that is wrong whenever the integrand has a singularity inside `[a, b]` (`∫₋₁¹ dx/x²` would come out as `−2`). There are three methods with precise contracts.

| Method | Returns | Use when |
|--------|---------|----------|
| `integrate_definite(&x, &a, &b)` | `Ex` — a closed form, or an unevaluated `DefiniteIntegral` node (`Integral(f, x, a, b)`) | Exploring; chaining |
| `try_integrate_definite(&x, &a, &b)` | `Result<Ex>` — `Err(Divergent)`, `Err(ComputationFailed)`, `Err(InvalidArgument)` | Pipelines that must distinguish "diverges" from "don't know" |
| `integrate_numeric(&x, &a, &b)` | `Result<f64>` | You want a number and accept floating point |

## What `integrate_definite` does

1. Evaluates the integrand and locates its real singularities inside `[a, b]`.
2. Splits at interior singularities and treats each piece as an improper integral via one-sided limits of the antiderivative; a piece with an infinite one-sided limit makes the whole integral **divergent**.
3. Handles infinite bounds the same way.
4. Applies symmetry shortcuts (odd integrand on a symmetric interval, periodicity).
5. Resolves `Abs`, `Sign`, `Heaviside`, `DiracDelta` and `Piecewise` integrands by splitting at their breakpoints.
6. Consults a table of classical improper integrals (Gaussian, Dirichlet, Fresnel, `xⁿe⁻ˣ`, `x/(eˣ−1)`, `ln x`, `1/(1+x⁴)`, …) whose entries may carry symbolic parameters guarded by assumptions; the table is tried before an antiderivative is.

If none of this decides the integral, the result is an unevaluated `DefiniteIntegral` node, displayed `Integral(f, x, a, b)`, rather than a guessed finite number.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let (zero, one, inf) = (ctx.int(0), ctx.int(1), ctx.infinity());

    // Proper integrals
    println!("{}", x.powi(2).integrate_definite(&x, &zero, &one));               // 1/3
    println!("{}", x.sin().integrate_definite(&x, &zero, &ctx.pi()));           // 2

    // Improper integrals
    println!("{}", (-&x).exp().integrate_definite(&x, &zero, &inf));            // 1
    println!("{}", (-x.powi(2)).exp().integrate_definite(&x, &ctx.neg_infinity(), &inf)); // sqrt(pi)
    println!("{}", (&x.sin() / &x).integrate_definite(&x, &zero, &inf));        // 1/2*pi
    println!("{}", x.ln().integrate_definite(&x, &zero, &one));                 // -1
    println!("{}", (1 / &x.sqrt()).integrate_definite(&x, &zero, &one));        // 2
    println!("{}", (&x / (&x.exp() - 1)).integrate_definite(&x, &zero, &inf));  // 1/6*pi^2

    // Non-smooth integrands
    println!("{}", x.abs().integrate_definite(&x, &ctx.int(-2), &ctx.int(3)));  // 13/2
    println!("{}", (&x.dirac_delta() * &x.cos()).integrate_definite(&x, &ctx.int(-1), &one)); // 1
    let pw = Ex::piecewise(&[(&x.powi(2), &x.lt(&one)), (&(2 - &x), &x.ge(&one))]);
    println!("{}", pw.integrate_definite(&x, &zero, &ctx.int(2)));               // 5/6
}
```

## Symbolic parameters need assumptions

`∫₀^∞ e^(−a x) dx = 1/a` is only true for `a > 0`. The table checks such conditions through the assumption system and refuses otherwise.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let (zero, inf) = (ctx.int(0), ctx.infinity());
    let a = ctx.symbol_with("a", &[Assumption::Positive]).unwrap();
    let n = ctx.symbol_with("n", &[Assumption::Positive]).unwrap();

    println!("{}", (-(&a * &x)).exp().integrate_definite(&x, &zero, &inf));           // 1/a
    println!("{}", (-(&a * &x.powi(2))).exp().integrate_definite(&x, &ctx.neg_infinity(), &inf)); // sqrt(pi/a)
    println!("{}", (&x.sin() * &(-(&a * &x)).exp()).integrate_definite(&x, &zero, &inf)); // 1/(a^2 + 1)
    println!("{}", (&x.pow(&(&n - 1)) * &(-&x).exp()).integrate_definite(&x, &zero, &inf)); // Gamma(n)

    // Unknown sign: stays unevaluated instead of assuming a > 0
    let b = ctx.symbol("b");
    let r = (-(&b * &x)).exp().integrate_definite(&x, &zero, &inf);
    assert!(r.has_unevaluated());
}
```

The declared signs also decide whether a denominator can vanish inside the range. For `a` and `b` both positive (or both negative), `a·x + b·(1 − x)` has the same sign at both ends of `[0, 1]`, so it has no zero between them:

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let a = ctx.symbol_with("a", &[Assumption::Positive]).unwrap();
    let b = ctx.symbol_with("b", &[Assumption::Positive]).unwrap();
    let x = ctx.symbol_with("x", &[Assumption::Real]).unwrap();

    let f = (&a * &x + &b * (ctx.int(1) - &x)).powi(-2);
    let value = f.integrate_definite(&x, &ctx.int(0), &ctx.int(1));
    assert_eq!(value, (&a * &b).powi(-1));      // 1/(a*b), for a = b too
}
```

The same is asked of a quadratic denominator. Its integral is written with `atan` or `atanh`, by the sign of the discriminant, and where that is open the answer has a branch for each case:

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let a = ctx.symbol_with("a", &[Assumption::Positive]).unwrap();
    let b = ctx.symbol_with("b", &[Assumption::Positive]).unwrap();
    let x = ctx.symbol("x");

    let f = 1 / (&a * &x.powi(2) + &b * (1 - &x.powi(2)));
    let value = f.integrate_definite(&x, &ctx.int(0), &ctx.int(1));
    assert_eq!(
        value.to_string(),
        "Piecewise(atan(sqrt(b*(a - b))/b)/sqrt(b*(a - b)) if a > b, \
         atanh(sqrt(b*(-a + b))/b)/sqrt(b*(-a + b)) if b > a, 1/b if True)"
    );
    // The area of a quarter circle.
    let quarter = (&a.powi(2) - &x.powi(2)).sqrt().integrate_definite(&x, &ctx.int(0), &a);
    assert_eq!(quarter.to_string(), "1/4*a^2*pi");
}
```

Without the declarations the integral stays unevaluated: for `a = 1`, `b = −1` it diverges. Where a formula needs `a ≠ b`, as `ln(a/b)/(a − b)` does for the first power, the result is a `Piecewise` with a case for `a = b`.

## Divergence is an error, not a number

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let one = ctx.int(1);

    match x.powi(-2).try_integrate_definite(&x, &ctx.int(-1), &one) {
        Err(SymplexError::Divergent { reason, .. }) => println!("diverges: {reason}"),
        other => println!("unexpected {other:?}"),
    }
    assert!(matches!(
        (1 / &x).try_integrate_definite(&x, &one, &ctx.infinity()),
        Err(SymplexError::Divergent { .. })
    ));

    // The non-try variant keeps it symbolic.
    let kept = x.powi(-2).integrate_definite(&x, &ctx.int(-1), &one);
    assert!(kept.has_unevaluated());
}
```

An undecided definite integral keeps its bounds: the `DefiniteIntegral` node prints as `Integral(f, x, a, b)` (LaTeX `\int_a^b f\,dx`), round-trips through `parse`, binds `x` for `free_symbols`/`subs`, differentiates by the Leibniz rule, and `eval_f64()` evaluates it by quadrature (estimated, with a checked error of 8 digits; for the nearest `f64`, parse `eval_decimal(20)`). `Ex::eval_integrals()` re-attempts every formal definite integral inside an expression. Use `try_integrate_definite` when you need to know *why* it was undecided.

## Numeric quadrature

`integrate_numeric` compiles the integrand (so it must contain no free symbol other than the variable and only nodes `compile` supports) and runs adaptive Gauss–Kronrod G7/K15 quadrature. Infinite bounds are mapped to a finite interval. `integrate_numeric_with(&x, &a, &b, &QuadOpts)` returns a `QuadResult { value, error }` (the estimate and its estimated absolute error) and lets you set tolerances and the subdivision limit.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let (zero, one) = (ctx.int(0), ctx.int(1));

    let v = x.sin().integrate_numeric(&x, &zero, &ctx.pi()).unwrap();
    assert!((v - 2.0).abs() < 1e-12);

    // No elementary antiderivative — numerics is the right tool
    let opts = QuadOpts { rel_tol: 1e-12, ..QuadOpts::default() };
    let q = x.powi(2).exp().integrate_numeric_with(&x, &zero, &one, &opts).unwrap();
    println!("∫₀¹ e^(x²) dx ≈ {:.15} ± {:.1e}", q.value, q.error);   // 1.462651745907181

    // A divergent integral does not converge and is reported as an error.
    assert!(x.powi(-2).integrate_numeric(&x, &ctx.int(-1), &one).is_err());
}
```

Conditionally convergent oscillatory tails such as `∫₀^∞ sin(x)/x dx` are beyond plain adaptive quadrature and also return an error; use `integrate_definite` (which knows the closed form) for those.

For more than `f64` digits, `integrate_numeric_decimal(&x, &points, digits, rule)` integrates from the first of `points` to the last (split at the points in between) by arbitrary-precision tanh-sinh or Gauss–Legendre quadrature and returns a decimal string:

```rust
use symplex::definite::QuadRule;
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    // ∫₀¹ x^(−9/10) dx = 10: an endpoint singularity
    let f = x.pow(&ctx.rational(-9, 10));
    let v = f.integrate_numeric_decimal(&x, &[&ctx.int(0), &ctx.int(1)], 30, QuadRule::TanhSinh).unwrap();
    assert_eq!(v, "10");
}
```

Both quadratures know the integrand only at their nodes. The error of `integrate_numeric` is an estimate (the difference of the two rules), and `integrate_numeric_decimal` accepts a value when two successive levels agree: neither is a proof. A feature much narrower than the spacing of the nodes — a tall thin spike, a breakpoint that rounding moves — can be missed without an error, so give such points in `points` (or split the interval yourself) when you know them.

For integrating a plain Rust closure, `symplex::definite::quadrature(&f, a, b, &opts)` exposes the same algorithm and returns the same `QuadResult`.

## Residues

Residues are the contour-integration counterpart and live on `Ex` as well:

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let z = ctx.symbol("z");
    let g = (&z + 2) / (&z * (&z - 1));
    println!("{}", g.residue(&z, &ctx.int(0)));      // -2
    println!("{}", g.residue(&z, &ctx.int(1)));      // 3
    println!("{}", g.residue_at_infinity(&z));       // -1  (= −(−2 + 3))
}
```

See `cargo run --example definite_integration` for the full tour.
