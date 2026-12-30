# Key Concepts

This chapter explains the design decisions that affect how you write code with symplex. Understanding these concepts will help you read error messages, choose the right method variants, and structure your programs effectively.

## Contexts and Ownership

Every expression in symplex belongs to a `Context`. The context owns an arena (a pool of expression nodes) and manages symbol names, assumptions, and evaluation settings.

```rust
use symplex::prelude::*;

let ctx = Context::new();
let x = ctx.symbol("x");
let f = x.powi(2) + 1;   // this expression lives in ctx's arena
```

### Why contexts exist

Contexts serve two purposes:

1. **Isolation.** Different contexts have independent symbol tables and assumptions. A server handling multiple users can give each one a separate context without interference.

2. **Safety.** Expressions from different contexts cannot be mixed. If you try to add an expression from `ctx_a` to one from `ctx_b`, the library detects this and panics with a clear message — it guards against a logic error analogous to indexing out of bounds. The library never calls `unwrap`/`expect`/`panic!`/`unreachable!` on user data (ratchet `tests/unit/test_no_panics.rs`); the remaining `assert!`s on caller-supplied *shapes* (e.g. an out-of-range `m[(i, j)]`, `Context::symbol("")`) are documented under `# Panics` on each item and counted by the same ratchet.

```rust
# use symplex::prelude::*;
let ctx_a = Context::new();
let ctx_b = Context::new();
let x = ctx_a.symbol("x");
let y = ctx_b.symbol("y");

// This panics: "cannot combine expressions from different contexts"
// let bad = &x + &y;
```

### Cloning and thread safety

`Context` is `Clone` — cloning shares the underlying arena via `Arc<RwLock<...>>`. Multiple threads can hold clones of the same context and create expressions concurrently. `Ex` (the expression handle type) is `Send + Sync`.

```rust
# use symplex::prelude::*;
let ctx = Context::new();
let ctx2 = ctx.clone();  // shares the same arena

std::thread::spawn(move || {
    let y = ctx2.symbol("y");
    println!("{}", y.powi(2));
});
```

## The Expression Type: `Ex`

`Ex` is a type alias for `Expr<Numeric>`. It is the primary expression handle. Internally, it holds:

- A reference to the context (via `Arc`)
- An opaque index into the arena (`ExprId`)

`Ex` is `Clone` (cheap — it's just an Arc bump and a u32 copy) but not `Copy`. You will often work with `&Ex` references to avoid unnecessary clones.

There are also `BoolEx` (for boolean expressions like `x > 0`) and `SetEx` (for set-valued expressions like solution sets). These are distinct types — you cannot pass a `BoolEx` where an `Ex` is expected.

## The Five API Patterns

Every operation in symplex follows one of five patterns. Knowing which pattern a method uses tells you what to expect from its return type.

### Pattern 1: Always returns `Ex`

Operations where "unchanged" or "unevaluated" is a valid result. These never fail — they always return something meaningful.

```rust
# use symplex::prelude::*;
# let ctx = Context::new();
# let x = ctx.symbol("x");
# let a = ctx.int(0);
# let expr = x.sin();
expr.simplify();       // might return input unchanged
expr.expand();         // might return input unchanged
expr.eval();           // sin(pi/4) → 1/2*sqrt(2); symbolic expr → unchanged
expr.diff(&x);         // might return Derivative(expr, x) if it can't differentiate
expr.integrate(&x);    // might return Integral(expr, x) if no closed form
expr.limit(&x, &a);    // might return Limit(expr, x, a)
```

### Pattern 2: `try_` variant returns `Result`

For users who need guaranteed closed-form results (e.g., in a code generation pipeline), every Pattern 1 method that can produce an unevaluated form has a `try_` twin:

```rust
# use symplex::prelude::*;
# let ctx = Context::new();
# let x = ctx.symbol("x");
# let expr = x.sin();
// CAS-style: always returns something
let anti = expr.integrate(&x);

// Pipeline-style: Err if unevaluated
let anti = expr.try_integrate(&x)?;
# Ok::<(), SymplexError>(())
```

The `try_` variant runs the same engine as the base method and then refuses any result for which `has_unevaluated()` is true, so the two cannot disagree. It also refuses a result that only carries an unevaluated node over from its input: `Sum(sin(k^2), k, 1, m)*exp(-t)` has the Laplace transform `Sum(sin(k^2), k=1..m)/(s + 1)` from `laplace`, and `try_laplace` returns `Err`.

Available: `try_diff`, `try_integrate`, `try_integrate_definite`, `try_limit`, `try_limit_left`/`right`/`dir`, `try_series`, `try_series_at_infinity`, `try_maclaurin`, `try_summation`, `try_product_over`, `try_laplace`, `try_inverse_laplace`, `try_residue`, `try_gosper_sum`, `try_solve_ode`, `try_solve_gt`/`ge`/`lt`/`le`.

Some `try_` variants carry extra information in the error: `try_integrate_definite` returns `Err(SymplexError::Divergent { .. })` when the integral is *proven* to diverge, as opposed to `Err(ComputationFailed)` when no closed form was found.

### Pattern 3: Numeric boundary → `Result`

Operations that cross from symbolic to numeric always return `Result`, because the conversion can fail if free symbols remain:

```rust
# use symplex::prelude::*;
# let ctx = Context::new();
# let x = ctx.symbol("x");
# let (a, b) = (ctx.int(0), ctx.int(1));
# let expr = x.sin();
expr.eval_f64();                  // Err if free symbols remain
expr.eval_complex64();            // Err if can't evaluate
expr.eval_decimal(30);            // Err if precision exhausted
expr.compile(&["x"]);             // Err(FreeSymbol / NotImplemented) → Result<CompiledFn>
expr.to_rust_fn("f", &["x"]);     // Err if can't generate code
expr.to_c_fn("f", &["x"]);        // same, C99
expr.integrate_numeric(&x, &a, &b);   // Err if the quadrature does not converge
```

Solvers whose failure is a mathematical fact also use `Result`: `solve` returns `Err(InfiniteSolutions)` for an identity and `Err(NoSolution)` for a contradiction or range violation (`|x| = −1`, or `sin x = 2` for an `x` declared real — a symbol without assumptions is complex, and `sin x = 2` has the roots `asin 2`, `π − asin 2`); `linsolve` returns `Ok(LinearSolution::Inconsistent)` because inconsistency is a legitimate answer, but `Err(InvalidArgument)` for non-linear input.

A list of roots from `solve` is meant to be complete in the unknown's domain: inside the solvers every step returns `Complete`, `Partial` or `Refused` (the `Solutions` type), and only `Complete` becomes `Ok`.  When only some branches could be solved — `sin(x − x⁴) = 0` (the roots of `x⁴ − x + kπ` are not all found), `|x| = 1` for a complex `x` (a circle, not two points) — `solve` returns `Err(ComputationFailed)` naming the roots it found, and `solve_as_set` returns them united with a `ConditionSet` for the rest, so that "the part we could do" is not presented as the whole.  An empty list means that the equation has roots, none of them in the declared domain of the unknown (`x + 3` for a positive `x`).

### Three-valued answers and what counts as a proof

A query that cannot be decided says so (`None`) rather than guessing, and a decision is made only on a proof: exact algebra (canonical forms, minimal polynomials, identities such as `Γ(p)Γ(1 − p) = π/sin πp`) or certified numerics (an error-bounded evaluation that excludes 0).  A floating-point value, a number that is 0 only to the working precision, or zeros at random sample points may guide which method to try, but are not meant to decide an answer (a rule kept by review and by a ratchet that counts the float comparisons left in the source, `tests/unit/test_float_evidence.rs`; the remaining ones are listed there with their reasons): `lim_{x→∞} (e^{−10⁻¹⁵⁰} − 1)·x` is `−∞` (that constant is −10⁻¹⁵⁰, not 0), and a limit or series whose leading coefficient cannot be decided is refused.  Internally these answers are `symplex::Truth` (three-valued, with no implicit reading of "unknown") and `SignSet`; the public queries return `Option<bool>`.

### Pattern 4: Queries → `Option`

Three-valued queries return `Option` — the answer might be yes, no, or "can't determine".  For an expression with symbols, `is_real`, the signs and `is_zero` are about the points where it is defined (`(1/x).is_real()` is `Some(true)` for a real `x`), while `is_finite` is about every point, poles included (`(1/x).is_finite()` is `None` for a real `x`).  A complex value prints every part that is not 0 within its error, however small next to the other (`Chi(−60)` = `9.68091107e23 + 3.141592654*i`), and `eval_f64` refuses a value whose imaginary part is certified nonzero:

```rust
# use symplex::prelude::*;
# let ctx = Context::new();
# let x = ctx.symbol("x");
# let k = ctx.symbol("k");
# let expr = x.powi(3);
# let other = x.powi(3);
# let elem = ctx.int(1);
# let set = ctx.reals();
# let matrix = Matrix::identity(&ctx, 2).unwrap();
expr.is_positive();        // Some(true), Some(false), or None
expr.degree(&x);           // Some(3) or None (not a polynomial)
expr.equals(&other);       // Some(true), Some(false), or None
expr.is_convergent(&k);    // decisive answers only
set.contains(&elem);       // set membership
matrix.is_symmetric();     // structure tests on matrices are three-valued too
```

### Pattern 5: Structural preconditions → `Result`

Operations with structural requirements (e.g., matrix operations that require specific shapes):

```rust
# use symplex::prelude::*;
# let ctx = Context::new();
# let matrix = Matrix::identity(&ctx, 2).unwrap();
# let other = Matrix::identity(&ctx, 2).unwrap();
matrix.det();           // Err if non-square
matrix.inv();           // Err if singular
matrix.matmul(&other);  // Err if dimensions don't match
matrix.cholesky();      // Err if not symmetric / not positive definite
matrix.minor(0, 0);     // Err if out of range (the sub-matrix is minor_matrix)
```

## Unevaluated Forms

When symplex cannot compute a closed-form result, it returns an unevaluated symbolic node. This is a deliberate design choice: an unevaluated node says "not computed", where the alternatives would be a guessed answer or a silently dropped computation.

```rust
# use symplex::prelude::*;
let ctx = Context::new();
let x = ctx.symbol("x");

// No closed-form antiderivative exists for x^x
let result = expr!(ctx, x^x).integrate(&x);
println!("{result}");   // Integral(x^x, x)
```

The expression `Integral(x^x, x)` is not an error — it stands for the mathematical object "the integral of x^x with respect to x." It can be:

- Displayed as text or LaTeX
- Substituted into larger expressions
- Checked with `.has_unevaluated()`
- Rejected with `try_integrate()` if you need a closed form

Common unevaluated forms:

| Node | Meaning |
|------|---------|
| `Derivative(f, x)` | Derivative that couldn't be computed |
| `Integral(f, x)` | Antiderivative not found |
| `Integral(f, x, a, b)` | Definite integral that could not be decided (`DefiniteIntegral` node; `eval_f64` evaluates it numerically) |
| `Limit(f, x, a)` | Limit couldn't be determined (including a two-sided limit whose one-sided limits differ, and an expression that has no value near the point, such as `x^2*expint(1, 0)`) |
| `Series(f, x, a, n)` | Series expansion failed |
| `Sum(f, k=a..b)` / `Product(f, k=a..b)` | No closed form for the sum / product |
| `LaplaceTransform(f, t, s)` | Not in the Laplace table |
| `re(z)`, `im(z)`, `conjugate(z)`, `arg(z)` | Realness of `z` unknown |
| `stirling2(n, k)` | Stirling number with symbolic arguments |

`RootOf(poly, index)` and `RootSum(poly, body, var)` are **not** unevaluated: they are complete, exact descriptions of algebraic numbers (with numerical evaluation), so `has_unevaluated()` returns `false` for them and `try_` methods accept them.

## Evaluation Configuration

You can control computational limits via `EvalConfig`:

```rust
# use symplex::prelude::*;
let config = EvalConfig {
    max_pow_exponent: 1000,    // don't auto-evaluate 2^5000
    max_result_digits: 5000,   // cap result size
    max_evalf_precision: 10_000, // max bits for numerical eval
};
let ctx = Context::with_config(config);
```

When a computation exceeds these limits, the result stays in unevaluated form rather than consuming unbounded memory. For example, `2^5000` with `max_pow_exponent = 1000` remains as `2^5000` (a `Pow` node) instead of computing a 1,506-digit number.

### A budget for a call

`Budget` (since 0.61) limits what a call may do: an amount of work, a deadline, or a `CancelToken` that another thread can cancel. `Budget::run` puts it in force for a block and returns the value together with the limit that ran out, if one did. `Context::set_budget` sets a default for every call on a context.

```rust
use symplex::prelude::*;
use symplex::{Budget, BudgetHit};

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = x.powi(2) * x.sin();

    // Too little work: the unevaluated integral, and the reason.
    let cut = Budget::work(10).run(|| f.integrate(&x));
    assert_eq!(cut.hit(), Some(BudgetHit::Work));
    assert_eq!(cut.into_value().to_string(), "Integral(x^2*sin(x), x)");

    // Nothing of the short attempt is remembered.
    assert!(!f.integrate(&x).has_unevaluated());
}
```

One unit of work is one expression node asked for, so the count does not depend on the machine. **Two kinds of calls stop when a budget is spent.** Symbolic integration does, and with it what integrates (the solver of differential equations). Since 0.62 numeric calls do too: `eval_f64`, `eval_decimal`, `eval_complex64`, `integrate_numeric` and its forms, the quantiles and samplers of distributions, and the root finders and minimizers of `optimize` return `SymplexError::BudgetExhausted`, never a value with fewer digits. Every other operation is counted, runs to its end and is complete, also the numeric values it decides by (`is_zero`, `simplify`, `rank`); `hit()` reports that it went over. Compiled functions, exact matrices and linear programs are not counted, so a budget does not protect a program from every slow call.

## Assumptions

You can declare properties of symbols to help the simplifier:

```rust
# use symplex::prelude::*;
# use symplex::sym;
# let ctx = Context::new();
sym!(ctx; x, Positive);    // x > 0
sym!(ctx; n, Integer);     // n ∈ ℤ
# Ok::<(), SymplexError>(())
```

With `x` declared positive, `sqrt(x²)` simplifies to `x`; declared `Real`, to `|x|`; without an assumption it stays `sqrt(x²)` (see the domain model below).

Assumptions matter for correctness, not just for prettier output. Without `Real`, `z.re()` stays `re(z)`, `√(z²)` does not become `|z|`, and `∫₀^∞ e^(−a x) dx` will not simplify to `1/a` (it needs `a > 0`).

Available assumptions include `Positive`, `Negative`, `NonNegative`, `NonPositive`, `Integer`, `Real`, `ExtendedReal`, `Complex`, `Even`, `Odd`, `Prime`, `Finite`, `Zero`, `NonZero`, and their negations (`NotPositive`, `NotZero`, …). `ctx.symbol_with("a", &[Assumption::Positive])` is the non-macro form; `Assumptions::implies` and `Assumption::negate` let you reason about them programmatically.

## The Domain Model

symplex is a CAS over the complex numbers, on the principal branch:

1. **A symbol without assumptions may be complex.**  `Real`, `Positive`, `Integer`, … narrow it.
2. **Every multivalued function takes its principal branch** — `ln z = ln|z| + i·arg z` with `arg z ∈ (−π, π]`, `z^a = e^(a·ln z)`, and the inverse trigonometric and hyperbolic functions as in DLMF (and mpmath, and SymPy's `N`).  So `∛(−8) = 2·(−1)^(1/3) = 1 + √3·i`; the real cube root is `ctx.int(-8).real_root(3)? = −2`.  The exact evaluator (`eval`), the numeric one (`eval_f64`, `eval_complex64`, `eval_decimal`) and every rewrite agree on it.
3. **A rewrite preserves the value everywhere.**  An identity of real analysis is applied only where the assumptions make it true:

| Identity | Holds when | Applied by default when | Unconditionally |
|---|---|---|---|
| `ln(a·b) = ln a + ln b` | `arg a + arg b ∈ (−π, π]` | a factor is known positive (it is split off), or known negative (split off as `ln(−f)`, its sign kept) | `expand_log_with(true)` |
| `ln a + ln b = ln(a·b)` | the same | the logarithms of known-positive arguments, together with at most one other (`ln 2 + ln x = ln(2x)` for every `x`) | `log_combine_with(true)` |
| `ln(a^c) = c·ln a` | `c·arg a ∈ (−π, π]` | `a > 0` and `c` real, or `−1 < c ≤ 1` (`ln √x = ½ ln x` for every `x`) | `expand_log_with(true)` / `log_combine_with(true)` |
| `ln(e^w) = w` | `Im w ∈ (−π, π]` | `w` known real | `expand_log_with(true)` |
| `√(w²) = ∣w∣` | `w` real | `w` known real (`√(i²) = i`) | `powdenest(true)` gives `w` |
| `(x^a)^b = x^(a·b)` | `b ∈ ℤ`, or `x ≥ 0`, or `−1 < a ≤ 1` | the same | `powdenest(true)` |
| `(e^f)^g = e^(f·g)` | `g ∈ ℤ`, or `Im f ∈ (−π, π]` | `g` integer or `f` known real (`√(e^{4i}) ≠ e^{2i}`) | — |
| `asinh(sinh w) = w`, `atanh(tanh w) = w`, `acosh(cosh w) = ∣w∣` | `w` real (for `asinh`, `∣Im w∣ ≤ π/2`) | `w` known real | — |

```rust
# use symplex::prelude::*;
let ctx = Context::new();
let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
assert_eq!((&x.ln() + &y.ln()).simplify(), &x.ln() + &y.ln());   // x = y = −1: 2πi ≠ 0
assert_eq!(x.powi(2).sqrt().simplify(), x.powi(2).sqrt());      // x = i:  i ≠ 1
let r = ctx.symbol_with("r", &[Assumption::Real]).unwrap();
assert_eq!(r.powi(2).sqrt().simplify(), r.abs());
let (p, q) = (ctx.symbol_with("p", &[Assumption::Positive]).unwrap(), ctx.symbol_with("q", &[Assumption::Positive]).unwrap());
assert_eq!(format!("{}", (&p.ln() + &q.ln()).simplify()), "ln(p*q)");
assert_eq!(format!("{}", (ctx.int(2).ln() + x.ln()).log_combine()), "ln(2*x)");
assert_eq!(ctx.int(-8).real_root(3)?, ctx.int(-2));
# Ok::<(), SymplexError>(())
```

**Where a variable is real by construction**, symplex uses the fact:

- *Limits* approach along the real axis: the limit variable is a positive dummy inside the Gruntz algorithm (as in SymPy), so `lim_{x→∞} e^x^(1/x) = e`.
- *Integration* is over a real variable, with the real-variable antiderivative `∫ dx/x = ln|x|`: an antiderivative is valid on each real interval where the integrand is continuous, and `√(x²)` is `|x|` for the integration variable itself.  The *other* symbols are what their assumptions say, so a parameter without assumptions may be complex: `ln|u|` is written only where `u` is real for every real `x` under the declared assumptions, and otherwise the principal `ln u`, which is an antiderivative for complex parameters too.  `∫ dx/(x − 2) = ln|x − 2|`, `∫ dx/(x + a) = ln(a + x)` (as in SymPy, Mathematica and Maple), and with `a` declared `Real`, `ln|a + x|`.  A definite integral is the difference `F(b) − F(a)` only where no principal branch in `F` can jump along `[a, b]` for any allowed parameter value; otherwise `F` is rewritten into a form that cannot jump (`atan(x + a)` into logarithms, as SymPy writes it) or the integral is left unevaluated.  (Before 0.31 an unassumed parameter counted as real here, and `∫ dx/(a·x + 1)` was `ln|a·x + 1|/a`, wrong for a non-real `a`.)

**Generated numeric code follows the same meaning.**  `compile()` and the Rust, C, Python, NumPy and Julia back ends work in `f64` reals, under one rule without exceptions: they compute the value `eval_f64` gives, or `NaN` where that value is not real.  So `x^(p/q)` of a negative `x` is `NaN` for every non-integer exponent — odd denominators included, since `(−8)^(1/3)` is `1 + √3·i` (from 0.11.1 to 0.29 the generated code took the real root there, a different function: a Cardano formula from `solve`, compiled, picked another root).  The real root is spelled out: `x.real_root(3)?` (`sign(x)·|x|^(1/3)`) compiles to −2 at −8.  Likewise `loggamma(x)` (SymPy's, `ln|Γ(x)| − iπ⌈−x⌉` left of 0) compiles to `NaN` for a negative non-integer `x`; the real `ln|Γ(x)|` is `ln(abs(gamma(x)))`, which the back ends evaluate with the overflow-safe `lgamma`.  A constant that is not real (`(−8)^(1/3)`, `asin(2)`) is refused at compile time.

```rust
# use symplex::prelude::*;
let ctx = Context::new();
let x = ctx.symbol("x");
assert!(x.cbrt().compile(&["x"])?.call(&[-8.0]).is_nan());          // 1 + √3·i is not real
assert_eq!(x.real_root(3)?.compile(&["x"])?.call(&[-8.0]), -2.0);   // the real root, spelled out
let ln_abs_gamma = x.gamma().abs().ln().compile(&["x"])?;
assert!((ln_abs_gamma.call(&[200.0]) - 857.933669825857).abs() < 1e-9); // Γ(200) overflows an f64
# Ok::<(), SymplexError>(())
```

Before 0.23 some of these rewrites fired for every symbol not known to be *non*-real, `expand_log`/`log_combine` were the forced forms, and `eval` took the real odd root; the changelog lists every change.

## Next Steps

You now understand the core abstractions. The [Guide](../guide/calculus.md) chapters cover each mathematical domain in depth, and the [Cookbook](../cookbook/pid-controller.md) shows complete worked solutions to real problems.