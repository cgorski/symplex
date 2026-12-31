# Solving Equations

Single equations, general (periodic) solutions, linear and polynomial systems, numeric systems, inequalities, ordinary differential equations with initial conditions, and recurrences.

## `solve`

`solve(&x)` returns `Result<Vec<Ex>>`. Polynomials are solved through quartic by radicals; degree ≥ 5 gives `RootOf` nodes (exact, numerically evaluable, and *not* counted as unevaluated). Transcendental equations use inversion peeling and Lambert W. Results are evaluated, so `asin(1/2)` comes back as `π/6`.

What each outcome of `solve` means:

| Situation | Result |
|-----------|--------|
| Finitely many solutions, all found | `Ok(vec![…])` |
| The equation has roots, none of them in the declared domain of the unknown (`x + 3 = 0` for a positive `x`) | `Ok(vec![])` |
| Identity (`x − x = 0`) | `Err(SymplexError::InfiniteSolutions { .. })` |
| Contradiction (`0·x + 1 = 0`) or range violation (`|x| = −1`, `eˣ = 0`; `sin x = 2`, `eˣ = −1` for a real `x`) | `Err(SymplexError::NoSolution { .. })` |
| Solver has no method, or found only some of the roots (the reason names them) | `Err(SymplexError::ComputationFailed { .. })` |

A symbol without assumptions is complex: `eˣ = −1` gives its principal root `[iπ]` and `sin x = 2` gives `[asin 2, π − asin 2]` (as SymPy's `solve`). Declare the symbol real for the real roots only.

`solve_or_empty` maps every error to an empty vector when you do not care why.

Polynomials of high degree are solved too (`x^3000 + x + 1` in 0.03 s). Up to degree 1,000 the polynomial is factored first. Beyond it only the power of the unknown, factors in `x^m` and rational roots are split off, and `RootOf(rest, k)` lists each remaining root once, for a `rest` that can be reducible. Above degree 10,000 a polynomial with more than two terms is `Err(ComputationFailed)`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);

    println!("{:?}", expr!(ctx, x^2 - 5*x + 6).solve(&x).unwrap());          // [Ex(3), Ex(2)]
    println!("{:?}", (&x.sin() - &ctx.rational(1, 2)).solve(&x).unwrap());  // [Ex(1/6*pi), Ex(5/6*pi)]
    println!("{:?}", (&x.exp() - 5).solve(&x).unwrap());                     // [Ex(ln(5))]
    println!("{:?}", (&x.powi(2) + 1).solve(&x).unwrap());                   // [Ex(I), Ex(-I)]
    println!("{}", (&x.powi(5) - &x - 1).solve(&x).unwrap()[0]);             // RootOf(x^5 - x - 1, 0)

    assert!(matches!((&x - &x).solve(&x), Err(SymplexError::InfiniteSolutions { .. })));
    assert!(matches!((&x.abs() + 1).solve(&x), Err(SymplexError::NoSolution { .. })));
    println!("{:?}", (&x.exp() + 1).solve(&x).unwrap());                     // [Ex(pi*I)]
    let xr = ctx.symbol_with("xr", &[Assumption::Real]).unwrap();
    assert!(matches!((&xr.sin() - 2).solve(&xr), Err(SymplexError::NoSolution { .. })));
}
```

### Symbolic coefficients are returned in rational normal form

When the coefficients of a linear or quadratic equation are themselves parameters, the solutions (and the quadratic discriminant) are passed through [`ratsimp`](./algebra.md#rational-normal-form-ratsimp). A parametric equation whose coefficients are fractions therefore comes back as **one cancelled fraction**, not a fraction of fractions.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; r, j, x, a, b, c);

    // (3r − 1)/(j + 1) = (r + 1)/(2j), solved for r
    let eqn = (&r * 3 - 1) / (&j + 1) - (&r + 1) / (&j * 2);
    println!("{}", eqn.solve(&r).unwrap()[0]);              // (3*j + 1)/(5*j - 1)

    for s in (&a * &x.powi(2) + &b * &x + &c).solve(&x).unwrap() {
        println!("{s}");
    }
    // (-b + sqrt(-4*a*c + b^2))/(2*a)
    // (-b - sqrt(-4*a*c + b^2))/(2*a)

    // x²/a + 2x + a = 0: the discriminant 4 − 4 simplifies to 0 → one double root
    for s in (&x.powi(2) / &a + &x * 2 + &a).solve(&x).unwrap() {
        println!("{s}");                                      // -a
    }
    let lin = &a * &x / (&a + 1) - &b / (&a - 1);
    println!("{}", lin.solve(&x).unwrap()[0]);              // (a*b + b)/(a^2 - a)
}
```

## General solutions

`solve` returns principal branches. `solve_general` returns the complete solution families of periodic equations, expressed with a fresh integer-assumed parameter (`n`, or `n1`, `n2`, … if `n` is taken). `GeneralSolution::instance(k)` substitutes a concrete integer.

Like `solve` and `solve_as_set`, `solve_general` works in the declared domain of the unknown: for a plain symbol that is ℂ, so `eˣ = −1` gives `2nπi + iπ` and `eˣ = 1` gives `2nπi`; declare the unknown real (`ctx.symbol_with("x", &[Assumption::Real])`) for the real families.  Parameters without assumptions may be complex too: for a real `x`, `e^{a·x} + 1 = 0` has the solution `iπ/a`.  A list of roots is meant to be complete: when only some branches could be solved, `solve` and `solve_general` fail with `ComputationFailed` naming the roots found, and `solve_as_set` returns them united with a `ConditionSet`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    let fam = (&x.sin() - &ctx.rational(1, 2)).solve_general(&x).unwrap();
    for s in &fam.solutions {
        println!("{s}");                 // 2*n*pi + 1/6*pi,  2*n*pi + 5/6*pi
    }
    println!("{:?}", fam.parameters);    // [Ex(n)]
    println!("{:?}", fam.instance(1));   // [Ex(13/6*pi), Ex(17/6*pi)]
    let tan = (&x.tan() - 1).solve_general(&x).unwrap();
    println!("{}", tan.solutions[0]);    // n1*pi + 1/4*pi  (`n` is taken by the family above)
}
```

## Solution sets

`solve_as_set` returns the solution set itself (SymPy's `solveset`): a
finite set for an algebraic equation, and for any other equation the
union of a finite set and *image sets* `{f(n) : n ∈ ℤ}` — SymPy's
`ImageSet(Lambda(n, f), Integers)` — for the periodic families.  Families
are merged (`2nπ ∪ 2nπ + π = nπ`), poles on a family are removed
(`sin(x)/x`), and a plain symbol ranges over ℂ (`exp(x) = 1` is solved by
every `2nπi`; declare the variable real for the real solution set).  An
equation that cannot be solved is a `ConditionSet` rather than a partial list.

A root is a point where every part of the equation is defined: the poles
of `tan` and `tanh` and the zeros of a denominator are never roots, even
where the substituted expression evaluates to a number
(`solve_as_set(1/tan(x))` is `EmptySet`, as SymPy's `solveset`).  An
equation `c = 0` whose left side is a
constant is "no solution" only when `c` is proved nonzero; a constant
whose zero test is undecided, or that has no value (`DiracDelta(I)`), gives
a `ConditionSet` (and `solve` refuses).  Unions of real intervals are
printed in ascending order of their lower ends.

A root that holds only for some values of a parameter is not returned as if
it always held.  `√x = y` has the root `y²` only when `y` lies in the range
of the principal square root: `solve` refuses (SymPy's `[y**2]` is wrong at
`y = −1`), and `solve_as_set` gives the root with its exact condition,
`ConditionSet(x, y >= 0) ∩ {y^2}` for a real `y` — a condition without `x` in
it means "this set if the condition holds, otherwise nothing", so
substituting `y = 3` gives `{9}` and `y = −1` gives `EmptySet`.  Declared
assumptions decide the condition when they can: with `y` positive, `solve`
returns `[y²]`.  The same holds for a real unknown whose root is real only
for some parameter values (`x² = y`), and for `ln`, the inverse
trigonometric functions and Lambert W.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    println!("{}", x.sin().solve_as_set(&x));          // ImageSet(Lambda(_n, _n*pi), Integers)
    println!("{}", (&x.sin() / &x).solve_as_set(&x)); // ImageSet(Lambda(_n, _n*pi), Integers) \ {0}
    println!("{}", (&x.exp() - 1).solve_as_set(&x));  // ImageSet(Lambda(_n, 2*_n*pi*I), Integers)
    let sols = (&x.sin() - &ctx.rational(1, 2)).solve_as_set(&x);
    assert_eq!(sols.contains(&(ctx.pi() * 13 / 6)), Some(true));
    let window = ctx.interval(&ctx.int(0), &ctx.int(7), IntervalKind::Closed);
    println!("{}", sols.intersection(&window).simplify()); // {1/6*pi, 13/6*pi, 5/6*pi}
    // An image set by hand: {2nπ : n ∈ ℤ}
    let n = ctx.symbol("n");
    let evens = (2 * &n * ctx.pi()).image_set(&n).unwrap();
    assert_eq!(evens.contains(&ctx.int(1)), Some(false));
}
```

Membership solves `f(n) = x` for an integer `n` (exactly, by the
assumptions for symbolic values, or by a certified evaluation), and the
intersection with a bounded interval lists the members.
`reduce_inequalities` uses the same image sets on the real line: `sin x =
0` alone is `ImageSet(Lambda(_n, _n*pi), Integers)`, with `−4 < x < 4` it is
`{0, -pi, pi}`.

## Linear systems

`linsolve(&eqs, &vars)` accepts `Ex` (meaning `expr = 0`) or `Equation` values, allows symbolic coefficients, and returns a `LinearSolution`:

- `Unique(Vec<(var, value)>)`,
- `Parametric { solution, free }` — every variable is given; pivots in terms of the free variables, free variables mapped to themselves,
- `Inconsistent` — a legitimate mathematical outcome, so it is a variant rather than an `Err` (which is reserved for malformed input such as non-linear equations).

`linsolve_matrix(&a, &b)` solves `A·x = b` for rectangular or singular `A` (unknowns are named `x1, x2, …`); `Context::solve_system` is the same solver.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y, z, a, b);
    let vars = [x.clone(), y.clone(), z.clone()];

    let sol = linsolve(&[&x + &y + &z - 6, &x - &y + 2 * &z - 5, &x * 2 + &y - &z - 1], &vars).unwrap();
    println!("{sol:?}");                          // Unique([(x, 1), (y, 2), (z, 3)])

    let sol = linsolve(&[&x + &y + &z - 6, &x - &y - 2], &vars).unwrap();
    if let LinearSolution::Parametric { solution, free } = &sol {
        println!("{solution:?} free {free:?}");   // [(Ex(x), Ex(-1/2*z + 4)), (Ex(y), Ex(-1/2*z + 2)), (Ex(z), Ex(z))] free [Ex(z)]
    }
    println!("{}", sol.get(&x).unwrap());         // -1/2*z + 4

    assert!(linsolve(&[&x + &y - 1, &x + &y - 2], &[x.clone(), y.clone()]).unwrap().is_inconsistent());

    // Equations and symbolic coefficients
    let sol = linsolve(&[eq!(ctx, a * x + y = 1), eq!(ctx, x - y = b)], &[x.clone(), y.clone()]).unwrap();
    println!("{}", sol.get(&x).unwrap());         // (b + 1)/(a + 1)

    let am = matrix![ctx, [1, 2, 3], [4, 5, 6], [7, 8, 9]];
    let bm = Matrix::col_vector(vec![ctx.int(6), ctx.int(15), ctx.int(24)]).unwrap();
    println!("{:?}", linsolve_matrix(&am, &bm).unwrap());   // Parametric: x1 = x3, x2 = -2*x3 + 3
}
```

## Polynomial systems

`symplex::polysys::solve_system_ex(&eqs, &vars)` uses Gröbner bases (Buchberger + FGLM) and returns **algebraic** solutions (radicals, not just rationals) for zero-dimensional systems; positive-dimensional systems return `Err(InfiniteSolutions)`, and a system whose Gröbner basis exceeds the work budget returns `Err(BudgetExhausted)`.

```rust
use symplex::prelude::*;
use symplex::polysys::solve_system_ex;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let vars = [x.clone(), y.clone()];
    let sols = solve_system_ex(&[&x.powi(2) + &y.powi(2) - 1, &x - &y], &vars).unwrap();
    println!("{sols:?}");        // [[1/2*sqrt(2), 1/2*sqrt(2)], [-1/2*sqrt(2), -1/2*sqrt(2)]]
    let sols = solve_system_ex(&[&x.powi(2) + &y.powi(2) - 1, &x.powi(2) - &y], &vars).unwrap();
    println!("{} solutions, y = {}", sols.len(), sols[0][1]);   // 4, 1/2*sqrt(5) - 1/2
    assert!(matches!(solve_system_ex(&[&x + &y - 1], &vars), Err(SymplexError::InfiniteSolutions { .. })));
}
```

## Numeric systems

`solve_numeric_system(&eqs, &vars, &x0)` is a damped Newton method with a symbolic Jacobian; `solve_numeric_system_with` takes `NewtonOpts { tol, max_iter, .. }`. For a single equation, `solve_numeric(&x, x0, max_iter, tol)` exists on `Ex`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, y);
    let f1 = &x.powi(2) + &y.powi(2) - 4;
    let f2 = &x.exp() + &y - 1;
    let root = solve_numeric_system(&[f1.clone(), f2], &[x.clone(), y.clone()], &[1.0, -1.0]).unwrap();
    println!("{:.10} {:.10}", root[0], root[1]);          // 1.0041687385 -1.7296372870
    println!("{:e}", f1.eval_f64_with(&[(&x, root[0]), (&y, root[1])]).unwrap());   // ~1e-16
}
```

## Inequalities

`solve_gt`/`ge`/`lt`/`le` return a `SetEx` (sign-chart method; absolute values supported). `reduce_inequalities` and `BoolEx::solve_for` handle conjunctions — see [Sets and Logic](./sets-and-logic.md).

An order relation holds only between real numbers, so a point where a side is not real is no solution: `t + acos(2) > 2*t + acos(2)` has the solution set `EmptySet`, because `acos(2)` is not real, and `(t - 1)*acos(2) + t > 0` has `{1}`. Where it is not decided whether a side is real, the `try_` forms return an error. `±oo` has a sign but is no real number: `abs(t) - oo < 0` holds for every real `t`.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x);
    println!("{}", expr!(ctx, x^2 - 4).solve_gt(&x));         // (-oo, -2) ∪ (2, oo)
    println!("{}", (&(&x - 1).abs() - 2).solve_lt(&x));       // (-1, 3)
    println!("{}", (&x.abs() - 3).solve_ge(&x));              // (-oo, -3] ∪ [3, oo)
}
```

## Ordinary differential equations

Write the unknown as in a textbook, `y(x)`: `ctx.function("y")?.apply(&[&x])` (or `ctx.apply("y", &[&x])?`). Its derivatives are `y.diff(&x)`, `y.diff(&x).diff(&x)`, …; build the ODE as an expression that is zero and call `solve_ode(&y, &x)`. `classify_ode` names the class; there are 16: simple/full separable, first-order linear (constant/variable coefficient), exact, integrating factor, Bernoulli, Riccati, Euler–Cauchy, homogeneous-coefficient, second-order constant-coefficient (homogeneous/non-homogeneous), variation of parameters, reduction of order, **nth-order constant-coefficient**, and **Clairaut**.

`solve_ode_ivp(&y, &x, &[InitialCondition { order: k, x: x0, value }, …])` pins the constants with conditions `y^(k)(x0) = value`. `solve_riccati` takes a known particular solution. `ode::solve_ode_system_ivp(&A, &t, &x0)` solves `x' = A x` with initial state.

```rust
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; x, t);
    let y = ctx.function("y").unwrap().apply(&[&x]);         // y(x)
    let d1 = y.diff(&x);                                     // y'(x)
    let d2 = d1.diff(&x);                                    // y''(x)
    let zero = ctx.int(0);

    let ode = &d2 + &y;
    println!("{:?}", ode.classify_ode(&y, &x));              // SecondOrderLinearCCHomogeneous
    println!("{}", ode.solve_ode(&y, &x));                   // C1*cos(x) + C2*sin(x)
    let ics = [
        InitialCondition { order: 0, x: zero.clone(), value: ctx.int(0) },   // y(0) = 0
        InitialCondition { order: 1, x: zero.clone(), value: ctx.int(1) },   // y'(0) = 1
    ];
    let sol = ode.solve_ode_ivp(&y, &x, &ics).unwrap();
    println!("{}", sol.simplify());                          // sin(x)

    let third = &d2.diff(&x) - &d1;                          // y''' − y' = 0
    println!("{:?} {}", third.classify_ode(&y, &x), third.solve_ode(&y, &x));
    // NthOrderLinearConstCoeff C1*exp(x) + C2 + C3*exp(-x)

    let clairaut = &y - &x * &d1 - &d1.powi(2);              // y = x y' + (y')²
    println!("{:?} {}", clairaut.classify_ode(&y, &x), clairaut.solve_ode(&y, &x));   // Clairaut C1^2 + C1*x

    let riccati = &d1 - &y.powi(2) + &(&ctx.int(2) / &x.powi(2));
    println!("{}", riccati.solve_riccati(&y, &x, &(&ctx.int(1) / &x)).unwrap());
    // x^2/(-1/3*x^3 + C1) + 1/x

    let a = matrix![ctx, [0, 1], [-1, 0]];
    let sys = symplex::ode::solve_ode_system_ivp(&a, &t, &[ctx.int(1), ctx.int(0)]).unwrap();
    println!("{} {}", sys[0].simplify(), sys[1].simplify());   // cos(t) -sin(t)
}
```

`solve_ode` returns an unevaluated `DSolve` node when no method applies; `try_solve_ode` makes that an error, and `check_ode_solution` verifies a candidate: `true` is a proof, `false` means "not proved" (refuted at a point, or undecided).

**The short form.** A plain symbol `y` can stand for `y(x)`: `let y = ctx.symbol("y")`, with the formal derivatives `y.formal_diff(&x)` (`y.diff(&x)` is 0, because a symbol does not depend on `x`). All of these functions take both forms and give the same answer; what was declared for `y`, such as positive, holds in both.

**What is refused.** One equation has one form. `try_solve_ode`, `solve_ode_all` and `solve_ode_ivp` return `InvalidArgument` with a reason that says what to write instead for: `y` beside `y(x)`; the unknown at another argument, `y(x - 1)` or `y(2*x)` (a delay equation is not an ordinary one); its value at a point, `y(0)`, inside the equation (give it as an initial condition); an unknown of several variables; the unknown inside an integral or a sum.

**As text** a derivative is `Derivative(y(x), x)`, the form in which it is printed; the parser reads `y(x)` once the context has an application of `y`.

**The constants** are `C1`, `C2`, … without the names that the equation uses for its own parameters: `y' + C1*y = 0` has the solution `C2*exp(-C1*x)`.

```rust
use symplex::prelude::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let t = ctx.symbol("t");
    let k = ctx.symbol_with("k", &[Assumption::Positive])?;
    let x = ctx.function("x")?;

    let xt = x.apply(&[&t]);
    let spring = xt.diff(&t).diff(&t) + &k * &xt;            // x''(t) + k x(t) = 0
    println!("{}", spring.try_solve_ode(&xt, &t)?);          // C1*cos(t*sqrt(k)) + C2*sin(t*sqrt(k))

    let text = ctx.parse("Derivative(Derivative(x(t), t), t) + k*x(t)")?;
    assert_eq!(text, spring);

    let delayed = xt.diff(&t) + x.apply(&[&t - 1]);          // x'(t) + x(t − 1) = 0
    println!("{}", delayed.try_solve_ode(&xt, &t).unwrap_err());
    // … a delay or functional equation, not an ordinary differential equation …
    Ok(())
}
```

## Recurrences

`rsolve::rsolve_linear(&coeffs, forcing, &n, &ics)` solves `c₀·a(n) + c₁·a(n+1) + … + c_k·a(n+k) = f(n)` for rational constants `cᵢ` and forcing terms that are sums of `c·n^d·bⁿ`; initial values `a(0), a(1), …` are optional (unused constants stay as `C1, C2, …`). `rsolve_first_order(&p, &q, &n, a0)` solves `a(n+1) = p(n)·a(n) + q(n)`.

```rust
use symplex::prelude::*;
use symplex::rsolve::{rsolve_first_order, rsolve_linear};

fn main() {
    let ctx = Context::new();
    symplex::syms!(ctx; n);
    // Fibonacci: a(n+2) − a(n+1) − a(n) = 0
    let fib = rsolve_linear(&[ctx.int(-1), ctx.int(-1), ctx.int(1)], None, &n, &[ctx.int(0), ctx.int(1)]).unwrap();
    println!("{}", fib.subs_i64(&n, 10).eval().simplify());                  // 55
    // Towers of Hanoi: a(n+1) − 2a(n) = 1
    println!("{}", rsolve_linear(&[ctx.int(-2), ctx.int(1)], Some(&ctx.int(1)), &n, &[ctx.int(0)]).unwrap());  // 2^n - 1
    println!("{}", rsolve_linear(&[ctx.int(6), ctx.int(-5), ctx.int(1)], None, &n, &[]).unwrap());  // C1*3^n + C2*2^n
    println!("{}", rsolve_first_order(&(&n + 1), &ctx.int(0), &n, Some(&ctx.int(1))).unwrap());     // n!
}
```

See `cargo run --example linear_systems_and_ivp`, `equation_solving` and `ode_solving`.
