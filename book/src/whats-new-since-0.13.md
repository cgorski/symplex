# What's New since 0.13

One page for the releases 0.14 to 0.66.  For each release it names the two or three changes a user
must know, changes of behaviour first, in the words of that release's entry in the
[CHANGELOG](https://github.com/cgorski/symplex/blob/main/CHANGELOG.md).  The CHANGELOG has the rest:
every breaking change under `### Breaking`, every fix with the oracle that confirmed it, and the
measurements.  The releases up to 0.13 have pages of their own
([0.13 / 0.14](./whats-new-0.13.md) and earlier).

From 0.23 on, almost every release changes *results* rather than signatures: an answer that was
wrong is corrected, or a claim that could not be proved is refused (an `Err`, an unevaluated node, a
`ConditionSet`).  A program that upgrades across several releases should read the parts marked
**Behaviour** or **Breaking**.

## 0.66 (this release)

- **Breaking — the library's own number types.**  `BigInt` is `Integer`, `Ratio<BigInt>` is `Rational`, and `Complex64` is
  symplex's own, in every signature; no trait has to be imported.  [Numbers](./guide/numbers.md) has the old and the new
  forms side by side, and `python3 scripts/codemod/codemod.py numbers DIR --apply` rewrites a program.
- **Breaking — a symbol named like a constant or a function prints in quotes,** `'i'^2 + 1`, and is read back as that
  symbol; it was read back as the imaginary unit.  For a list of arguments take `Symbol::name()`, not the text.
- **Breaking — the parser refuses what has two readings:** `sin x`, `1 000`, `2 1/2`, `Li(x)`, sentences.  `5!!` is 15, no longer
  `120!`, and `w(x)`, `b(x, y)`, `c(n, k)` are functions of your own.
- **Breaking — `to_tree()` and `BoxCertificate::product` return a `Result`,** and `to_rust_fn` and `to_c_fn` refuse a name that
  the language does not take.
- **Behaviour — generated code divides.**  A quotient is `x / y` and no product with a reciprocal: `floor(x/49)` at 49 is 1,
  it was 0.  Generated text changes, and values change in the last digits.
- **Fixed — compiled and generated code.**  `sqrt(a*b - c*d)` of equal products was NaN in Rust and C, and `atan2(-y, x)` was -π
  for π at `y = 0`; `loggamma`, `binomial`, `atanh` and large powers lost digits.
- **Fixed — certificates.**  `verify` accepted some certificates that had been altered after the proof.  Those that the
  library itself returned were right.
- **Fixed — LaTeX, MathML and `pretty`.**  `2*3^x` was `23^{x}`, and brackets were missing around sums.
- **New — the parser reads what people write:** `|x|`, `x²`, `2πr`, `√x`, `sin^2(x)`, and SymPy's `Sum(f, (k, 1, n))`.  A parse
  error has a `position()`.
- **New — definite integrals with a quadratic denominator in letters,** as `1/(a*x^2 + b*(1 - x^2))` from 0 to 1, and the area of
  a quarter circle of radius `a`.

## 0.65

- **Breaking — the module `symplex::units` is gone.**  [`symplex::quantities`](./guide/quantities.md) takes its place, and
  there are no aliases.  [From `units` to `quantities`](./guide/units.md) has the old and the new names side by side, and
  `python3 scripts/units_to_quantities.py src` moves a program and lists what it leaves to you.
- **Breaking — `dim!`** makes quantities of `symplex::quantities`, exact with the context and `f64` without it.
  `2x` in `dim!`, `expr!` and `eq!` is an error; it was the number 2, without a word.
- **Breaking — one name is one kind.**  An energy `E` and a torque `E` were the same symbol, and `E/E` was 1.  The second
  declaration is an error now that names the first.
- **Breaking — renamed methods of quantities.**  `integrate_over` is `try_integrate_definite`, `solve_eq` is
  `v.solve(&equation)`, `name` is `kind_name`, `from_number` is `from_si`; the type of a compiled function is
  `Compiled<(Mass<f64>, Acceleration<f64>), Force<f64>>`.
- **New — equations, systems and differential equations with units.**  `u.equation(&(&r * &i))` compiles only if both sides
  are of one kind; `solve`, `root_near`, `solve_system` and `solve_ode` give answers that know theirs.
- **New — several results from one compiled function,** `compile((&weight, &energy), (&m, &g, &h))`, with the kinds of
  all arguments and results checked by the compiler.
- **New — vectors and matrices with units.**  `Vector3::<Torque<f64>>::of(arm.cross(&load))`, and `QuantityMatrix` with a
  dimension for each row and each column, for Jacobians and systems of mixed equations.
- **New — measurements.**  `fit_line` gives slope and intercept as quantities with their standard errors; `plot_svg`,
  `plot_text` and `plot_tikz` write the unit on each axis.
- **New — C and Rust functions with their units,** `to_c_fn` and `to_rust_fn`.  In `CodegenOptions` a unit is a unit now and
  no text: `.with_units(UnitAnnotation::Uom)`, `.param_unit("V", VOLT)`.
- **Fixed — generated code with an argument named `t0`** computed wrong values, in Rust, Python, NumPy and Julia.
- **Breaking — functions at the edge of their domain.**  `uppergamma(y, 0)`, `polylog(y, 1)` and `betainc(y, b, 0, 1)` were
  `Gamma(y)`, `zeta(y)` and `B(y, b)` for every `y`, although the integral or the series diverges for some.  They keep
  their form unless `y` is declared so that the value is right.
- **Behaviour — definite integrals with a condition.**  `1/(x^2 + a^2)` from 0 to 1 for a real `a` is
  `Piecewise(atan(1/a)/a if a != 0, …)`; it was refused.  Declare `a` positive to get `atan(1/a)/a` alone.
- **Fixed — `solve`.**  Poles, and `ln(0)` written with a square root, are no longer among the roots; `c^x = c^d` gives `d`
  for a negative `c` too; `x^(3/2) = c^(3/2)` gives every root or an error with the conditions.
- **Fixed — antiderivatives.**  That of `sqrt(1 - x)*sqrt(1 + x)` fell by `pi` at `x = 1`.

## 0.64

- **New — quantities from text, files and tables.**  `"90 km/h".parse::<Velocity<f64>>()` reads a quantity and checks
  its kind; a settings file may say `timeout = "5 min"`; a `Table` takes the units from its headers, `distance [km]`.
  `AnyQuantity` and `AnyUnit` hold what is known only when the program runs.  Doubtful names such as `ton` are refused
  with the choices.  This layer is experimental.  See [Physical Quantities](./guide/quantities.md#quantities-from-text).
- **New — checking formulas.**  `check_formulas` and `dimension_of` find the dimension of a formula from its symbols, and
  an error quotes the two terms that do not fit.
- **Breaking — NaN in files.**  Writing a quantity that is NaN or infinite to JSON is an error; 0.63 wrote `null`, which
  could not be read back.  TOML's `nan` and `inf` are refused too.  Use `Option<Length<f64>>` for a value that can be
  missing.
- **Breaking — a declared letter is the symbol.**  With a current `i` declared, `ctx.parse("R*i^2")` was computed with the
  imaginary unit: −10 W for 40 W.  A name declared with a dimension is that symbol now, also `E`, `e` and `I`.
- **Breaking, small.**  `abs()` of a temperature does not compile, and the grain is written `grain`, not `gr`.
- **Fixed — certificates.**  Five provers "proved" `z^2 >= 0` for an imaginary `z`, and a certificate for all reals could
  be put together from two halves of one side.  Both are refused.  The JSON of a certificate keeps what is declared
  about its symbols.
- **Breaking — `solve` with a parameter.**  A root that fails for values the declarations allow is left out:
  `ln(a*x) + ln(x) = 1` for a positive `a` had a second root at which the left side is `1 + 2*pi*I`.  Without a
  declaration of `a` the call is an error that names the roots and their conditions.  Declare the parameters, or
  call `solve_as_set`.  Real roots through the second branch of Lambert W are no longer lost.
- **Breaking — impossible laws.**  `Distribution::normal(0, -1)` gives `nan` and errors, no numbers.
- **Breaking — conditions.**  The closed form of the sum of `1/(k + a)` carries the condition `a > 0`, and
  `sqrt(x) + 1 > sqrt(x)` is undecided unless `x` is known to be nonnegative.  Declare such symbols positive.
- **Behaviour — antiderivatives for negative `x`.**  `integrate` of `sqrt(x^3)` is `2/5*x*sqrt(x^3)`; `2/5*x^(5/2)` has the
  wrong sign for `x < 0`.  For a variable declared positive the short form stays.  `ln(abs(u))` is `ln(u)` where `u` is
  not real everywhere: `ln(x + sqrt(x^2 - 9))` for `1/sqrt(x^2 - 9)`.  Such a form can be complex where `u < 0`; use
  `integrate_definite` for a value.
- **Behaviour — printing always ends.**  A formula of more than 10,000,000 nodes written out is described, not printed,
  and `to_json` refuses it.
- **New — differential equations as in a textbook.**  The unknown may be written `y(x)`, and a parameter named `C1` is no
  longer taken for the integration constant.
- **Fixed.**  `besselj(0, x)` over `[0, oo)` has its value, 1; Bessel functions of an order next to a negative integer print
  right digits; very small numeric integrals are no longer 0.

## 0.63

- **New — typed physical quantities.**  With `symplex::quantities` a length plus a time does not compile, a
  product knows its dimension, and a result is read in the unit you want.  It works for `f64` (`Force<f64>`) and
  for formulas (`Force`).  The chapter [Physical Quantities](./guide/quantities.md) is the introduction.  It
  replaces `symplex::units`, which is gone since 0.65 ([how to move a program](./guide/units.md)).
- **New — a symbol remembers its dimension.**  With the new module a `T` declared as a time cannot be
  declared as a temperature in the same context: that is an error.
- **Breaking — reading JSON declares facts.**  The JSON of an expression carries what is declared about its symbols,
  and `Context::from_json` adds it to the context.  A document that contradicts the context is refused with an
  error.  Read documents from elsewhere into a context of their own.
- **Behaviour — refused instead of wrong.**  `solve_system_ex` returns a list of more than 512 solutions only when it is
  proved complete; two large systems had lost some or all of theirs.  `matrix_log` refuses a matrix with an eigenvalue
  that is not proved nonzero, and `fglm` returns `None` instead of using 12 GB of memory.
- **Fixed.**  Eigenvectors are no longer divided by something that is 0 on the declared domain, such as a sine that
  vanishes for every integer; Z-transforms have the right power for shifts beyond 2^63; a parameter may have the name of
  one of the library's helpers.

## 0.62

- **Breaking — no reserved names in the macros.**  In `expr!`, `eq!`, `matrix!` and `dim!` a name is the Rust
  variable of that name.  Up to 0.61 `E`, `I`, `pi` and `oo` were the constants even when a variable of
  that name was in scope: `expr!(ctx, E - I*R)` with a voltage `E` and a current `I` computed with e and i.  A program
  that meant the constant binds it first: `let pi = ctx.pi();`.
- **Breaking — a second declaration of a symbol only adds facts.**  A name declared `Integer` and later `Real`
  stays an integer; a contradiction is an error.  Formulas built earlier therefore stay true.
- **Breaking — "not commutative" and five more properties are gone.**  Nothing read them: `A*B - B*A` was 0
  whatever was declared.  symplex has no non-commutative symbols, and says so now.
- **Breaking — units.**  `dim!` refuses `sin(length)`, `exp(mass)`, `ln(mass/length)` and every root it cannot
  track, and computes the roots it can; a quantity is no longer multiplied by an expression without a unit.
- **Behaviour — `0^y` and step functions.**  `0*0^y`, `0^y - 0^y`, `Heaviside(y)/Heaviside(y)` and `floor(y)^2/floor(y)` carry
  the condition under which they have a value; they were `0`, `0`, `1` and `floor(y)` for every `y`.
- **Behaviour — comparisons.**  An order relation with a side that is proved not real is false.
- **Behaviour — budgets.**  A `Budget` also stops numeric evaluation, numeric integrals, quantiles, root finders
  and minimizers, with an error, never with fewer digits.
- **New.**  `Symbol` (a variable as a type), `Truth` (true, false or unknown), `Found` (a list that says whether it is
  complete), and `SymplexError::kind()`.  The library's own functions still return what they returned; the
  next releases move them onto these types.
- **Fixed.**  Zero is recognised in `gamma(x + 1) - x*gamma(x)`, `asin(x) + acos(x) - pi/2` and their relatives, and
  `atanh(x)/x` and `elliptic_k(x)` have their numeric integrals over `[0, 1]` again.

## 0.61


- **Fixed — numeric integrals.**  `integrate_numeric`, `integrate_numeric_decimal` and `eval_f64` of an
  integral could miss a part of the integrand and return the rest: the density of two normal laws 64
  apart gave `0.5`.  They now find where the integrand has its mass, look there, and refuse where they
  cannot.
- **Behaviour — an estimate decides nothing.**  `is_zero` and `equals` of an expression that holds an
  unevaluated integral are `None`.  Some integrals that had a value are refused.
- **Behaviour — `ExprTree` implements `Drop`.**  A field can no longer be moved out of an owned tree by a
  pattern (compiler error E0509): match on a reference and clone what you keep.  In return, dropping,
  cloning and comparing a tree of millions of levels no longer overflows the stack.
- **Behaviour — answers with a condition.**  A sum or product from a symbolic lower limit carries the
  condition under which its closed form holds: `Σ_{k=m}^{n} k·k!` was `(n + 1)! − m!`, undefined for the
  empty sum at `m = −3, n = −4`, and is a `Piecewise` with `m ≥ 0`; `Π_{k=m}^{n} k` was `0` at `m = n =
  −6` (it is −6).  `try_summation` returns an error that names the condition.  Declare `m` a positive
  integer for the plain form.  A limit that is a value only where a function is off its poles has that
  condition too: `limit(x*gamma(floor(y) - 3), x, 0)` was `0` and is `Piecewise(0 if floor(y) - 3 > 0)`.
- **Behaviour — matrices.**  `is_diagonalizable` is `Some(false)` only when no value of the symbols makes
  the matrix diagonalizable: `[[1, x], [0, 1]]`, the identity at `x = 0`, was `Some(false)` and is `None`.
- **Behaviour — inequalities.**  A constant that is not real no longer passes unseen: `t + acos(2) > 2*t +
  acos(2)` was `(-oo, 0)` and is `EmptySet`.  `±oo` has a sign: `abs(t) - oo < 0` was `EmptySet` and is
  `(-oo, oo)`.  Where it is not decided whether a side is real, the inequality is refused.
- **Behaviour — distributions.**  A density is 0 at a number outside the support (`Exponential(2)` had
  `2·e²` at `−1`), and the support of a law that is a point mass is that point (`Bernoulli(1)`: 1).
- **Behaviour — `solve` at high degree.**  `solve(x^3000 + x + 1)` did not return in ten minutes and
  takes 0.03 s.  Above degree 1,000 a polynomial is no longer factored completely, and `nroots` is an
  error beyond degree 1,250 or so.
- **Fixed — issue #10.**  `1/(a*x + b*(1 - x))^2` over `[0, 1]`, with `a` and `b` both declared positive or
  both negative, was left unevaluated and is `1/(a*b)`; the same for other linear denominators whose
  declared signs rule out a pole.
- **Fixed — calls that did not return.**  `eigenvects` and `diagonalize` of matrices with `π`, `e` or `ln 2`
  in their entries, and `is_routh_stable` with poles very close to the imaginary axis.
- **New — a budget for any call.**  `Budget::work(units).run(|| …)`, a `CancelToken` that another thread
  can cancel, and `Context::set_budget`.  In this release only symbolic integration stops; every other
  operation is counted and runs to its end.  See
  [Key Concepts](./getting-started/key-concepts.md#a-budget-for-a-call).
- **New — `symplex::num`.**  `Integer`, `Rational`, `Decimal` and `Complex64`, the library's own number
  types.  Nothing in the library takes or returns them yet.  See
  [Number Theory](./guide/number-theory.md#the-librarys-own-number-types).

## 0.60.1

A release of fixes; no public signature changed.

- **Behaviour — matrices.**  An entry that is zero without looking it (`sin(1)^2 + cos(1)^2 - 1`) is no
  longer taken for a pivot.  `inv`, `lu`, `solve`, `eigenvects` and others return an error where an entry
  can be proved neither zero nor non-zero; `rank`, `rref` and `nullspace` keep the generic reading and say
  so.  `is_diagonalizable` is `None` for `[[1, 1], [0, x]]` (it is false at `x = 1`).
- **Behaviour — limits.**  The two one-sided limits at a jump, left unevaluated, are different expressions
  and print their side; they used to be equal.
- **Behaviour — small ones.**  `args()` of a relation is empty (its sides are `as_ex().args()`), and
  `eval_decimal(0)` is an error.
- **New.**  `Context::clear_numeric_cache`, `Ex::inverse_mellin_transform_in_strip`,
  `groebner::try_groebner_basis`.
- **Faster.**  `eval_decimal` keeps π, e, ln 2 and ln 10 between calls: π to ten million digits takes 50 s
  instead of 115 s, a second request 10.5 s.  Many quantiles of discrete distributions take milliseconds
  instead of seconds.
- **Still wrong.**  A numeric integral can miss a part of its integrand and return the rest, estimated, with
  a checked error: see
  [Known limitations](./reference/known-limitations.md).

## 0.60

- **Behaviour — digits next to a zero.**  `eval_decimal` and `eval_f64` printed wrong trailing
  digits for a Bessel `J`, `Y` or `I` function, an Airy function, `Ci`, `Chi`, `li` or an orthogonal
  polynomial of a large degree when the argument is exactly representable and lies next to a zero of
  the function: `besselj(0, 164953124686495525949401102535850027511/2^121)` at 16 digits was
  `1.072899793541053e-38` and is `1.072899793541027e-38`.  The digits printed there are now covered
  by an absolute error bound; no value became a refusal, and values away from zeros are unchanged.
- **Behaviour — transforms and bound variables.**  A variable that is bound inside the expression —
  the index of a `Sum` or `Product`, the variable of a definite `Integral` or of a `Limit` — is not
  the transform variable.  The Laplace, Fourier and Mellin transforms (and the inverse Fourier
  transform) returned wrong results for such inputs, because they rewrote step functions inside the
  bound part: `laplace(Sum(Heaviside(t + 1), t, -3, 3)*sin(3*t), t, s)` was `21/(s^2 + 9)` and is
  `3*Sum(H(t + 1), t=-3..3)/(s^2 + 9)` (the sum is 9/2);
  `mellin_transform(Sum(Heaviside(x + 1), x, -3, 3)*exp(-x), x, s)` was `7*Gamma(s)` and is
  `9/2*Gamma(s)`.  A `RootOf` in the transform variable is a constant of the Fourier and Mellin
  transforms (it was refused).  The Z transform and the inverse Laplace and Z transforms were
  right, and a sum over another index is transformed term by term as before.  See
  [Transforms](./guide/transforms.md#a-variable-bound-inside-the-expression).
- **Behaviour — limits.**  A function that stands at a pole and has no value there — `expint(1, 0)`,
  `uppergamma(0, 0)` — is not a factor of a limit: `limit(x^2*expint(1, 0), x, 0)` was `0` and
  `limit(expint(1, 0)/x, x, oo)` was `0`; both are refused (an unevaluated `Limit`; `try_limit`
  gives the reason "a part of the expression has no value at any point").  The same holds where a
  step function puts the function at its pole near the point (`x^2*expint(1, Heaviside(x - 1))` at
  0).  A limit whose value is right except where a parameter puts a function at a pole carries the
  condition: `limit((y - x)/expint(1, y), x, 0)` is `Piecewise(y/expint(1, y) if y != 0)`.  The
  infinities the constructors fold are unchanged (`x^2*besselk(0, 0)` at 0 is `oo`).
- **Behaviour — subsets of the reals.**  `SetEx::is_subset` / `is_superset` against the real line
  (or any set that evaluates to it) answered `Some(true)` whatever the set held.  The members must
  now be proved real: `{I}`, the solution set `{2nπi}` of `exp(x) = 1` and `UniversalSet` are not
  subsets of `reals` (`Some(false)`), and `{x}` for a symbol without assumptions is `None`.
- **Behaviour — sets and members that are not real.**  A set of real numbers (an interval, the real
  line) contained, absorbed or removed elements that are not real: `{I}.difference(reals)` was
  `EmptySet` and is `{I}`, `({I} ∪ reals).simplify()` was `(-oo, oo)` and is `(-oo, oo) ∪ {I}`, and
  `(abs(t) + I).try_solve_gt(t)` was `(-I, oo) ∪ (-oo, I)` and is `EmptySet`.  An element must now
  be proved real; where it is not known to be real (a symbol without assumptions) the set expression
  stays as it is, and `UniversalSet` is no longer taken for the real line (`UniversalSet \ {0}`
  stays).
- **Behaviour — eigenvalues and stability.**  `Matrix::eigenvals` (and `eigenvects`, `diagonalize`,
  `StateSpace::poles`) returned only the eigenvalues it had found when a factor of the
  characteristic polynomial had no roots in closed form; now the list is complete or the call is an
  error that names the eigenvalues found (`StateSpace::poles` is empty, the new `try_poles` gives
  the error), and a matrix of rational numbers always gets its whole spectrum, with `RootOf`
  eigenvalues.  `StateSpace::is_stable` and `is_routh_stable` decide from proved signs: a system
  with the pole `-exp(-1000)` was called unstable and is stable, and `is_routh_stable` is `None`
  where a coefficient with symbols is not proved real (a symbol without assumptions may be complex:
  declare it real).
- **Faster.**  `series(atanh(pi^x + x^(3/2)), x, 1, 4)` — the slow input of the nightly fuzzing that
  0.59 listed as open — takes about a millisecond instead of 1.8 s in a release build, and the same
  series to order 12 or 20, refused before, is expanded.
- For contributors: the eight largest source files are split into a parent and child modules (no
  public path changed), and the printers, the parser and the sort key read function names from the
  one table of functions (`Func`).  See `CONTRIBUTING.md`.

## 0.59

- **Behaviour — powers of 0.**  `0^y` with a symbolic exponent is 0 for `re y > 0`, 1 at `y = 0` and
  `zoo` for `re y < 0`, and results keep that case distinction: `0^y·0^(−y)` was `1` and is
  `Piecewise((1, y = 0), (nan, True))`; `0/H(y)`, `0/floor(y)` and `zoo·0^y` are `Piecewise`s (they
  were `0`, `0` and `zoo`); `limit(x/0^y, x, 0)` was 0 and is `Piecewise((0, re(y) < 0 ∨ y = 0))`.
- **Behaviour — folds and limits.**  `lowergamma(s, 0)` folds to 0 only where `re s > 0` is known
  (declare the symbol positive for the old value); `limit(KroneckerDelta(1, x + 1), x, 0)` is 0 (was
  1); an infinite limit whose direction depends on a parameter keeps its finite part, and the
  two-sided limit is refused where the two sides differ in it.
- **Behaviour — sizes are bounded.**  Calls that aborted the process or did not return are refused:
  `FormalPowerSeries::coefficients(n)` returns an empty list beyond `n = 2¹⁴ + 1`, and
  `ntheory::fibonacci`/`lucas` return 0 beyond `|n| = 2²⁷`.  Each such function has a new `try_`
  twin that reports the refusal (`try_coefficients`, `try_fibonacci`, `try_lucas`, `try_primorial`,
  `try_primorial_up_to`, `discrete::try_convolution_cyclic`).  `Context::from_tree` no longer
  overflows the stack on a deeply nested tree.
- **Behaviour — numerical evaluation.**  A real or imaginary part that is certainly not 0 is refused
  rather than dropped when it lies below the exponent range: `1 + i·exp(−10¹⁰)` printed `1` and is
  now `SymplexError::Unevaluable`.  (Some such parts are still dropped; see
  [Known Limitations](./reference/known-limitations.md).)
- New values: `evalf` of long sums whose terms peak far from their ends (the entropy of
  `Binomial(10⁵, 13/100)`), densities of `F` and Student t with huge degrees of freedom, integrals
  of rational functions of `c^x` for a complex `c`, `singularities` of a solution family with a
  complex step.
- The repository has a `SECURITY.md` (how to report an input that crashes or hangs the parsers or
  the JSON import), and all four crates are `#![forbid(unsafe_code)]`.

## 0.50 – 0.58

- **0.58.**  *Behaviour:* a value that is infinite is the new error variant
  `SymplexError::Infinite` (`eval_decimal` of `expint(1, 0)`, `elliptic_k(1)` was `Unevaluable`),
  and `solve` no longer claims roots at an infinite value; `Max`/`Min` of a non-real argument is
  `nan`; zero-variance errors in the hypothesis tests, effect sizes and reliability coefficients are
  `DegenerateData { kind: ZeroVariance }` (they were `InvalidArgument`).  Lengths read from the
  input are bounded before they size an allocation.
- **0.57.**  *Behaviour:* degenerate data in the statistical models (rank-deficient designs,
  separation, constant responses, zero-variance groups, no events) returns the new `DegenerateData`
  (it was `InvalidArgument` or `ComputationFailed`); the `try_` constructors of the distributions
  reject non-finite, non-real and irrational invalid parameters.  Every family, test and model was
  compared with scipy, statsmodels and mpmath, and a nightly workflow keeps comparing them.
- **0.56.**  *Behaviour:* reversed limits of a finite product follow Karr's convention, like sums;
  `Max`/`Min` read their arguments as real; a fold written for `±∞` no longer fires at `zoo`.
  `Distribution::transformed` answers the monotone maps it refused (`ln X`, `√X`, `atan X`).
- **0.55.**  *Behaviour:* a finite sum's closed form holds for every integer value of a symbolic
  bound or comes with its condition (`Σ_{k=0}^{n} C(n, k) = 2ⁿ` was `1/2` at `n = −1`); reversed
  limits follow Karr's convention, as SymPy's do.
- **0.54.**  *Behaviour:* a symbol whose assumptions pin it to one value is that value (even and
  prime: 2); infinite sums with a symbolic ratio return their closed form under its exact
  convergence condition; `compile` refuses a constant now known not to be real.
- **0.53.**  *Behaviour:* an answer is a claim that must hold for every value it covers.  A root
  that holds only for some values of a parameter comes with its exact condition (`solve_as_set`)
  instead of being returned as if it always held; a quotient whose denominator vanishes identically
  is `nan`; a non-real value is never printed or returned as its real part.
- **0.52.**  *Behaviour:* the poles of `tan` are not roots; an equation `c = 0` for a constant `c`
  not proved nonzero is refused instead of answered "no solution"; unions of real intervals are
  ordered ascending.
- **0.51.**  *Behaviour:* inverting a principal power needs the right-hand side in its range (roots
  outside it were returned); `DiracDelta` of a non-real argument has no value.
- **0.50.**  *Behaviour:* the solvers work over the declared domain of the unknown everywhere
  (`solve_general` gives complex families; parameters may be complex); the Bernoulli numbers use
  `B₁ = +1/2`; `Context::apply` with a built-in name builds the built-in function.  Rust and C emit
  the exponential and trigonometric integrals; `compile` handles the complete elliptic integrals.

## 0.40 – 0.49

- **0.49.**  *Breaking:* expression identifiers have no order (`ExprId` no longer implements
  `Ord`); `SymplexError` gains `BudgetExhausted`, `ExpressionSwell` and `NotDiagonalizable`, so
  errors are told apart by variant (same messages as before).  *Behaviour:* `solve` reports partial
  answers as failures — `ComputationFailed` naming the roots found, where it returned them as if
  they were all; `solve_as_set` returns them ∪ a `ConditionSet`.
- **0.48.**  *Behaviour:* `solve` returns the complex roots of an unknown with no assumptions
  (`eˣ + 1 = 0` → `[iπ]`; it said "no real solutions").  New: formal power series of `√x·eˣ`-type
  functions, infinite sums that are polylogarithms, `compile()` of `Si`, `Ci`, `Ei`, `li`, `Shi`,
  `Chi`, `erfi` and the Fresnel integrals.
- **0.47.**  *Behaviour:* decimal exponents in literals — `1e-05`, `2.5E3` parse as the numbers
  they denote (`1e-05` was read as `1·e − 5`); numbers for divergent integrals are gone
  (`∫_{−∞}^{∞} |x|/((x² + 1)π) dx` was 225.93).
- **0.46.**  *Behaviour:* `eval`, `equals`, the `is_*` queries, `sign` and `solve` give the same
  answer about the same constant; mixtures with overlapping supports no longer count the overlap
  twice, and divergent expectations no longer come out finite.  Improper integrals of rational
  functions times `cos`, `sin` or `ln` by residues.
- **0.45.**  *Behaviour:* wrong roots removed — roots on the boundary of a declared domain (a root
  equal to 0 for a positive unknown), non-real members of real solution sets.  `evalf` evaluates
  the exponential integrals, incomplete gamma, Bessel, Airy and Fresnel functions at complex
  arguments with proven error bounds.
- **0.44.**  *Behaviour:* `integrate_numeric` no longer returns a value beyond its tolerance with a
  tiny error estimate (`∫₀¹ dx/√(1 − x)` was 1.99999999); `(−1)^q` and `i^q` reduce their exponent
  when built.
- **0.43.**  *Behaviour:* solvers answer over the declared domain of the unknown: for a positive
  `x`, `x² − 4 = 0` gave `[2, −2]`; for an integer `m`, `2m − 3 = 0` gave `[3/2]`.  Trigonometric
  values at rational multiples of π are radicals (`cos(π/5) = (1 + √5)/4`).  Definite integrals
  evaluate to any number of digits by tanh-sinh quadrature.
- **0.42.**  *Behaviour:* limits of complex-valued functions keep finite imaginary parts
  (`limit(ln(−x), x, oo)` was `oo`, it is `oo + iπ`); functions and powers whose value follows from
  the assumptions on their symbols fold when built (`sin(πn)` for an integer `n`), so such a `0/0`
  no longer comes out `0`.
- **0.41.**  *Behaviour:* `Ex::diff` with respect to something other than a symbol no longer
  returns `0`; `oo + I` is no longer `oo`; `brent_root` and `bisect` refuse a sign change through a
  pole.
- **0.40.**  *Behaviour:* `solve_as_set` returns the whole solution set, periodic families as image
  sets (`sin x = 0` was `{0, π}`, now `{nπ : n ∈ ℤ}`); moments and generating functions of
  distributions are the true values (`Exponential(1).mgf(2)` was `−1`); number theory refuses
  instead of hanging or aborting.  The public `ExprTree` enum gained a variant.

## 0.30 – 0.39

- **0.39.**  *Behaviour:* `solve` no longer claims "no solution" where another branch solves the
  equation (`tan(x)/x`) and no longer returns poles of rational equations; `solve_as_set` returns a
  `ConditionSet` instead of an empty set when it merely found nothing.
- **0.38.**  *Behaviour:* antiderivatives are continuous where the integrand is: answers through
  `tan(x/2)` and `tan x` carry a `floor` term (`∫ dx/(2 + cos x)` dropped by `2π/√3` at every odd
  multiple of π); `ldl` and `cholesky` refuse a matrix whose symmetry cannot be decided.
- **0.37.**  *Behaviour:* `binomial`, `rising_factorial`, `falling_factorial` and `factorial2` fold
  at negative and rational arguments as SymPy 1.14 does (`binomial(−1, 3) = −1`).  The integrator
  finds 65% more antiderivatives of the Rubi suite.
- **0.36.**  *Behaviour:* `solve` no longer returns part of the roots of a product; `cholesky` and
  `ldl` accept Hermitian matrices.
- **0.35.**  *Behaviour:* a value that cancelled to zero at the working precision is no longer
  printed `0` when a term that is not zero was lost in the cancellation
  (`sin²1 + cos²1 − 1 + e^(−10¹⁰)`).
- **0.34.**  *Behaviour:* numbers too small for the exponent range are no longer printed as `0`
  when they are differences of such numbers; more expressions that are undefined everywhere stay
  undefined.
- **0.33.**  *Behaviour:* `Matrix::norm()` sums `|aᵢⱼ|²` (right for complex entries); expressions
  that are undefined everywhere stay undefined under `expand`, `simplify` and canonicalisation.
- **0.32.**  *Behaviour:* `eval_decimal` refuses a nonzero value below the exponent range instead of
  printing `0`; `qr` and `gram_schmidt` use the Hermitian inner product.
- **0.31.**  *Behaviour:* in integration the variable is real and a parameter is what its
  assumptions say, so an unassumed one may be complex: `∫ dx/(a·x + 1)` is `ln(a·x + 1)/a` (it was
  `ln|a·x + 1|/a`); `solve` rejects any candidate with a certified nonzero residual.
- **0.30.**  *Breaking:* `ode::OdeResult` has a new public field `branches`.  *Behaviour:* compiled
  and emitted code have a single rule — evalf's value, or `NaN` where that value is not real
  (`x^(p/q)` of a negative `x` is `NaN`; the real root is `real_root`); `series` is the real
  asymptotic expansion; singular constants fold when they are built.

## 0.23 – 0.29

- **0.29.**  *Breaking:* the `Matrix` and `ExactMatrix` constructors (`zeros`, `identity`,
  `from_fn`, …) return `Result` where they panicked; `Context::symbol_with`, `Ex::assume` and
  `Ex::refine_with` return `Result`; `StateSpace`'s fields are private.
- **0.28.**  *Behaviour:* far tails of the symbolic distributions keep their digits (a tail built as
  `1 − F` cancelled to `0`).  No signature changed.
- **0.27.**  *Behaviour:* `bonferroni` and `holm` decide rejection by `p ≤ α/m`, as statsmodels
  does; the first differential tests of `stats::hypothesis` and `numdist` against scipy, statsmodels
  and mpmath.
- **0.26.**  *Behaviour:* `eval_decimal`, `eval_f64` and `eval_complex64` return
  `PrecisionExhausted` when the digits cannot be certified; such a value used to be noise.  Every
  sub-expression carries an error bound.
- **0.25.**  *Behaviour:* `expand` leaves an expansion of more than 1,000,000 terms unexpanded; the
  logarithmic part of a rational integral is the full Lazard–Rioboo–Trager algorithm, so no
  integrand of the Rubi suite exhausts memory.
- **0.24.**  `rubi-harness/` runs `integrate` on the 72,254 integrands of the Rubi suite and judges
  every answer by differentiation; the 76 wrong answers it found in 0.23 are fixed.
- **0.23.**  *Behaviour — one domain model:* a symbol without assumptions may be complex and every
  function takes its principal branch, now everywhere: `expand_log` and `log_combine` apply only
  identities that hold, `simplify` no longer combines `ln x + ln y` into `ln(xy)` without
  assumptions, and `eval` takes the principal root of a negative number.  See
  [The Domain Model](./getting-started/key-concepts.md#the-domain-model).

## 0.14 – 0.22

- **0.22** (0.22.0 – 0.22.3).  *Breaking:* the 0.18 transitional re-exports in `stats` are removed;
  use the names' homes.  The Rust blocks of `README.md` and of this book compile and run as
  doctests (0.22.0); five cargo-fuzz targets check properties nightly (0.22.3).
- **0.21.**  *Breaking:* `MultiPoly::mul`/`pow` assert on `u32` exponent overflow.  Duplicated
  kernels are merged into shared ones, with measured speed-ups from 6× to 1 000×.
- **0.20.**  Multinomial and ordinal logistic regression, Bayesian rater models (MAP Dawid–Skene,
  MACE).
- **0.19.**  *Breaking:* `Sprt` decisions are sticky.  New: Cox proportional hazards (`stats::cox`).
- **0.18.**  The statistics module gets one rule for what lives where; every moved item keeps a
  re-export at its old path for this release (removed in 0.22).
- **0.17** (0.17.0 – 0.17.2).  *Breaking:* complex `f64` values are `num_complex::Complex64`
  instead of `(re, im)` pairs.  New: factorial and repeated-measures ANOVA with post-hoc tests.
- **0.16.**  *Breaking:* matrix decompositions return structs that state their identity
  (`Qr { q, r }`, `Ldl { l, d }`), the extended-gcd routines share `ExtendedGcd { gcd, x, y }`,
  `solve_ode_ivp` takes `InitialCondition { order, x, value }`.
- **0.15.**  *Breaking:* tuples whose positions share a type are replaced on the public surface by
  structs with named fields: `Interval<T>` with its kind (`[a, b]`, `(a, b)`, …), `Bounds<Q>` for
  LP variable bounds.
- **0.14.**  Additive over 0.13: reliability and item analysis, exact least squares and logistic
  regression, SPRT, information measures, survival analysis, the multivariate normal, PCA and order
  statistics (see [What's New in 0.13 / 0.14](./whats-new-0.13.md)).
