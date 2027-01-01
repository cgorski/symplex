# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Until 1.0, minor releases may contain breaking changes; they are listed first.

## [Unreleased]

## [0.66.0] - 2027-01-01

Every number in the interface has a type of the library's own, `Integer`, `Rational` or `Complex64`,
and a script rewrites the programs that used `num_bigint` and `num_rational`.  A first round of
audits went through certificates and linear programs, compiled and generated code, the parser and
the printers, and number theory, and what it found is repaired: `floor(x/49)` was 0 at 49 in compiled code, a
symbol `i` was read back as the imaginary unit, and a certificate that had been altered could pass
for a proof.  Definite integrals with a quadratic denominator or a root in a letter have values now.

`symplex-macros` is still 0.5.0.

### Breaking

- **`BigInt` is `Integer`, `Ratio<BigInt>` and `BigRational` are `Rational`, in every function,
  field and trait.**  `symplex::{num_bigint, num_rational, num_traits, num_integer,
  num_complex}` are gone.  What to do: `python3 scripts/codemod/codemod.py numbers DIR` shows
  what it would rewrite in a program and lists what it leaves to you; with `--apply` it writes the files.
  The page [Numbers](book/src/guide/numbers.md) has the way in and out for a program that uses
  `num-bigint` itself.

  | Before | Now |
  |---|---|
  | `BigInt`, `Ratio<BigInt>`, `BigRational` | `Integer`, `Rational`, `Rational` |
  | `use num_traits::{Zero, One, Signed, ToPrimitive};` | nothing: `is_zero`, `abs`, `to_i64` … are methods |
  | `Ratio::new(a, b)`, a panic for `b = 0` | `Rational::new(a, b)?`; `q(1, 3)` for literals |
  | `q.to_f64().unwrap()` | `q.to_f64()` |
  | `q.recip()`, `q.pow(-2)`, a panic for 0 | `q.recip()?`, `q.checked_pow(-2)?`; `q.pow(2)` takes a `u32` |
  | `q.floor().to_integer()`, `q.to_integer()` | `q.floor()`, `q.trunc()`, each an `Integer` |
  | `ctx.from_bigint(n)`, `from_u64`, `from_i128` | `ctx.from_integer(n)` |
  | `ctx.from_ratio(q)` | `ctx.from_rational(q)` |
  | `e.as_bigint()`, `e.as_ratio_parts()` | `e.as_integer()`, `e.as_rational()` |
  | `Matrix::from_ratio`, `from_bigint`, `to_bigint_rows` | `Matrix::from_rational_rows`, `from_integer_rows`, `to_integer_rows` |
  | `lll(m, Rational64::new(3, 4))`, `LLL_DEFAULT_DELTA` | `lll(m, &q(3, 4))`, `lll_default()` |
  | `num_complex::Complex64`: `Complex64::i()`, `powu`, `inv()` | `symplex::num::Complex64`: `Complex64::I`, `powi`, `1.0 / z` |
  | `poly.powmod_big(&BigUint, &m)` | `poly.powmod_big(&Integer, &m)?`, an error for a negative exponent |

  `{:?}` of a fraction prints `3/2`, no longer `Ratio { numer: 3, denom: 2 }`.  A fraction with a zero
  denominator does not exist; `Ratio::new_raw(1, 0)` went into an expression as `zoo`.
- **`to_tree()` returns a `Result`:** write `e.to_tree()?`.  A formula that shares its parts many times over has no
  tree of a size that fits in memory; the call did not return, and is an error above 10,000,000
  nodes now.  An `ExprTree` of more than 1,000 levels is an error of `serde`; it could end the
  program.  `to_json` writes a formula of any depth.
- **A symbol whose name reads as something else prints in quotes,** `'i'^2 + 1`.  It concerns `i`, `e`, `E`, `I`, `pi`, the
  names of functions, and names like `x y`.  A program that takes the name of a symbol from its text
  writes `x.as_symbol()?.name()` in the place of `x.to_string()`, for example for the arguments of `compile`.  In a context
  that has such a symbol a typed `i` is refused with both spellings; without one it is the constant, as before.
- **The parser refuses texts with two readings** and says what to write: `sin x` (in `parse`), `sin^-1(x)`, `1 000`, `2 1/2`,
  `1_000`, `0x10`, `!!!`, sentences.  `5!!` is the double factorial, 15; it was `120!`.  `w(x)`, `b(x, y)` and `c(n, k)`
  are functions of your own; Lambert's function is `W(x)`, the beta function `B(x, y)`, the binomial coefficient `C(n, k)`.
  `Li(x)`, `si(x)` and `chi(x)` are refused: `li(x) - li(2)`, `Si(x)`, `Chi(x)`.
- **An error of the parser is of the kind `Syntax`,** no longer `ComputationFailed`, and has a `position()`.
- **`to_rust_fn` and `to_c_fn` refuse a name that the language does not take:** `fn` in Rust, `double` in C, `a b`, a name
  twice, `sin` as an argument of a C function that calls it.  The text did not compile.
- **Bessel functions and orthogonal polynomials of an order beyond 10,000,000** are an error in compiled and generated
  code, where one call took seconds.  `eval_f64` has them.
- **`BoxCertificate::product(&term)` returns a `Result`.**  It left out a factor that it could not build, and did not return for a
  large power.  `HalfLineUnknown` has one more field, `nonnegative`.

### Added

- **`==` and `<` between `Integer`, `Rational` and every primitive integer,** on either side:
  `n == 3`, `0 < q`, `q == n`.  The other side of it: the compiler does not take the type of the
  right side from the left one any more; `n == text.parse().unwrap()` has to say
  `text.parse::<Integer>()`, and `n == 0.into()` is `n == 0`.
- `Integer`: `sqrt` and `nth_root` (`None` where there is no real root), `is_power_of_two`,
  `trailing_zeros`, `<<`, `>>`, `to_i8` … `to_u128`.
- `Complex64`: `exp`, `ln`, `sqrt`, `powi`, `powf`, `powc`, `from_polar`, the circular and
  hyperbolic functions and their inverses, with the values of `num-complex`.
- `From<&Integer>` for `Integer` and `Rational`, `From<&Rational>` for `Rational`: a function
  that takes `impl Into<Integer>` takes `&n`.
- **Definite integrals with a quadratic denominator** whose letters are declared positive: `1/(a*x^2 + b*(1 - x^2))` over
  `[0, 1]` is `atan(sqrt(b*(a - b))/b)/sqrt(b*(a - b))` for `a > b`, the same with `atanh` for `b > a`, and `1/b` for `a = b`, in
  one `Piecewise`.  `1/(x^2 + a*x + b)`, its square and numerators such as `x + 1` are found too.
- **The area of a quarter circle with a letter for its radius:** `sqrt(a^2 - x^2)` over `[0, a]` is `1/4*a^2*pi`.
- **Integrals of roots and logarithms that are not real on a part of the range:** `ln(x^2 - 1)` over `[0, 2]` is
  `3*ln(3) + pi*I - 4`.  This and the two before were refused.
- `is_integer`, `is_even`, `is_odd`, `is_prime`, `is_composite` answer for constants: `sqrt(2)` is no integer,
  `(1 + sqrt(2))^2 - 2*sqrt(2)` is one (it is 3), `factorial(20)` is even.  `is_rational` answers for sums and products of
  roots.  All were `None`.
- **The parser reads the signs of print:** `|x|`, `x²`, `√x`, `2·π·r`, `2πr`, `x ≤ 1` (in `parse_bool`), letters of every script; `sin^2(x)`, `n!!`,
  `log2`, `log10`; any name in quotes; and SymPy's `Sum(f, (k, 1, n))`, `Integral(f, (x, a, b))`, `Derivative(f, x, 2)`, `Piecewise((v, c), …)`,
  `Rational(1, 2)`, `Symbol('x')`.
- `to_mathml` writes `Series` and `DSolve` nodes.
- `stirling1(n, k)` and `stirling2(n, k)` for a `k` within 512 of a huge `n`: `stirling2(2^40, 2^40 - 2)` was refused.
- Two pages of the book are new or have a new part: [Numbers](book/src/guide/numbers.md), and names in quotes in
  [Code generation and printing](book/src/guide/code-generation.md).

### Fixed

Compiled and generated code:

- **A quotient that is whole was not whole.**  `floor(x/49)` at 49 was 0 everywhere, `floor(x/y)` at (49, 49) was 0 in Rust, and
  `sqrt(x/y - 1)` at (3, 3) was NaN in Rust and C: a quotient was a product with the rounded reciprocal.
  It is written as a division now, `x / y` for `x * y.powi(-1)`; the text of every such function changes, and its values
  in the last digits.
- **`sqrt(a*b - c*d)` was NaN in generated Rust and C where the products are equal,** or up to 5e-9, and the determinant of a singular
  matrix was not 0: a fused multiply-add rounded one product and not the other.  The C text of such a function tells clang
  not to fuse either, which it does by itself on 64-bit ARM.
- **`atan2(-y, x)` was -π at `y = 0`, `x < 0`,** in all back ends; it is π.
- **An argument called like a temporary of `cse`** gave wrong values: `3*__cse_0 + sin(__cse_0*x) + exp(__cse_0*x)` at (2, 0.5) was 1.0 compiled and
  14.3 in Rust; it is 9.5598.
- Lost digits: `loggamma(1.000000001)` was -5.772161639e-10, it is -5.772157118e-10; `x^3650` at 1.000137 lost
  three digits, `atanh(-0.9999999)` six, `factorial(127.26)` three, `binomial(1e-9, 100000)` was off by 0.4 %; `12!` in C was
  479001599.99999994.
- NaN for ∞ beyond the range of `f64` in Chebyshev, Legendre, Hermite and Laguerre polynomials, `fibonacci`,
  `lucas` and `bessely`: `chebyshev_t(5, 1e300)`.  `factorial2(1e15)` did not return.
- Text that did not compile: `F32` with a special function inside an elementary one, `Libm` with `sign(…)`, C with
  `checked_domain` and a shared logarithm.  A check of `checked_domain` fired for a branch that is not taken.
- `to_rust_fn` of a formula with 5,000 levels could end the program.

Certificates and linear programs:

- **`verify`, `from_data` and `from_json` accepted certificates that prove something false** when they had been altered after the
  proof: a square with imaginary coefficients (`-x^2 = (i*x)^2`, so `-x^2 >= 0`), bounds that are no real numbers, and, for
  polyhedra with a parameter, powers of `j` where `j` can be negative.  They are refused.  The certificates that the
  provers of the library return were right.
- A certificate file with a very large power is refused at once; reading it did not end.
- `prove_nonnegative_on_halfline` called `(x - 10)*(2*x - 21)` "non-negative by Sturm's theorem"; it is negative between 10 and
  10.5, and is refuted with a point.
- Degenerate linear programs could end with "pivot cap exceeded", as `prove_nonnegative_on_box` did for `1 - x*y` in degree 8
  on the unit square.  The simplex method breaks ties lexicographically now; degree 6 takes 128 pivots
  instead of 1,205.
- `Polytope::irredundant` kept duplicates and half-spaces that only touch the polytope, and refused a polyhedron without a vertex.
- `prove_sos` called `5*x^2*y/3 + 5*x^2*y^2` an invalid argument; it is "unknown, not a sum of squares".
- Lean text: a variable named like a hypothesis of the proof (`h0`) was hidden by it, `λ` and some words of Lean were not quoted, and a
  symbol with a `»` in its name could add a hypothesis to the theorem.

Texts:

- **A symbol called `i`, `e`, `sin` or `x y` was read back as something else:** `i^2 + 1` as `0`, `x y^2 + 1` as `x*y^2 + 1`.
- **Typed texts that silently meant something else:** `sin x` was `sin*x`, `sin^2(x)` was `x*sin^2`, `1 000 000` was `0`, `2 1/2` was `1`, `0x10` was
  `0`, `derivative of x^2` was a product of three symbols, `w(x, t)` Lambert's function, `Li(x)` was `li(x)`.
- **LaTeX and MathML:** `2*3^x` was `23^{x}`; the sum of `k + 1` was `\sum_{k=1}^{n} k + 1`; the square of a sum was the sum of the
  squares; `(a | b) & c` had no brackets; `(-1/2)!` was `-\frac{1}{2}!`; the universal set was the set of the reals.
- **`pretty`:** `x - y*(z + 1)` was `x - y·1 + z`; `(-1)^n` was `-1` with the exponent `n`.
- `to_latex`, `pretty` and `to_json` of a very deep formula ended the program with a stack overflow.

Elsewhere:

- `solve` gave the one root 0 for `sinh(x*stirling2(0, 8)) = 0`, where every `x` is one, and for `x*harmonic(-1) = 0`, which has none.  `zoo*stirling2(0, 8)` was
  `zoo` and `0*harmonic(-1)` was 0; both are `nan`, because the constant is 0 or infinite.
- `y' = sqrt(y)`, `y(0) = -1` had the solution `(x/2 + I)^2`, which solves the equation for `x >= 0` only.  Such problems are refused.
- `(I + exp(-3*10^9))^(-1)` printed `-i`, without its real part of 10^-1302883446.  Such a number is refused, with the reason.
- `eval` gives 1 for `sqrt(2)*sqrt(2*pi)/(2*sqrt(pi))`.
- Number theory: `is_probable_prime(n, 0)` was true for some composites between 2^64 and 3.3e24, such as
  590295961867981707253; `perfect_power(2^65537)` was `None`; `is_perfect_power` of 0, 1 and -1 was false; the
  continued fraction `[1; 2, 0]` had no value, it is 1; `convolution_cyclic` with an empty list was empty and has `n` zeros.

### Changed

- `prove_nonnegative_on_halfline` with a Pólya power of 2,000 takes 2.5 s instead of 37 s; powers above 10,000 are not tried.
- A sum of 2,000 terms is read in 5 ms instead of 1.6 s.
- The oldest `serde_json` is 1.0.25; the tests of the library did not compile with 1.0.0.
- LaTeX writes `\frac{7}{G}` for `7\frac{1}{G}`, `\frac{1}{6x}` for a fraction in a numerator, and the sign in front of the fraction.

### Known issues

Those of 0.65.0, 0.64.0, 0.63.0 and 0.62.0 below hold, except these, which are repaired: `to_tree` without a limit of size,
the one-sided solutions of `y' = sqrt(y)`, and the stack overflow of `to_json`.

New, or not listed before.  In compiled and generated code:

- A formula whose value exists although a part of it has none is NaN: `1/Gamma(x)` at -1, which is 0.  A comparison with a
  part that is not real is false: `Piecewise(1 if abs(ln(x)) > 1, 2 if True)` at -1 gives 2, it is 1.
- A constant beyond the range of `f64` is ∞ or 0 without a word: `x*10^400` at 1e-200 is ∞.
- `gcc` for a processor with fused multiply-add (`-march=native`, ARM) fuses `a*b - c*d` by itself: compile generated C with
  `-ffp-contract=off` or `-std=c99`.
- Generated C takes `lgamma` from the C library; that of MinGW has nine digits at 1.000000001.
- `binomial`, `beta` and the factorials next to a pole have eleven to twelve digits.
- `compile` simplifies the formula first and the generators do not: `exp(ln(x))` at -3 is -3 compiled and NaN in Rust and C.
- `atan2(0, 0)` has no value in the library; compiled it is 0, π or -π, by the signs of the zeros.
- Names are not checked in Python, NumPy and Julia: `lambda` as an argument gives a text that does not run.
- Built with Rust 1.93.0, `acosh` next to 1 has eleven digits and `asinh(1e308)` is ∞, in generated Rust too; later
  compilers are right.

With certificates and polytopes:

- No proof of this release has been compiled by Lean.  The statements were compared with what was asked.
- `prove_nonnegative_on_box` cannot be stopped: degree 6 over `[-1, 1]^3` takes 17 s.  `Polytope::vertices` has no limit either.
- An unbounded linear program comes without a ray that shows it.
- `prove_nonnegative_on_reals` answers `None` for "false" and for "not found".

With texts:

- A symbol that was declared with a dimension prints its bare letter: the text `E*x` of an energy `E` is read as Euler's number times `x` in
  another context.  A physical constant is a symbol without a value there.  `to_json` keeps both.
- `sinx`, `sqrt2` and `xy` are names, and nobody is told; so is the `x10` in `1.6x10^-19`: write `1.6e-19`.
- In `symplex-wasm` the first `eval("E*x")` after `Session.define("E", "210")` reads `E` as Euler's number; the calls after it are refused.
  Give a constant's name to nothing that you define.
- LaTeX writes a symbol `i` like the imaginary unit, and `bell(n)` like `bernoulli(n)`.
- `from_json` refuses a formula of 127 levels or more, so that what `to_json` writes for a deep formula is not read back.
- `to_mathml` of 100,000 levels takes more than 20 s.

In number theory:

- `frobenius_number` gives a wrong number when an element is near 2^64: for 5, 2^64 - 2 and 2^64 - 1 it is
  55340232221128654838, right is 73786976294838206451.
- `crt_i64` says "no solution" for a solution above `i64::MAX`; `crt` has it.
- Outside their domain some functions answer with a stand-in: `mod_pow(2, -1, 4)`, which has no value, is 0, and `divisors(0)` is empty.
- `primerange(0, 10^8)` takes 17 s, and the exact `convolution` of two lists of 65,536 numbers more than an hour.  Two primes of 20 digits are
  found in their product in 4 s, two of 19 digits in 0.06 s.

Elsewhere:

- `0*lowergamma(-1, 1)` is 0, although the constant has no value.
- Refused: `sqrt(r^2 - x^2)` over `[0, r]` for a real `r` of open sign, `1/(a*cos(x)^2 + b*sin(x)^2)` over `[0, pi/2]`, and
  `1/((x^2 + a*x + 1)*(x^2 + b))` over `[0, 1]`, with two quadratic factors in letters.
- Of 2,004 initial value problems with a root 141 are answered with a solution that holds on one side of the start only, or for some values
  of a letter only; it was 414.

### Measured

16,320 tests and 1,743 documentation tests pass.  Of the 72,254 integrals of the Rubi collection
31,417 are answered and verified, 0 wrong, as in 0.65.0.

Of the 6.2 million printed results of the comparison corpus 15,719 differ from 0.65.0.  The new number types alone
change none.

- 7,511 LaTeX and 777 MathML texts.  Read back as values, 122 of the LaTeX texts had another value than their formula and 341
  could not be read; now none has another value, and 38 cannot be read (all of them the inverse error function).
- 6,967 values of compiled functions, because a quotient is a division.  3,354 are nearer to the true value and 2,765 are
  farther from it, all but 43 of these by at most two units in the last place.  The mean error falls from 7.6 to 6.8 units
  (of 2^-53, each error counted to 100 at most).
- 464 results of `solve`, limits, antiderivatives and products in which a constant is 0 or infinite.

Against known answers:

| | cases | before | now |
|---|---:|---:|---:|
| altered certificates accepted that prove nothing | 282,536 | 8,890 | 0 |
| whole quotients that are not whole, compiled | 8,454 | 414 | 0 |
| the same in generated Rust | 8,454 | 523 | 0 |
| the same in generated C | 8,454 | 503 | 0 |
| typed texts read with another meaning | 1,092 | 177 | 0 |
| formulas in names such as `i`, `e` and `x y`, read back with another value | 5,000 | 811 | 0 |
| definite integrals with a root or a logarithm, refused | 2,548 | 1,152 | 830 |

Exact linear programs were right before and are: 9,527 with a proof of each answer.  Certificates of the library
itself were right before and are.

With the new number types alone 30,000 cases of the comparison corpus take 3 % less processor time than with 0.65.0, and
134 benchmarks of exact matrices and canonical forms 0.84 of the time in the mean; the slowest, a Hermite form of 10 by 10,
takes 1.11.

The 103 everyday calculations of the timing probe have the same values and take the
same time (2.9 s together).

## [0.65.0] - 2026-12-31

One module for physical quantities.  `symplex::quantities` is connected to the rest of
the library: equations, integrals, differential equations and compiled
functions take and give quantities, and so do vectors, matrices, a line through
measurements, plots, and functions written in C or Rust.  The older module
`symplex::units` is gone; a page of the book and a script move a program from one to the
other.

A symbol keeps its kind, so that an energy `E` and a torque `E` are no longer one
unknown.  `solve`, `integrate` and a few functions at the edge of their domain gave
answers that hold for some values only; these are repaired, and some calls are
refused that gave such an answer.  The entries under "Breaking" say what a program may
have to change.

`symplex-macros` is 0.5.0.

### Breaking

- **The module `symplex::units` is gone; `symplex::quantities` takes its place.**  There are
  no aliases: a program that says `use symplex::units::*;` gets an error at that line.
  What to do: read [From units to quantities](book/src/guide/units.md), which has the old and
  the new names side by side, and let the script do the work.
  `python3 scripts/units_to_quantities.py src` shows what it would change and lists every
  line that it leaves to you, with the reason, also those that would compile and print
  something else; `--apply` writes.  The macros `assert_dim!` and `const_assert_dim!` went with
  the module: write `let _: &Force = &e;`, and a unit in a `const` is checked by the compiler.
- **`dim!` makes quantities of `symplex::quantities`.**  `dim!(ctx, Energy: m * v^2 / 2)` is
  exact, and `dim!(Energy: m * v^2 / 2)`, without the context, computes with `f64`.  It
  is another way of writing the ordinary operators and refuses what they refuse.
  Two things differ from before.  One over a time does not say what it counts:
  write `AngularVelocity::radians(1 / &t)` or `Frequency::cycles(1 / &t)`.  A dimension
  counts in half steps, so the third root of a volume does not compile; a pure
  number has every power.
- **`2x` in `expr!`, `eq!`, `matrix!`, `rule!` and `dim!` is an error.**  Before: it was the
  number 2, without a word, because the compiler reads `2x` as one number with a suffix.
  What to do: write `2*x`.
- **One name in a context is one kind of quantity.**  Before: an energy `E` and a torque
  `E` were the same symbol and `E/E` was 1; so were an `f` in hertz and an `f` in radians per
  second.  After: the second declaration is an error, "`E` is already declared as an
  Energy in this context; use another name".  What to do: use two names; where a law
  needs the absolute temperature, take `t.absolute()` of the temperature `t`.
- **Methods of quantities and units have the names that `Ex` has for the same thing:**

  | Before | Now |
  |---|---|
  | `q.integrate_over(&x, &a, &b)` | `q.try_integrate_definite(&x, &a, &b)` |
  | `kinetic.solve_eq(&potential, &v)` | `v.solve(&kinetic.equation(&potential))` |
  | `q.name()` | `q.kind_name()` |
  | `Ratio::from_number(v)` | `Ratio::from_si(v)` |
  | `unit.symbol()` | `unit.to_string()` |
  | `Unit::scaled(…)`, `Unit::try_scaled(…)` with a new symbol | `Unit::with_factor(…)`, `Unit::try_with_factor(…)` |

- **The type of a compiled function is `Compiled<In, Out>`.**  Before:
  `CompiledQuantity<(Mass<f64>, Acceleration<f64>), kind::Force>`.  What to do: write
  `Compiled<(Mass<f64>, Acceleration<f64>), Force<f64>>`.  `f.compile((&m, &a))` and
  `call` are as before.
- **Generated code: units of `quantities` in the place of texts.**

  | Before | Now |
  |---|---|
  | `CodegenOptions::with_uom()` | `.with_units(UnitAnnotation::Uom)` |
  | `.param_unit("V", "ElectricPotential")` | `.param_unit("V", VOLT)` |
  | `.return_unit_type("Torque")` | `.return_unit((NEWTON * METER).named::<kind::Torque>())` |

  A name that the generator did not know gave `use uom::si::unknown::todo;`, without an
  error.  `UnitAnnotation::Comments` is the default, and changes nothing where no unit is
  given.  A `match` over `UnitAnnotation` needs a `_`.  The code for `uom` has full paths and
  no `use` lines; the types in its signature are the same.
- **A constant that no `f32` holds is an error in generated `f32` code.**  Before: it became ∞ or 0,
  without a word.  What to do: `Precision::F64`.
- **`bisect` and `brent_root` refuse a pole and a jump.**  Before: `1/x^3` on `[-0.0001, 1]` with
  `xtol = 1e-3` had the "root" 0.000876, and a step function the place of its step.  After: the
  error "sign change without a zero (a pole or a jump)".  What to do: to find where a
  condition switches, use `partition_point_by` on a grid.
- **`lu` of a singular matrix is `Ok`.**  Before: an error.  After: `P*A = L*U` with `U` in row
  echelon form.  What to do: if the error was the test for a singular matrix, ask
  `rank()` or `det()`.
- **`nelder_mead` says `converged` only if a second search finds nothing lower.**
  `iterations` and `evaluations` count that search, `max_iter: 0` means `600*n` (it was `200*n`), and
  a run with a small `max_iter` of your own may say `converged == false` now.
- **`robotics::DhParams` takes `quantities::{Angle, Length}`, and `robotics::fk_position_typed`
  returns a `Vector3<Length>`.**  Before: a tuple.  What to do: `tip.x`, or
  `let [x, y, z] = tip.into();`.
- **`uppergamma(y, 0)`, `polylog(y, 1)` and `betainc(y, b, 0, 1)` keep their form where the sign
  of the order is not known.**  Before: they were `Gamma(y)`, `zeta(y)` and `B(y, b)` for every
  `y`, although the integral or the series diverges for `y <= 0` (for `polylog`: `y <= 1`).
  After: that value where the declarations allow no other case, else the
  function stays, and `compile` refuses it.  What to do: declare `y` positive; write the order
  of `polylog` as `p + 1` with a positive `p`.
- **`integrate_definite` returns a value that holds only for a nonzero parameter with that
  condition.**  Before: `1/(x^2 + a^2)` from 0 to 1 for a real `a` was refused.  After:
  `Piecewise(atan(1/a)/a if a != 0, Integral(…) if True)`.  `has_unevaluated()` is true for it,
  and `try_integrate_definite` still gives an error.  What to do: declare `a` positive to
  get `atan(1/a)/a` alone.
- **`solve` refuses two more kinds of lists that were right for some values only.**
  `x^(3/2) = c^(3/2)` had one root, which is wrong for a part of the complex plane; the error
  for a `c` without a declaration names `c` and the conditions of the other two.
  `arg(y)/x + y = 0` had `-arg(y)/y`, which is the pole 0 for every positive `y`.  What to
  do: declare the parameter, or call `solve_as_set`.

### Added

- **Vectors with a unit.**  `Vector3<Force<f64>>`, or `Vector3<Force>` for formulas:
  `[3.0, 4.0, 0.0] * NEWTON`, `force.dot(&way)`, `Vector3::<Torque<f64>>::of(arm.cross(&load))`,
  `norm`, `angle_to`, sums, multiples, `r.diff(&t)`, serde.  A force plus a length does not
  compile, and neither does `a * b` for two vectors.  `quantities!`, `compile` and
  `solve_system` take vectors.
- **Matrices with a dimension for each row and each column.**  `QuantityMatrix::new` names the
  entry that does not fit.  `jacobian(&tip, (&q, &s))`, `try_mul`, `try_apply`, `solve`, `inv`,
  `det` and `eigenvals` give results with their dimensions; eigenvalues are refused where
  the units give them no meaning.
- **A line through measurements.**  `fit_line(&x, &y)?` takes two columns; `slope()`,
  `intercept()` and their standard errors are quantities, and `at(x)` reads the line.
  Temperatures may stand on both axes.  The sums are exact, for 100,000 rows too, and a
  sensor that always reads the same has a line, with the slope 0.
- **Plots with units.**  `plot_svg(&x, &[&y])`, `plot_text` and `plot_tikz` write the title and the
  unit on each axis, with round ticks in that unit.  `h.sample(&t, a..=b, (SECOND, METER), 200)`
  makes two columns of a formula.
- **Functions in C and Rust with their units.**  `Force::of(&m * &a).to_c_fn("force", (&m, &a))?`
  gives `double force(double m /* kg */, double a /* m/s^2 */) /* N */`.  `to_rust_fn` writes
  Rust with comments, with the types of symplex or with those of the crate `uom`.
  `QuantityFn` writes several formulas as one function, `with_unit(&v, KMH)?` counts an
  argument or a result in a unit of your choice, and `symplex-build` has
  `CodeGen::add_quantity_fn`.
- **Integrals that are 0 by symmetry** are found without an antiderivative: `sin(x)*ln(x^2)`
  from -2 to 2 was refused.  Convergence is proved first, so `1/x` from -1 to 1 still
  diverges.
- `proportion_interval_exact` (Clopper and Pearson) takes more than 120 trials, which was an
  error.  The ends are then fractions of 30 digits, rounded outward.  Some calls with 10^12
  trials are still refused.
- `Distribution::transformed` gives the laws of `exp(c*X)`, `ln(X + c)`, `X^3 + X` and other chains of
  increasing or decreasing steps, with parameters too.
- **Compiled functions with several results.**

  ```rust
  let f = compile((&weight, &energy), (&m, &g, &h))?;
  let earth = Acceleration::of(9.81 * (METER / SECOND.pow::<2>()));
  let (w, e) = f.call((2.0 * KILOGRAM, earth, 3.0 * METER));
  ```

  The compiler checks the kinds of arguments and results, and a call costs what the
  bare `compile_many` costs.  One argument needs no tuple: `f.compile(&x)`.
- **Equations between quantities.**  `u.equation(&(&r * &i))` compiles only if both sides are
  of one kind.  `i.solve(&eq)` gives formulas, `u.root_near(&eq, 0.7 * VOLT)` a number,
  and `solve_system(&[eq1, eq2], (&i, &v))?.unique()?` a current and a voltage.
- **Differential equations with units.**  With `let x = Length::function(&ctx, "x", &t)?`,
  `x.solve_ode(&newton, &t, &[Initial::value(&t0, &x0), Initial::slope(&t0, &v0)])?` is a
  `Length`; a length in the place of a slope does not compile.  The slope of an angle is
  given as `&w.unnamed()`.
- **What the older module could and `quantities` could not.**  `Quantity::from_si` takes a number or
  an expression that counts SI units, on trust; `rewrite(|e| e.expand())` reaches every
  other form of a formula, and `eval_f64` gives the fast quantity.  `integrate`,
  `try_integrate`, `try_limit` and `try_series` give the result its dimension.  `sinh`,
  `cosh`, `tanh`, their inverses, and `powf` for any power of a pure number (`re.powf(&0.8)`).
  `DimValue::checked_mul`, `checked_div`, `checked_pow` and `checked_sqrt`.  Nine units of the
  older module:
  `NANOFARAD`, `MILLIOHM`, `MICROHENRY`, `MILLIAMPERE_HOUR`, `RANKINE`, `BPM`, `US_PINT`,
  `US_QUART` and `US_TABLESPOON`.  Seven more: `MILLIWATT`, `MILLIJOULE`, `GIGAPASCAL`,
  `MILLIPASCAL`, `MILLIBAR`, `MILLIRADIAN` and `MILLIELECTRONVOLT`.
- **A constant of nature under its name.**  `SPEED_OF_LIGHT.constant(&ctx)` prints `c` and
  computes with 299792458, so that `m*c^2` is no longer `89875517873681764*m`.
  `dimension_of` knows these names; before, it refused those with a π in the value,
  such as ħ.
- **`scripts/units_to_quantities.py`** moves a program from `symplex::units` to
  `symplex::quantities`.  The eight examples of the repository are its output and print
  the same numbers as before.
- **In `dim!`:** decimals as exact fractions (`9.81` is 981/100), half powers of any
  quantity (`h^(3/2)`), any power of a pure number (`re^0.8`) and `atan2(y, x)`.

### Fixed

- `solve` gave `ln(0)`, written with a square root, as a second root of
  `exp(2*x) + (c + 1)*exp(x) = 0`; now `ln(-c - 1)` alone.  `x^2 + (c + 1)*x = 0` gives `0` and
  `-c - 1`, not two forms with `sqrt(c^2 + 2*c + 1)`.
- `solve` gave a pole as a root: `(x^2 - (1/a)^2)/(x - 1/a) = 0` for a real `a` had `1/abs(a)` and
  `-1/abs(a)`, one of which is the pole; now `-1/a`.
- `c^x = c^d` gives `d`; it was `ln(c^d)/ln(c)`, another number for a negative `c` and `d`.
  `x^(3/2) = c^(3/2)` for a negative `c` gives both roots; it was one, and not `c`.
- `2*ln(x) + ln((a^2 + 1)*x) = 0` for a real `x` is answered again, and so are equations such as
  `x*sin(x)/(x - b) = 0`, where the error was "cannot decide whether 0 is a pole".
- The antiderivative of `sqrt(1 - x)*sqrt(1 + x)` fell by `pi` at `x = 1`; it is
  `x*sqrt(1 - x^2)/2 + asin(x)/2`.  Those of `sqrt(x + c)/(1 + x^2)` and `sqrt(c*x)/(1 + x^2)`
  stepped where a logarithm crossed its cut.
- `polylog(0, 1)` was `-1/2`, `polylog(1/2, 1)` was `zeta(1/2)` and `polylog(-1, 1)` was `-1/12`.
  The series diverges, and they are `zoo`.  `uppergamma(-sqrt(2), 0)` was `Gamma(-sqrt(2))`;
  it stays, and `eval_f64` says that it diverges.  SymPy and mpmath continue these
  functions and give the old numbers.
- `0*E1(0)`, `0*polylog(1/2, 1)` and `uppergamma(-1, 0) - uppergamma(-1, 0)` were 0 and are `nan`, as
  `0*zeta(1)` was.
- Symbols of another context in `compile` of a quantity are an error; they were taken
  for those of the same name.
- **Generated `f32` code with constants of nature gave ∞ and 0.**  h/√(2 m_e e U) at 100 V was
  ∞, right is 1.226e-10 m, and the Bohr radius was 0.  The constants of a formula are one
  number now, computed in `f64` when the code is written.
- **Generated code with an argument named `t0`, `t1`, … computed wrong values.**  The first
  temporary had the same name: `3*t0 + sin(t0*x) + exp(t0*x)` at `t0 = 2`, `x = 0.5` gave 6.5598 in
  Rust, Python, NumPy and Julia; it is 9.5598.  In Rust an argument `_p2` had the same fault:
  `(_p2 + y)^5` at (1, 1) was 80 and is 32.
- `nelder_mead` reported `converged` at points that are no minimum: `|x - 1| + |y + 2| + |z - 3| +
  |w + 4|` from the origin ended at 3.139; the minimum is 0.
- `q.subs(&number, &value)` of a quantity replaced every 2 of the formula if the number was
  2 m, in exponents too: `Area::of(x^2)` became `x^5` with 5 m.  A number in the place of a symbol
  leaves the formula as it is.
- `diff`, `integrate` and `try_integrate` of a quantity by a variable that counts in another unit,
  `x.diff(&(&tau * MINUTE))`, use the chain rule.  They gave a formal derivative or integral.
- `lambertw(z, -1)` for a `z` just below the negative axis, with an imaginary part under 10^-308,
  had the value of another branch: `lambertw(-1/2 - I/10^350, -1)` was `-0.794 + 0.770*i`, right
  is `-2.772 - 7.500*i`.
- `binomial(n, k)` of a huge `n` was wrong: `binomial(2^1000, 1/3)` was 1.1198, right is
  2.4688e100.  `rising_factorial(-10^60 + sqrt(2), 1/2)` was 0, right is 3.6202e30.  Both, and
  `falling_factorial`, answer for arguments such as `10^400` too, which were refused.

### Changed

- The JSON of formulas and certificates keeps the kind of a symbol in a new field
  `kinds`, which 0.63 and 0.64 skip.  A list of `Declarations` that is saved by itself has the
  kind in its entries, and 0.64 refuses it.
- A constant or symbol named `hbar` is `\hbar` in LaTeX; it was the product of four letters.
  `{:#}` of ε₀ is `epsilon_0`; a text with `eps_0` is still read.
- A generated C function of a quantity cannot be called `exp`, `round`, `log` and so on: `<math.h>`
  has these names, and the C compiler refused it.
- The error bounds of five more routes of the evaluator are derived and no longer estimated:
  Lambert W, the Bessel function `I` below order 10^4, quotients of gamma functions, the complete
  elliptic integrals, and two factors of the zeta function.  `is_positive`, `is_zero` and their
  like rest on them.

### Known issues

Those of 0.64.0, 0.63.0 and 0.62.0 below hold, except these, which are repaired: in `solve`, the root `ln(0)`
of `exp(2*x) + (c + 1)*exp(x) = 0`, the pole of `(x^2 - (1/a)^2)/(x - 1/a) = 0`, the missing roots of
`x^(3/2) = c^(3/2)` and `c^x = c^d` for a negative `c`, and `2*ln(x) + ln((a^2 + 1)*x) = 0`; in `integrate`,
the step of `sqrt(1 - x)*sqrt(1 + x)`.

New, or not listed before.  With units:

- A damped oscillator with open numbers has `sqrt(c^2 - 4*k*m)` in its motion, and compiled it
  is NaN where the damping is weak: put the numbers in before solving.  The motion at
  resonance has `I` in it; `motion.rewrite(|e| e.expand_complex().simplify())` with every symbol
  declared real is the real form.
- `m*v' = m*g - k*v^2` with letters is refused if an initial value is given, because the
  solution is known only as an equation; with numbers it is solved.
- The types have no third roots: Manning's coefficient, in s/m^(1/3), has no kind.
- A constant of nature under its name does not cancel against its number:
  `c.equals(&ctx.int(299792458))` is undecided, while `<` and `eval_f64` use the value.
- `f32` code: an intermediate result that depends on the arguments can still leave the
  range of `f32`; only constants are checked.
- `to_svg` of a bare expression writes some ticks badly on axes of very large or very
  small numbers (`1.0e5` several times); the plots of quantities do not.

Elsewhere:

- `0*uppergamma(n, 0)` of a symbol `n` declared negative is 0, and so is `0*elliptic_pi(3, 1)`; both
  have no value.  With numbers in the place of `n` the answer is `nan`.
- `Distribution::uniform(-2, -1).transformed(&x, &x.ln())` gives a law, although `ln` is not
  real there; it should be refused.
- `polylog(p, 1)` stays for a `p` declared positive, since the assumptions cannot say "greater
  than 1".
- 40 of 541 antiderivatives with two roots or a root and a denominator still step where
  a logarithm crosses its cut, 208 before; for example `sqrt(x + 2)/(x^3 + 2)`.  All are old.
- `(x^4 - (1/(a + 1))^4)/(x^2 - (1/(a + 1))^2) = 0` for a real `x` and a negative `a` is refused; it was
  answered with "no solution", which is right.

### Measured

16,227 tests and 1,707 documentation tests pass.  Of the 72,254 integrals of the Rubi collection
31,417 are answered and verified, 0 wrong; 0.64.0 answered 31,383.

Of the 6.2 million printed results of the comparison corpus 882 differ from 0.64.0:

- 727, in 57 expressions, are functions at the edge of the domain of their order and what
  follows from them: a value of the continued function became `zoo` or `nan`, or the function
  keeps its form;
- 154 are answers of `solve` and `solve_as_set`, and one is a shorter antiderivative: 59 that were
  refused have a value now, 12 whose only root is a pole for some parameters are refused, and
  nearly all others are the same roots, written shorter or in another order.

Against known answers:

| | cases | before | now |
|---|---:|---:|---:|
| `nelder_mead` says `converged` where there is no minimum | 10,000 | 738 | 0 |
| `nelder_mead` finds the minimum | 10,000 | 8,246 | 9,101 |
| `brent_root` returns a pole as a root | 20,000 | 191 | 0 |
| `bisect` returns a pole as a root | 20,000 | 192 | 0 |
| wrong numbers from generated `f32` code in Rust | 600 | 98 | 0 |
| wrong numbers from generated `f32` code in C | 600 | 93 | 0 |

`fit_line` agrees with exact rational arithmetic within 4e-16 for 310 tables with values from
1e-160 to 1e150, and `solve_ode` with a Runge-Kutta method within 1e-8 for 160 oscillators.

Of the 175,153 yes or no answers of the comparison corpus (`is_positive`, `is_real`, `is_zero`)
8,779 rest on an error bound that is estimated and not derived, 5.0 %; it was 10.5 %.

The 103 everyday calculations of the timing probe have the same values and take the
same time (2.9 s together).

## [0.64.0] - 2026-12-31

A release of repairs, and of quantities that come from files and texts.
Equations with a parameter, antiderivatives of roots of powers, sums and order
relations gave answers that hold for some values only, and laws with impossible
parameters gave numbers.  Results change where they were wrong, and some calls
that gave a wrong answer are refused now.  The entries under "Breaking" say what a program may have to change.

Quantities and units are read from text, settings files and tables, with the same
rules at run time that the compiler keeps, and formulas are checked by the
dimensions of their symbols.  This layer is experimental.

`symplex-macros` is still 0.4.0.

### Breaking

- **`solve` leaves out a root that is known to fail for values of the parameters
  that the declarations allow.**  Before: `ln(a*x) + ln(x) = 1` had the roots
  `sqrt(E/a)` and `-sqrt(E/a)`; at the second the left side is `1 + 2*pi*I` for a
  positive `a`.  After: with `a` declared positive the first alone; without a
  declaration an error that names each root with its condition.  Some lists
  that were right for some values of the parameters are errors now.  What to do:
  declare the parameters (`ctx.symbol_with("a", &[Assumption::Positive])`), or call
  `solve_as_set`, which carries the condition where it is known.
- **`integrate` writes `ln(u)` where it wrote `ln(abs(u))`, unless `u` is real for
  every real value of the variable.**  Before: the antiderivative of `1/sqrt(x^2 - 9)` was
  `ln(abs(x + sqrt(x^2 - 9)))`, whose derivative between -3 and 3 is 0.  After: it is
  `ln(x + sqrt(x^2 - 9))`, and that of `1/(x*ln(x))` is `ln(ln(x))`; `1/x` keeps `ln(abs(x))`.
  Such an antiderivative has the imaginary part π where `u` is negative (at `x = -5`), and
  `eval_f64` is an error there.  What to do: use `integrate_definite`, whose values are
  as before, or the real part of `eval_complex64`; declare the variable positive where
  it is.
- **A law with impossible parameters gives no numbers.**  Before:
  `Distribution::normal(0, -1)` had a negative density, the total mass -1 and
  `cdf(1)` = 0.1587 below `cdf(-1)` = 0.8413.  After: where the parameters are proved to
  be those of no law, a function that returns an expression gives `nan`, and one
  that returns a `Result` the error of the `try_` constructor.  What to do: build
  a law from data with `try_normal` and its like, and handle the error there.
- **Closed sums with a parameter in a pole carry their condition.**  Before:
  the sum of `1/(k + a)` for `k` from 0 to `n` was `harmonic(n + a) - harmonic(a - 1)`, which is
  `nan` at `a = -5`, `n = 3`, where the sum is -77/60.  After: that form if `a > 0`, else the
  `Sum`.  What to do: declare `a` positive to get the plain form.
- **`x + 1 > x` is decided only where both sides are real.**  Before: `z + 1 > z` for a
  `z` declared `Complex`, `sqrt(x) + 1 > sqrt(x)` and `ln(x) + 1 > ln(x)` for a real `x` were
  true; at `z = I` and `x = -1` they are false.  After: they stay as they are,
  `is_greater_than` gives `None`.  What to do: declare `x` positive.  A symbol without a
  declaration is still taken for real.
- **A formula of more than 10,000,000 nodes written out is not printed.**  Its
  text says so and does not parse (`<formula too large to print: …>`); `to_json`,
  `to_mathml`, `to_lean` and the code generators give a size error.  Before, such a call
  did not return in most cases.
- **An equation with `y(0)` in it is refused by `solve_ode`.**  Before: `y' = y*y(0)` with
  the plain symbol `y` had the answer `C1/exp(-x*y(0))`.  What to do: write a symbol for
  the constant, or give the value as an initial condition.
- **`solve_ode_ivp` refuses an answer that is known to fail for values of the parameters
  that the declarations allow**, where the equation has a root or an absolute value of the
  unknown.  Before: `y' = sqrt(g*y)`, `y(0) = c` had `g/4*(x + sqrt(4*c/g))^2`, which falls
  at 0 where the equation rises when `g` and `c` are negative.  After: an error that names
  such values; with `g` and `c` declared positive the answer.  What to do: declare the signs of the
  parameters.
- **Writing a quantity that is NaN or infinite into a text format is an error,
  and so is reading one.**  Before: `serde_json` wrote `{"value":null,"unit":"m"}`,
  which could not be read back, and TOML wrote and read `nan` and `inf`.
  After: `serde_json::to_string` and its like return an error, and one NaN in a
  list stops the whole list.  Binary formats keep such values.  What to do:
  give a field whose value can be missing the type `Option<Length<f64>>`, with
  `None` where there is no value; replace `nan` in an existing TOML file.
- **`Context::parse` reads a name that was declared with a dimension as that
  symbol**, also `E`, `e`, `I` and `i`.  Before: with `i` declared as a current,
  `ctx.parse("R*i^2")` was computed with the imaginary unit, and 10 Ω and 2 A
  gave −10 W.  After: 40 W.  A name that is declared without a dimension, or
  not at all, is read as before.  What to do: if you declare a quantity `E`
  and mean Euler's number in a text, write `exp(1)`.
- **`abs()` of a `Temperature` or an `AbsolutePressure` does not compile.**  A
  place on a scale has no minus and no absolute value: the `abs()` of −20 °C
  was still −20 °C.  What to do: `t.absolute()` is the height above absolute
  zero, and a difference has its `abs()`.
- **The grain is written `grain`** and no longer `gr`, which on many packages is
  a gram.  What to do: nothing, unless a program compares the text.

### Added

- **The unknown of a differential equation may be written `y(x)`**, as in a
  textbook:

  ```rust
  let y = ctx.function("y")?.apply(&[&x]);
  let solution = (y.diff(&x).diff(&x) + &k * &y).try_solve_ode(&y, &x)?;
  ```

  `solve_ode`, `try_solve_ode`, `solve_ode_all`, `solve_ode_ivp`, `solve_riccati`,
  `check_ode_solution` and `classify_ode` take `y(x)` and the plain symbol `y`, with the
  same answer.  An equation that has the unknown in another form (`y` beside `y(x)`,
  `y(x - 1)`, `y(2*x)`, an unknown of two variables or inside an integral) is refused with
  a reason that says what to write.
- **Riccati equations `y' = b*x^(-m-2) + (c/x)*y + a*x^m*y^2`** are solved, for
  example `y' = y^2 + 1/x^2`; those without a rational solution were refused.
- **Antiderivatives** of `sqrt(x^5)`, `sqrt((x-1)^3)`, `sqrt(c*x^3)`, `((a*x+b)^3)^(1/3)`,
  `sqrt(x^3)*exp(-x)`, `sqrt(x^3 + x^4)` and `1/abs(x)`.  With them the
  equations `y' = abs(y)`, `y' = y*abs(y)` and their like have their solutions.  Where a
  formula holds for one sign of `y` only, `solve_ode` returns the implicit solution, which
  holds for both, `-C1 - x - 1/abs(y)` for the second, and `solve_ode_all` the formula for each
  sign.  With an initial value the formula is chosen: quadratic drag, `v' = -k*v*abs(v)`,
  `v(0) = -2` has `-1/(k*x + 1/2)`.
- **An initial value at which the right side is 0 has the constant solution**:
  `y' = y^2`, `y(0) = 0` gives 0 and `y' = y*(3 - y)`, `y(5) = 3` gives 3, refused before.
- **Definite integrals over a range where the integrand is not real**:
  `sqrt(x^2 - 1)` from 0 to 2 is `sqrt(3) - ln(sqrt(3) + 2)/2 + pi*I/4`, refused in 0.63.0;
  `1/sqrt(x^2 - 9)` from 0 to 5 is `ln(3) - pi*I/2`.
- **Integrals of a Bessel function times a power over `[0, oo)`**:
  `besselj(0, x)` and `besselj(1, x)` give 1, `besselj(2, x)/x` gives 1/2, and
  `besselj(0, a*x)` gives `1/a` for a positive `a`.
- **Quantities from text.**  `"90 km/h".parse::<Velocity<f64>>()`, `"5 ft 6 in"`,
  `"1 h 30 min"`, `"30 MPa·√m"`; exactly with `Acceleration::parse_in(&ctx,
  "9.81 m/s^2")`, which is 981/100.  A text of another kind is an error that
  names both: `"9.81 m/s^2" is an Acceleration (m/s²), expected a Velocity
  (m/s)`.  Names with several meanings (`ton`, `mil`, `cal`, `gal`, `gr`, `cup`,
  `degrees`, …) are refused with the choices and their sizes, and
  `UnitNames::with` settles them for a program.  A decimal comma is refused
  with both readings.  Whatever the module writes is read back.
- **`AnyQuantity` and `AnyUnit`**: values and units whose kind is known only
  when the program runs, with the rules of the types as errors at run time.
  Where a unit is wanted, a text will do:

  ```rust
  use symplex::quantities::*;

  let (mass, g): (AnyQuantity, AnyQuantity) = ("80 kg".parse()?, "9.81 m/s^2".parse()?);
  let weight = mass.try_mul(&g)?;
  assert_eq!(weight.show("lbf", 4)?, "176.4 lbf");
  let weight: Force<f64> = weight.try_into()?;
  ```

  `AnyQuantity` is short for `AnyQuantity<f64>`; the exact one is
  `AnyQuantity<Ex>`.  `UnitNames::of_dimension` lists the units for a menu, and
  `"mi".parse::<Unit<kind::Length>>()` gives a unit for the types.
- **Quantities in settings files**, as people write them: `timeout = "5 min"`,
  `speed = "90 km/h"`, or a map with any unit of the kind,
  `{"value":5,"unit":"km"}`; up to 0.63 only the SI unit was read.  A number
  without a unit is an error that says what to write.  `#[serde(with =
  "symplex::quantities::as_text")]` writes the text form.  `AnyQuantity` and
  `AnyUnit` have serde too.
- **`quantities::Column` and `quantities::Table`**: columns of measurements whose
  headers name their units, `distance [km]`, `distance (km)` or `distance /
  km`.  They give typed quantities, or an `AnyQuantity` each where only the
  header tells the kind, and an empty cell is an error with its row.
- **Checking formulas.**  `dimension_of(&expr)` finds the dimension of an
  expression from the dimensions its symbols were declared with, and an error
  quotes the two terms that do not fit: "in g*h*m + 1/2*v^2: the term 1/2*v^2 is
  a quantity in m²/s², the term g*h*m is an energy (J)".  A symbol, a function
  or a constant without a dimension is an error, never a pure number.  Roots
  are exact, also cube roots, and a power that is a symbol may cancel:
  `p1*V1^gamma = p2*V2^gamma`.
  - `check_equation(&lhs, &rhs)`, and `check_formulas(&ctx, &["E = ½·m·v²", …])`
    for a list of texts, with one answer for each; the signs of print (`·`, `²`,
    `½`, `√`, `λ`) are read.
  - `Quantity::try_from_ex(&expr)`, the checked way from an expression to a
    quantity: `Energy::try_from_ex(&ctx.parse("m*g*h")?)`.  `x * METER` stays, for
    an `x` that is a number.
  - `Context::declare_dimension(name, dimension)`, for names that are known only
    at run time and for functions `x(t)`.
  - `find_exponents`: with which exponents is `m*v^a*r^b` a force?  One answer, a
    family, or none.
  - `dimensionless_groups`: `T^2*g/l` for the pendulum; Reynolds' number for `rho`,
    `v`, `d`, `mu`.

  Reading from text, `Column` and `Table`, and checking formulas are the layer
  for run time.  It is experimental, also at 1.0.
- **Units** `WATT_HOUR`, `DALTON`, `MILLIMETER_OF_MERCURY` and `WEEK`: 147 in all.
- **`show(unit, digits)` for fast quantities**: `(5.0 * KILOMETER).show(MILE, 3)?`
  is `3.11 mi`.
- **`symplex::tree::Declarations`, `Expr::declarations` and `Context::declare`**:
  what is declared about the symbols of an expression, to be saved beside its
  `to_tree` and declared again in another context.  The five certificates have
  `declarations()` too.

### Fixed

- **`solve` returned false roots when a parameter was in the equation**, and
  lost true ones.  The list of known issues of 0.63.0 did not say so.

  | Equation | before | now |
  |---|---|---|
  | `ln(a*x) + ln(x) = 1`, `a > 0` | `sqrt(E/a)`, `-sqrt(E/a)` | `sqrt(E/a)` |
  | `abs(x) = a`, `x` real, `a < 0` | `a`, `-a` | no solution |
  | `sqrt(x)*exp(x) = a`, `a < 0` | `1/2*W(2*a^2)` | an error, no root |
  | `x^2 = a*exp(x)`, `a > 0` | two roots | three; the third is 5.6663 at `a = 1/9` |
  | `tan(a*x)/x = 0` | no solution | an error that names the root `pi/a` |

  Other equations of this kind: `ln(x) + ln(x + a) = ln(b)`, `2*ln(x) = ln(a*x + 3)`.
  `solve_as_set` keeps the declared domain of the unknown when its answer has a
  condition on the parameters.
- **`integrate` of a power of a power was wrong for negative `x`.**  `sqrt(x^3)` gave
  `2/5*x^(5/2)`, whose derivative at `x = -2` is `-2.828*I` where the integrand is
  `+2.828*I`; it gives `2/5*x*sqrt(x^3)`.  The same for `(x^3)^(1/3)` (was `x^2/2`),
  `1/sqrt(x^3)`, `1/(1 + sqrt(x^3))`, `(x^2)^(1/3)*ln(x)`, `sqrt(ln(3*x^3))`, `asin(sqrt(x))/x^2` and
  `(x/2*sqrt(x^2) + x^2)/sqrt(x)`, which was three times too large at -2.  `solve_ode`
  inherited it: `y' = (y/x + x*sqrt(x^2))/2 + x^2` was wrong for `x < 0`.
- `integrate` of `sqrt(x^4 + x^2)` stepped by 2/3 at `x = 0`, where the integrand is
  continuous.
- **A parameter named `C1` was taken for the integration constant.**
  `y' + C1*y = 0` gave `C1/exp(C1*x)`, right is `C2/exp(C1*x)`; `y' = C1*y`, `y(0) = 3` gave
  `3*exp(3*x)`, right is `3*exp(C1*x)`; `y' = y`, `y(0) = 2*C1` gave `0`, right is
  `2*C1*exp(x)`.  The same in systems.  The constants take the names that are free.
- **`solve_ode_ivp` took the wrong branch of a root when a parameter was in the
  equation.**  `y' = k*(y - sqrt(y))`, `y(0) = 1` gave `(1 - 2*exp(k*x/2))^2`, whose slope at 0 is
  `2*k` where the equation has 0; right is `1`.  `y' = sqrt(k - y)`, `y(0) = 1` gave a solution that
  falls where the equation rises, and `y' = k*y^(2/3)`, `y(1) = -1` a real cubic where the right side
  is not real.  With a number for `k` they were right.
- **Sums of a term that is 0 but at finitely many integers.**  The sum of `0^(k - 1)`
  for `k` from 1 to 2049, and to infinity, was `nan` and is 1.  `KroneckerDelta(k, 3)*k^2`
  from 0 to infinity was not summed and is 9.
- **Products with a parameter.**  The product of `k + a` for `k` from 0 to `n` was
  `nan` at `a = -5`, `n = 3`, where it is 120, and 0 at `a = -6`, `n = -3`, where it is 1/56.
- **The negation of an order relation.**  `not (exp(w) > 1)` for an imaginary `w` became
  `1 >= exp(w)`, which is false at `w = I`, where the first is true.
- **`simplify`, `to_cnf` and `to_dnf` changed the meaning of a formula**:
  `(u >= -1 & p = u | u > p) & (u >= -1 | p > u) & p >= u` became `p >= u & u >= -1`, which is true
  at `p = 1`, `u = -1`, where the formula is false.
- **`together` and `ratsimp`** of `1/(0^y + 1) + x` gave one fraction that has no value
  for `y < 0`, where the sum is `x`; the first fraction stays apart.
- **Laws and samples.**  Sampling `Distribution::finite` with an empty table was a panic
  and is an error.  A marginal of a `MultivariateNormal` whose covariance is not
  positive semidefinite is an error; `[[1, 2], [2, 1]]` gave `Normal(0, 1)`.
- **Bessel functions next to a negative integer order printed wrong digits.**
  `besselj(-75 + 1/2^350, 6)` at 100 digits was wrong from the 41st digit
  (`…4044676615…`, right `…4044674437…`), `besseli(-90 + 1/2^350, 12)` from the 29th,
  `besselk(-50 + 1/2^350, 1)` from the 51st.
- **A very small numeric integral was 0.**  `10^100*(atan(x+10^100)-atan(10^100))` over
  `[0, 3]` was 0 with the Gauss-Legendre rule and is `4.5e-100`; times `cos(500*x)` it
  was 0 by every call and is `-5.96785281105e-103`.
- **Two numeric integrals are back** that were refused since 0.61.0:
  `1-exp(-exp(-(x-50)^2))` over the real line is 1.28514452096, and
  `ln(cosh(x/30))-x/30+ln(2)` over `[0, oo)` is 12.3370055014.  `besselj(0, x)` over
  `[0, oo)`, refused after 25 to 44 seconds, has its value at once.
- **Printing always ends.**  A formula built in 60 steps `e -> sin(e) + cos(e)` is
  small in memory and has some 10^19 characters in print; `to_string`, `to_latex`,
  `pretty`, `to_json` and code generation without common subexpressions did not
  return.
- **`prove_sos` and `prove_nonnegative_on_box`, `_on_halfline`, `_on_reals` and
  `_on_polyhedron` "proved" `z^2 >= 0` for a `z` declared imaginary.**  They
  return an error, and such a certificate does not verify.
- **`RealLineCertificate::verify` and `from_data` accepted two halves on the same
  side, and halves of two goals**, so that `x + 1 >= 0` on all reals passed.
  They have to be one goal on both sides.
- **The JSON of a certificate keeps what is declared about its symbols.**  A
  certificate about a positive `x` was read back about a plain `x`.  Reading one
  declares these facts, as `Context::from_json` does, once the certificate is
  verified.  Files of earlier versions read as before, and earlier versions
  skip the new field.
- **A malformed number in the JSON of a certificate is refused.**  It was read as
  0, and the certificate was checked with that.
- **Two exponents of one base quantity in the JSON of a formula**,
  `{"length":1,"length":2}`, were read as the last one; they are an error.

### Changed

- Error messages quote at most 300 characters of an expression and have at most
  2,000.
- The error bounds of the incomplete gamma function's continued fraction, of
  `Si`, `Ci`, `erf`, of `J_ν` for orders below 10⁴ and of the closed imaginary parts on
  the branch cut of `expint` and `uppergamma` are derived from cited theorems; they were
  estimates.
- `integrate` returns longer forms where the short one is right for `x > 0` only.
  Declare the variable positive to get the short form.
- The nightly fuzz job of the experimental statistics tier does not fail when slow
  inputs are all it found.

### Known issues

Those of 0.63.0 and 0.62.0 below hold, except these, which are repaired:
`integrate` of `sqrt(x^3)` for `x < 0`; `together` of `1/(0^y + 1) + x`; the numeric integrals over
an infinite range that 0.61.0 to 0.63.0 refused, `besselj(0, x)` among them; `x*sqrt(x^4 - 1)`
from -1 to 1, which is 0 again.
Units that are known only at run time are there now.

New, or not listed before.  In `solve`:

- **A root with a parameter that is neither proved nor refuted is returned.**  It is
  tried at up to 96 values of the parameters that the declarations allow; a root
  that fails in a narrow window only can pass.  Logarithms, `abs` and roots are
  decided exactly.
- `exp(2*x) + (c + 1)*exp(x) = 0` for a positive `c` has a root beside the right one that
  is `ln(0)` in disguise.  `(x^2 - (1/a)^2)/(x - 1/a) = 0` returns the pole `1/a` too.
- `x^(3/2) = c^(3/2)` and `c^x = c^d` miss the root `x = c`, `x = d` for a negative `c`, without
  a word.
- A few right answers are errors now, because another root holds only for some
  values: `x^x = c`, and `2*ln(x) + ln((a^2 + 1)*x) = 0` for a real `x`.  The error names
  the root.

In `integrate`:

- The antiderivative of `sqrt(1 - x)*sqrt(1 + x)` steps by π at `x = 1`, and that of
  `(1 + x)*sqrt(ln(x)^2)` at `x = -1`.
- The antiderivative of `1/(x*ln(x)) - 1/ln(x)`, now `ln(ln(x)) - li(x)`, steps by `pi*I` at
  `x = 1`, where the integrand has a removable gap; the form of 0.63.0 did not for
  `x > 0`.  Definite integrals across such a gap are right or refused.
- A few definite integrals that 0.63.0 answered are refused, among them
  `ln(x^2)*sqrt(x^4 - x^2)` from 1 to 4; `integrate_numeric` gives its value, 42.484.
  `1/(x^2 + a^2)^(3/2)` from 0 to 1 is refused for a real `a`, since the integral
  diverges at `a = 0`; declare `a` positive.
- Some of the new answers step at a point where the integrand is not real, as the
  plain forms did before: `1/(sqrt((x + c)^3)*(1 + x^2))` for a positive `c` at `x = -1`, like
  `1/(sqrt(x + c)*(1 + x^2))`.

Elsewhere:

- `y' = sqrt(y)` and its like with a negative initial value have a complex solution
  that holds on one side of the initial point only.
- A numeric integral below about 10^-60 whose integrand cancels by more than some
  800 digits is still read as 0: `cos(x/10^100) - 1` over `[0, 3]`, right is -4.5e-200.
- `besselj(0, x)/(1 + x)` over `[0, oo)` and its like are refused after 3 to 5 s.
- `eval_complex64` of an integral that stays unevaluated can take over 40 s, for example
  `sqrt(x^2)*(ln(x)^2*sqrt(ln(x)) + ln(x)*sqrt(ln(x)^3))` from -1 to 1.
- Closed sums can fail at single values of a parameter: the sum of `k*a^k` for `k`
  from 0 to `n` is `nan` at `a = 0`, `n = 0`.
- `Distribution::support()` and `parameters()` of a law with impossible parameters answer
  as before (`uniform(3, 1)` has the support `[3, 1]`).
- `to_tree` returns no error, so it has no limit of size: for a formula of 60 doublings
  it does not return.  Ask with `to_json`, which refuses it.
- `Column`, `Table` and exact quantities have no serde, and `as_text` does not take an
  `Option` of a quantity.  A cube root sign before a name (`³√V`) is refused in
  `check_formulas`; write `V^(1/3)`.
- `ctx.parse("diff(y(x), x)")` is an unknown function; the derivative is written
  `Derivative(y(x), x)`.

### Measured

16,213 tests and 1,630 documentation tests pass.  Of the 72,254 integrals of the
Rubi collection 31,383 are answered and verified, 0 wrong; 0.63.0 answered 30,883.

Of the 6.2 million printed results of the comparison corpus 262 differ from
0.63.0: 186 antiderivatives, 75 answers of `solve` and `solve_as_set`, and one error
message that is shorter.  Of the 186 antiderivatives, checked by differentiation with
mpmath at points of both signs, 170 are right, among them 30 that were wrong and 107
that were not found before; 3 wrong ones are refused now; 13 have functions that the check
does not know.

670 initial-value problems `y' = f(x, y)` with a root or an absolute value of the
unknown, checked with mpmath next to the initial point:

| | before | now |
|---|---|---|
| right | 302 | 475 |
| refused | 346 | 177 |
| wrong (complex solutions that hold on one side of the point only) | 22 | 18 |

2,880 more with a parameter, `y' = k*f(x, y)` and `y' = -k*f(x, y)` for a positive `k`, 80
right sides and 18 initial values, checked at `k = 2`:

| | before | now |
|---|---|---|
| right | 1,652 | 2,021 |
| refused | 810 | 612 |
| wrong | 123 | 0 |
| complex solutions that hold on one side of the point only | 291 | 243 |
| without a value next to the point | 4 | 4 |

The 103 everyday calculations of the timing probe have the same values and take the
same time (2.9 s together).

## [0.63.0] - 2026-12-31

A release about physical quantities.  The new module `symplex::quantities`
gives a number a label that says what it measures, and the compiler checks the
formulas: a length plus a time, a torque passed as an energy or 20 °C in a
product do not compile.  It works for `f64` and for exact formulas alike, and
replaces `symplex::units`, which stays for now.  One change breaks
programs: reading the JSON of an expression declares what the document says
about its symbols.

It also repairs the table of exact definite integrals, which returned wrong
values for some everyday integrands with roots (first entry under "Fixed").

`symplex-macros` is still 0.4.0.

### Breaking

- **`Context::from_json` and `from_json_any` declare what the document says
  about its symbols, and can fail on a conflict.**  Before: the JSON of an
  expression had only the names of its symbols, and reading it declared
  nothing.  After: the facts (and dimensions) in the document are added to
  those of the context, as `symbol_with` does; if they contradict what the
  context knows, the result is an error and nothing is declared.  JSON written
  by 0.62 and before reads as it did.  What to do: read a document you do not
  trust, or one whose names may clash with yours, into a context of its own.

### Added

- **`symplex::quantities`: typed physical quantities.**  A length plus a time
  does not compile, and a product knows its dimension:

  ```rust
  use symplex::quantities::{unit::*, *};

  fn braking_distance(v: Velocity<f64>, a: Acceleration<f64>) -> Length<f64> {
      Length::of(v.pow::<2>() / (2.0 * a))
  }
  let v = Velocity::of(90.0 * (KILOMETER / HOUR));
  let a = Acceleration::of(6.25 * (METER / SECOND.pow::<2>()));
  let d = braking_distance(v, a);
  assert_eq!(d.to_string(), "50 m");
  assert_eq!(format!("{:.1}", d.in_unit(FOOT)), "164.0");
  ```

  One type, `Quantity<K, V>`, is exact and symbolic (`Force`) or fast
  (`Force<f64>`, eight bytes).  There are 73 kinds and 143 units with exact
  factors, among them the constants of CODATA 2022; derivatives, integrals,
  equations and compiled functions keep the dimension; a temperature and a
  difference of temperatures are two kinds, and so are hertz and radians per
  second; `quantity!` declares kinds of one's own.

  A temperature on a scale enters no product: heating by 20 °C is
  `m * c * (20.0 * CELSIUS_DEGREES)`, and what counts from absolute zero says
  so, `n * r * t.absolute()`.  A ratio and a number add, `1.0 - (-t /
  tau).exp()`.  What does not compile says what to write instead, as in
  "write the units in parentheses: 40.0 * (NEWTON * METER)".

  It replaces `symplex::units`, which stays for now and goes away in a later
  release.  The two do not mix, and with `use …::*` of both a name like
  `Length` is ambiguous: write `use symplex::units;` and `units::Length` for
  the older one.  What the module does not do is listed under "Known issues".
- **A symbol remembers the dimension it was declared with.**
  `Time::symbol(&ctx, "T")?` and then `Temperature::symbol(&ctx, "T")` is an
  error that says what `T` is; in `symplex::units` the two are silently one
  symbol.  The context remembers the dimension and not the kind: an energy `E`
  and a torque `E` are still one symbol.

### Fixed

- **`integrate_definite` returned wrong values for integrands with a root of a
  power or of a product**, and so did `integrate_numeric` and
  `integrate_numeric_decimal` where they fall back on the closed form.  The
  table of known integrals forgot factors, and it took `(x^2)^(1/2)` for `x`
  and `sqrt(c*d)` for `sqrt(c)*sqrt(d)` whatever the signs.  So it was in 0.60.0
  and probably earlier.

  | Integral | before | now |
  |---|---|---|
  | `x/sqrt(x*(1 - x))`, 0 to 1 | 4/3 | π/2 |
  | `x*sqrt(x^2)/sqrt(1 - x^2)`, 0 to 1 | 1 | π/4 |
  | `sqrt(x^2)*exp(-x^2)`, -∞ to ∞ | 0 | 1 |
  | `x/(sinh(x)*cosh(x))`, 0 to ∞ | π²/4 | π²/8 |
  | `cos(x)*sin(x)^(-9/10)`, 0 to π | 20 | 0 |
  | `sqrt(c*d*x*(1 - x))`, 0 to 1, at `c = d = -1` | -π/8 | π/8 |

  What builds on it was wrong too: the mean of `sqrt(X^2)` of a standard normal
  law was 0 and is `sqrt(2/π)`.  A power of a power, or of a product, now comes
  apart only where the signs are proved on the whole range.  Where they are
  not, and no other method knows the integral, the call is refused.
- **The same mistake in sums and in the Mellin transform.**  The sum of
  `((-1/2)^(2*k))^(1/2)` over `k` from 0 to ∞ was 2/3 and is 2.  The transform of
  `sqrt((1 - x^2)^2)/(1 + x^2)^2` was that of `(1 - x^2)/(1 + x^2)^2` and is
  refused.
- **Definite integrals of integrands that are not real on part of the range
  could be wrong**: `sqrt(x^2 - 1)` from 0 to 2 was 1.0736, without its imaginary
  part `π/4`, and `sqrt(x^3)` from -1 to 0 was `-2/5*I` for `2/5*I`.  An
  antiderivative is now compared with the integrand where that is complex;
  when it is none there, as for these two, the integral is refused.
- **The JSON of an expression keeps what is declared about its symbols.**
  Before: `to_json` wrote only the names, so a formula in a positive `x`, read
  by `from_json` in a new context, had a plain `x`, and `sqrt(x^2)` was no
  longer `x`.  After: the outermost object has a field `declarations` when
  there is something to say.  Without it the text is what it was, and earlier
  versions skip the field.  `to_tree` and the JSON of the certificates do not
  carry it yet.
- **`solve_system_ex` said "no solutions" for large systems it could not
  finish.**  `y^2 = 2, x^257 + y*x + 1 = 0` has 514 solutions and gave an empty
  list; `(y - 1)*(y^2 - 2) = 0, x^180 + y*x + 1 = 0` has 540 and gave 180.
  Beyond 512 solutions a list is now returned only when it is proved complete,
  and the call is an error otherwise.
- **`solve` returned a root that is none beside the right one** when the unknown
  stands with a declared parameter under two fractional powers:
  `i*sqrt(x + y) = (x + y)^(-1/3)` for a positive `y` had the root `x = -y - 1`,
  where the left side is -1 and the right side `1/2 - 0.866i`.  The call is
  refused, as it was without the parameter.
- **Eigenvectors were divided by quantities that are 0 on the declared domain.**
  For an integer `n` the eigenvector of `[[1, 1], [sin(pi*(n^2 + n)/2), 2]]` for
  the eigenvalue 1 had an entry divided by the sine, which is 0 for every
  integer; it is `(1, 0)` there.  The same for `log(exp(t)) - t` with a real
  `t`, `abs(t) + t` with a negative one, and functions such as `sin(pi*t/2)`
  that are 0 for every second integer.
- **`matrix_log` answered for singular matrices** whose determinant it could not
  prove to be 0: `[[digamma(x + 1) - digamma(x) - 1/x, 1], [0, 2]]` had a
  logarithm with the entry `ln 0`.  A matrix with an eigenvalue that is not
  proved nonzero is refused; so are the square root and the symbolic power of
  such a Jordan block.
- **`fglm` could use any amount of memory**: `x^100 = 1, y^100 = 1` (dimension
  10,000) took 12 GB.  It returns `None` when its matrices would have more than
  2^23 entries (dimension 2,048 in two variables); no conversion that ended
  within the work budget is larger.
- **`Ex::to_tree` and the debug output of an `ExprTree` overflowed the stack**
  for expressions with some 30,000 levels; neither calls itself now, and the
  debug text is the same as before.
- **An image set of empty intervals was "not empty"**: `is_empty()` of
  `{(n, n) : n in Z}`, read from JSON, was `Some(false)` and is `Some(true)`.
  Where the emptiness is not proved it is `None`.
- **The Z-transform of a shift beyond 2^63 wrapped around**:
  `DiracDelta(n - 10^19)` gave `z^8446744073709551616` and gives `z^(-10^19)`;
  the same for steps, and shifts of 2^64 and more are no longer refused.
- **A parameter with the name of an internal helper was taken for the helper.**
  `a(n+1) = 2*a(n) + p`, `a(0) = 1` with `p` named `__k_rsolve` gave
  `2*2^n - n - 1`; right is `2^n + p*(2^n - 1)`.  `solve` (`__t_subst`,
  `__t_exp`, `__t_half`), `series` (`__series_u`) and some integrals had the
  same fault with other names.

### Known issues

Those of 0.62.0 below hold.  What `symplex::quantities` does not do:

- **Radians count as a pure number.**  A frequency in hertz times a torque passes
  as a power and is too small by 2π; right is `f.to_angular_velocity() * torque`.
  Hertz and radians per second are kept apart in sums and names, not in products.
  The page of the module has a table of such lines.
- **The context remembers the dimension of a symbol, not its kind**: an energy `E`
  and a torque `E` are one symbol.
- Units that are known only at run time (`"9.81 m/s^2"` in a file), vectors and
  matrices of quantities, code generation from quantities, logarithmic units
  (dB, pH), uncertainties and an `f32` storage are not there.
- `x * METER` takes any expression `x` for a number.

In the rest of the library, beside those of 0.62.0:

- `to_json` of an expression with a million levels still overflows the stack.
- Whether an entry can be divided by is asked at sample points of the declared
  domain: an eigenvector can still be divided by a function that is 0 on a piece
  which none of the points meets.
- Some definite integrals that are 0 by symmetry are refused now, among them
  `x*sqrt(x^4 - 1)` from -1 to 1 and `cos(3*x)*sqrt(cos(x)^2)` from 0 to π; 0.62.0
  found the 0 by a step that is wrong elsewhere.
- `integrate` without bounds takes `sqrt(x^3)` for `x^(3/2)` for every `x`: right
  where the integrand is real, not for `x < 0`.

### Measured

16,043 tests pass, and 72,254 integrals of the Rubi collection as before (0
wrong).  The 6.2 million printed results of the comparison corpus are those of
0.62.0, and so are the values of the 103 everyday calculations of the timing
probe, in the same time (2.9 s together).

For the quantities, by a reader who had not written them: of 2,000 random
formulas with units, right and wrong ones, the compiler accepts those that an
independent calculator of dimensions accepts, and no other; the values of the
right ones agree to 1e-9.  The factors of the units are compared with those of
pint.

For the repairs, answers that were wrong:

| Cases | before | now |
|---|---|---|
| 67 systems of polynomials with a known number of solutions | 2 | 0 |
| 720 equations with two fractional powers and a parameter | 36 | 0 |
| 1,110 matrices with a parameter: an eigenvector without a value at a point of the domain | 162 | 10 (at the single point `t = -1/2` of `1/(2*t + 1)`) |
| 534 logarithms and square roots of matrices: no value | 68 | 0 |
| 512 image sets, empty or not | 82 | 0 |
| 152 Z-transforms with long shifts: wrong, or a panic in a debug build | 35 | 0 |
| 27 names of a parameter in 26 operations | 11 | 0 |
| 7,140 definite integrals: products of up to four roots, powers, exponentials, logarithms and trigonometric or hyperbolic functions | 554 | 0 |
| 544 infinite sums with a root of a power | 96 | 0 |
| 600 numeric integrals of densities like `x^a*(1 - x)^b` and their substitutions | 72 | 0 |

## [0.62.0] - 2026-12-31

A release about surprises in ordinary use, and it breaks programs on purpose
where the old meaning was silently wrong.  **In `expr!` a variable named `E`, `I` or
`pi` was read as the constant of that name**: Ohm's law written with a voltage
`E` and a current `I` computed with e and i.  The macros have no reserved names
now, and a program that meant the constant gets a compile error and not another
number.  Declaring a symbol a second time replaced its facts but not the formulas
built with the first ones; it only adds facts now.  Six properties that could be
declared and that nothing read, "not commutative" among them, are gone.  The
macro `dim!` accepted `sin(length)` as a pure number and refuses it.  A value that
holds only on a part of the parameters' range (`Heaviside(y)/Heaviside(y)` is 1 for
`y >= 0` and undefined below) carries its condition.  New beside the old: the types
`Symbol`, `Truth` and `Found`, one way to ask an error for its kind, and budgets
that also stop numeric calls.

`symplex-macros` is 0.4.0.

### Breaking

Each entry says what was wrong, what is right now, and what to change in a
program.

- **`expr!`, `eq!` and `matrix!` have no reserved names.**  Before: `pi`,
  `Pi`, `PI`, `E`, `I`, `oo` and `inf` were the constants even where a
  variable of that name was in scope.  `expr!(ctx, E - I*R)` with a voltage
  `E = 10`, a current `I = 2` and a resistance `R = 3` was `e - 3*i`.  After:
  every name is the Rust variable of that name, and the result is 4.  What to
  do: a program that meant the constant gets the error "cannot find value
  `pi` in this scope"; write `let pi = ctx.pi();` before the macro
  (`ctx.e()`, `ctx.i_unit()`, `ctx.infinity()` for the others).  An imported
  `std::f64::consts::PI` is that `f64`.  `rule!` keeps its constants.
- **Declaring a symbol again only adds facts.**  Before:
  `ctx.symbol_with("n", &[Real])` on an integer `n` took the integer away, but
  expressions built earlier had used it: `cos(pi*n)`, built as `(-1)^n`, was
  `i` at `n = 1/2`, where the cosine is 0.  After: `n` stays an integer.  A
  contradiction (`Negative` on a `Positive` symbol) is
  `Err(ContradictoryAssumptions)` and changes nothing.  The same for `sym!`.
  What to do: for other facts use another name or another context.
- **Properties that nothing read are removed.**  Before: with `A` and `B`
  declared `NotCommutative`, `A*B - B*A` was 0.  After: symplex says that it
  has no symbols that do not commute.  Gone are `Assumption::Commutative`,
  `NotCommutative`, `Hermitian`, `NotHermitian`, `AntiHermitian` and
  `NotAntiHermitian`, `Props::COMMUTATIVE`, `HERMITIAN` and `ANTIHERMITIAN`,
  and `Ex::is_hermitian`.  `Matrix::is_hermitian` stays.  `Assumption` is
  `#[non_exhaustive]`.  What to do: delete the declarations, they had no
  effect; give a `match` on `Assumption` a wildcard arm.
- **A quantity is no longer multiplied or divided by a raw expression.**
  Before: `10 N` times the raw `Ex` of `3 m` was `30 N`.  After: it does not
  compile.  Integers stay (`2 * &f`, `f / 2`).  What to do: say that the factor
  is a pure number, `let k = Dimensionless::from_ex(ex);`, and write
  `dim!(ctx, Force: k * f)`.
- **`dim!` refuses what it cannot check.**  Before: `sin(length)`,
  `exp(mass)`, `ln(mass / length)`, `sqrt(area)`, `abs(length)`, `length^9`,
  `area^(1/2)` and `2^length` all compiled as pure numbers.  After: a function
  needs a pure number or an angle; `abs`, `sqrt` and every power with a
  literal exponent have the dimension that follows from the operand; any
  other power needs pure numbers on both sides.  Of 4,500 random formulas
  912 were accepted with a wrong dimension and none is.  What to do: correct
  the output type, or divide by a unit first.
- **`dim!` has no reserved names either.**  Before: a voltage named `E` was
  2.718….  After: `pi`, `Pi`, `PI` and `E` are your variables.  What to do: for
  the constant write `let pi = Dimensionless::from_ex(ctx.pi());`.
- **An order relation with a side that is proved not real is false.**
  Before: `I < 1` stayed a relation and `I.is_less_than(1)` was `None`.
  After: `False` and `Some(false)`, from `eval`, `simplify`, `is_tautology`,
  `is_contradiction`, `satisfiable`, `Piecewise` and `eval_f64` alike.
  `not (I < 1)` is true and is no longer rewritten to `I >= 1`.  `±oo` keep
  their order, a relation with `nan` stays, and `=` and `!=` answer as before.
  What to do: where `None` was read as "not real", ask `is_real`.
- **`Momentum::diff_wrt(&Length)` is a `Damping` (kg/s).**  It was typed
  `Stiffness` (N/m).  What to do: change the type at the call.
- **`infer_dimension` refuses a physical constant that is not in the map.**
  Before: `m·c²` with only `m` in the map was a `Mass`.  After: an error that
  names the constant; `checked_from_ex`, `check_dimensions` and
  `assert_dimension` do the same.  What to do: start from
  `physical_constants_dimmap()`.
- **Two methods of `symplex::base::truth::Truth` have new names.**
  `to_option` is `known`, and `or_else` is `if_unknown`.  It prints `True`,
  `False`, `Unknown` (was lower case).
- **A folded value no longer ignores a region of parameter values.**  Before:
  `0*0^y`, `0^y - 0^y` and `x/0^y - x/0^y` were `0`.  After: `0*0^y` is
  `Piecewise((0, re(y) > 0 | y = 0), (nan, True))`, because `0^y` is infinite for
  `re(y) < 0`; the others likewise.  `Heaviside(y)/Heaviside(y)` was `1` and is 1
  for `y >= 0` and undefined elsewhere, `floor(y)^2/floor(y)` was `floor(y)`, and
  `1/Heaviside(y) - 1/Heaviside(y)`, `0/(Heaviside(y) - 1)`, `0/(floor(y) + 1)`,
  `0/Heaviside(y)^x`, `0*Heaviside(y)^x` and `x*Heaviside(y)^x - x*Heaviside(y)^x`
  were `0`: each carries its condition now.  Sums and functions that are never
  0 on a region (`Heaviside(y) + 1`) get none.  What to do: declare what is known
  of the exponent (`0*0^n` is `0` for a natural `n`), or read the value and its
  condition from the `Piecewise`.
- **`0^z` with a `z` that is not real follows the real part of `z`.**  Before:
  `0^(1 + I)` and `0^(-1 + I)` were `nan`.  After: `0` and `zoo`; `0^I` stays
  `nan`.  What to do: nothing, unless a program tested for `nan`.
- **`expand` leaves `(x + 1)*0^y` as it is.**  Before: `x*0^y + 0^y`, which has no
  value for `re(y) < 0`, where the product is infinite.  What to do: declare the
  exponent positive to have it multiplied out.
- **A budget also stops numeric calls.**  Before: under a `Budget`, `eval_f64`,
  `eval_decimal`, `eval_complex64`, `integrate_numeric` and its forms, the
  quantiles and samplers of distributions, and the root finders and minimizers
  of `optimize` spent nothing and ran to their end: `eval_decimal(50)` of
  `gamma(1/3)` under 5 units gave its 50 digits, and the mean of a truncated
  Student t with 857 degrees of freedom took 156 s under any budget.  After:
  they count their work and return `SymplexError::BudgetExhausted` when the
  budget is spent.  A stopped call never gives a value with fewer digits, and
  what decides by numbers (`is_zero`, `simplify`, `rank`, `condition_number`) is
  not cut short.  Without a budget nothing changes.  What to do: where
  `Budget::run` or `Context::set_budget` is used, expect that error from numeric
  calls too, or give them more units.

### Added

- **`Symbol`, a variable as a type of its own**: an expression that is known
  to be a symbol.  It dereferences to `Ex`, so every expression method and
  every `&Ex` parameter takes it, and it has the operators of `Ex`.
  `Ex::as_symbol`, `Ex::is_symbol` and `Symbol::try_from` make or recognise
  one.  Nothing in the library returns or takes it yet: `Context::symbol`
  still returns an `Ex`.  A later release changes that.
- `FunctionSymbol` and `Context::function`: the name of an undefined
  function, checked once; `f.apply(&[&x])` is `f(x)`.  `UnknownFunction` is
  what a differential equation is solved for; no function takes it yet.
- **`symplex::Truth`, the three-valued answer** (`True`, `False`, `Unknown`),
  at the crate root and in the prelude.  It has no conversion to `bool` and no
  comparison with one: read it with `is_true()`, `is_false()` or a `match`.
  `is_unknown` and `Default` (`Unknown`) are new.  No query returns it yet.
- **`symplex::Found<T>` and `symplex::Missing`**: a list that says whether it
  is complete.  `all()` gives every item or an error, `found()` what there is.
  No function returns it yet.
- **`dim!` computes roots and fractional powers**
  (`dim!(ctx, Time: 2 * pi * sqrt(l / g))`) and integer powers of every size
  and sign.  It gives `Torque`, `Frequency` and `Angle`, knows `asinh`,
  `acosh` and `atanh`, and takes a `Qty<D>` as a variable.
- `expr!`, `eq!` and `matrix!` take a variable of any type that dereferences
  to `Ex` (`Symbol`, `Arc<Ex>`) as the argument of a function, a side of a
  relation or a cell.  Until now only an `Ex` or a `&Ex` compiled there.
- **`SymplexError::kind()` says what kind of failure an error is** (`ErrorKind`, 24
  kinds with stable names: `as_str`, `FromStr`), and `class()` what it claims:
  proved, unknown, a limit, a bad call, a bug (`ErrorClass`).  `is_proved()` and
  `is_refusal()` ask the two common questions, and accessors give the data:
  `limit()` (`LimitExceeded`, `LimitKind`), `budget()`, `symbol()`,
  `digits_requested()`, `digits_achieved()`, `position()`.
- An implementation of `Family` or a closure builds an error with
  `SymplexError::new(kind, operation, reason)`, `undetermined`, `unsupported`,
  `size_limit` or `free_symbol`; `in_operation` and `with_source` give an error
  a cause, which `source()` returns.  `symplex::Result<T>` is
  `Result<T, SymplexError>`.  The enum has one more variant, `Opaque` (it is
  `#[non_exhaustive]`), and is `#[must_use]`.  No message changed.

### Fixed

- **Orders read off a difference.**  `(1 + I).is_greater_than(I)` was
  `Some(true)` and `compare_numeric` said `Greater`, because the difference is
  1; they are `Some(false)` and `None`.  `sqrt(-p) + 1 > sqrt(-p)` for a
  positive `p` was `True` and is `False`.  `exp(w) > -oo` for an imaginary `w`
  simplified to `True` and stays as it is: at `w = i` it is false.
- `nan.compare_numeric(nan)` was `Equal` and `nan.is_less_than(nan)` was
  `Some(false)`; both are `None`.
- The entropy of a binomial or hypergeometric law, the moment generating
  function of a beta law, the law of a function of a random variable, line
  integrals and arc lengths, and the inverse Laplace and z transforms no longer change the facts of a user's symbol named
  `_k`, `_xr`, `__t` or `__rational_inverse_var`.
- `diff_wrt` and `integrate_wrt` accept a converted variable: the derivative
  of `τ²` by `Time::minutes(τ)` was `Derivative(τ^2, 60*τ)` and is `τ/30`.
- The documentation of the physical constants says which are exact by
  definition and that `G` is measured (CODATA 2018).
- **Zero identities.**  `simplify`, `is_zero`, `equals` and the matrix
  functions know four more classes of identities.  `gamma(x + 1) - x*gamma(x)`,
  `asin(x) + acos(x) - pi/2`, `atan(x) + atan(1/x) - pi/2` for a positive `x`
  (`+ pi/2` for a negative one) and `besselj(1/2, x) - sqrt(2/(pi*x))*sin(x)`
  for a positive `x`, with their relatives, were left as they were:
  `is_zero()` was `None` and the rank of a matrix with such an entry one too
  large.  They are 0.
- A sum of several identities between constants is 0:
  `atan(1/2) + atan(1/3) - pi/4 + erf(1) + erfc(1) - 1` had `is_zero()` `None`.
- `simplify` knows the multiple angles of `tanh` and `coth`:
  `tanh(2*x) - 2*tanh(x)/(1 + tanh(x)^2)` stayed as it was and is 0.
- `eigenvects`, `diagonalize` and `is_diagonalizable` no longer simplify a
  discriminant of any size: a 3×3 matrix with functions in its entries could
  take minutes.
- The error bounds of the constants `EulerGamma` and `Catalan`, of `ln Γ` at
  real arguments and of Carlson's series behind the elliptic integrals are
  derived from cited theorems; they were estimates.  No printed digit changes.
- A derivative claimed a value where its function has none:
  `ln((x + 3)/ceiling(y))` had the derivative `1/(x + 3)` for every `y`, also for
  `-1 < y <= 0`, where the function is `ln` of a division by 0.  The derivative
  carries the condition.
- `integrate(ln(floor(x)), x)` is `x*ln(floor(x))` again.
- `limit(sin(x)/(x + abs(r) - r), x, 0)` for a real `r` was 0 for every `r` but 0;
  for a positive `r` it is 1.  The 0 is claimed only where `abs(r) - r` is not 0
  now.  `limit(1/(x + abs(r) - r), x, 0)` was `1/(abs(r) - r)`, a division by 0
  for `r >= 0`, and has its condition.
- `limit(x/floor(y), x, oo)` and similar limits are answered with their condition
  instead of refused.
- `limit(y/floor(x), x, oo)` was 0 for `y != 0` only, and `nan` at `y = 0`; it is
  0 for every `y`.  A condition on the limit variable that holds near the limit
  point is not a condition of the limit.
- `integrate(x*DiracDelta(2*x - 1), x)` was `Heaviside(2*x - 1)/2` and is
  `Heaviside(2*x - 1)/4`: the antiderivative of `f(x)*DiracDelta(g(x))` lacked the
  factor `1/abs(g'(r))` at a single root `r` of `g`, and for a falling `g`
  (`DiracDelta(1 - x)`) it stepped down instead of up.  Where one root is double,
  or the roots are not proved to be all (`x*DiracDelta(tan(x) - 1)` has infinitely
  many, and one was counted), the integral is left unevaluated.
- `best_rational_approx` with a bound below 1 for the denominator panicked; the
  bound is read as 1, as `Rational::best_approximation` does, and the result is
  the nearest integer.
- `solve_ode_ivp` for `y^(3/4) - y' = 0`, `y(0) = -1` returned a function with
  `y'(0) = (1 - i)/sqrt(2)`, where the equation gives `(-1 + i)/sqrt(2)`.  The
  solution is checked at the initial point with the given values, and the branch
  that solves the equation is returned.
- `matrix_exp` of `[[x, 1], [0, ln(exp(x))]]` had the corner 0, where it is
  `exp(x)`.  Two eigenvalues that agree on a part of the real line no longer count
  as different, and the call is refused; `eigenvals_with_multiplicity` lists
  `gamma(x + 1)` and `x*gamma(x)` as one eigenvalue.
- **Numeric integrals that 0.61.0 refused have their values again**: with a
  logarithm or a square root inside a function at an end of the range
  (`atanh(x)/x` over `[0, 1]`, π²/8; `elliptic_k(x)`, 2), and with terms that cancel
  inside a function at 0 (`x^2/(1 - cos(x))`, 2.05727078443; `(1 - x/tan(x))/x^2`,
  0.341196846048; `ln(sin(x)/x)/x^2`, -0.168593099779).
- The skewness and the kurtosis of an F distribution with a huge or tiny parameter
  have values: with `4*10^30/7` and 8 degrees of freedom the skewness was refused
  ("Gamma: the value overflows") and is 5.65685424949.

### Infrastructure

- The nightly statistics fuzz target runs on a budget of work instead of a clock
  of two seconds, so an input takes the same path on every machine, and in two
  tiers: a slow input among order statistics, mixtures and transformed laws no
  longer fails the job, a failed check does.  See `fuzz/README.md`.
- The randomized check of `series` chooses its sample points from the function.
  It took points up to 1/100 from the point of expansion and called the right
  series of `tan(tan(tan(x)))` at 3/2, which has a pole 8.4e-6 away, wrong.

### Known issues

Those of 0.61.0 and 0.61.1 below hold, except these, which are repaired:

- *Numeric integrals that 0.60.1 answered and this release refuses*: the five over
  `[0, 1]` have their values again.  The two over an infinite range,
  `1 - exp(-exp(-(x - 50)^2))` and `ln(cosh(x/30)) - x/30 + ln(2)`, are still refused.
- *One of the 13 randomized targets was red*: the slow refusal behind it was
  repaired in 0.61.1, and the target runs on a budget of work now.  Of the 114
  saved slow inputs two take more than 30 s under the sanitizer (87 s and 32 s),
  both in the tier in which a slow input does not fail the job.

New, or not listed before:

- **A budget does not stop every call.**  Simplification, zero tests, exact sums
  of masses, `condition_number` and the forming of `cdf` and `sf` of a gamma or χ²
  law with a huge parameter (0.4 s each) run to their end.
- **Series that are refused.**  `series(1/(x + abs(r) - r), x)` for a real `r` had
  coefficients that divide by 0 for `r >= 0` and is refused, as
  `series(1/(x + Heaviside(y)), x)` was before.
- `limit(floor(x)/floor(x), x, 0)` was 1 and is refused: `floor(x)` is 0 for
  `0 <= x < 1`.
- `together` combines `1/(0^y + 1) + x` into one fraction, whose denominator is
  infinite for `re(y) < 0`.

### Measured

15,861 tests pass, and 72,254 integrals of the Rubi collection as before (0
wrong).  Of 6.2 million printed results of the comparison corpus 132 differ from
0.61.1, each looked at with an independent computation: 76 by the zero identities
and the region rule, 56 by the repaired limits and delta integrals.

| Hunt | before | now |
|---|---|---|
| 7,712 formulas with powers of 0 and step functions, wrong claims at sample points | 34,112 | 3,960 (functions of a real variable at points that are not real, and single points) |
| 4,500 formulas in `dim!`, against pint: wrong dimension accepted / right one refused | 912 / 568 | 0 / 0 |
| 17,000 formulas built before a symbol was declared again: old formula wrong | 1,727 | 0 |
| 440 integrals of a function times a Dirac delta, wrong | 221 | 0 |
| 47,841 calls under a budget that differ from the call without one | | 0 |

The 103 everyday calculations of the timing probe take what they took, with the
same values.

## [0.61.1] - 2026-12-30

One repair.  Some numeric integrals that the library refuses took much longer
to be refused in 0.61.0 than in 0.60.1.  No value changes, and nothing in the
interface.

### Fixed

- **A numeric integral of a wave under a slowly falling function is refused
  at once.**  Example: the characteristic function of `F(1/7, 1/7)` at 1,
  which was refused after 6.6 s in 0.61.0 (0.2 s in 0.60.1) and is refused after
  0.1 s now.  The integrand is `cos(t*x)` or `sin(t*x)` times a density that
  falls like `x^(-15/14)`: most of its mass lies so far out that no sample
  point of the rule resolves the wave.  0.61.0 found that out by splitting the
  infinite piece nine times; now it is read from the formula before a point is
  sampled.  The test applies to one wave `sin(a*x + b)` or `cos(a*x + b)` times one
  function that does not oscillate, and asks whether at least 0.3 of the mass
  lies out of reach.  The bound is measured, not proved: of 676 such
  integrals, none of the 99 beyond it had a value to a single digit in 0.61.0.
  The error is `PrecisionExhausted` with no digit achieved, as before; where the
  work limit used to run out first, the text said that and now says this.

### Known issues

- Those of 0.61.0 below, without the slow refusal of the F laws with less than
  half a degree of freedom in the denominator.  Refusals with a smaller
  share out of reach take what they took: `F(1/2, 1/2)` 3.8 s, `F(1, 1)` 1.6 s.
- `besselj(0, x)` and `besselj(1, x)` over `[0, oo)` are refused after about 40 s;
  0.60.1 refused them after 0.4 s.  Not new in this release, but not listed in 0.61.0.

### Measured

The 63 characteristic and moment generating functions of the timing probe:
58.1 s in 0.61.0, 31.1 s now, 30.9 s in 0.60.1; every printed value is the same.
The input of the statistics fuzzer that turned the nightly run red: 23.5 s in
0.61.0, 1.2 s now, 1.8 s in 0.60.1 (plain build).

## [0.61.0] - 2026-12-30

A release of corrections, with two additions to the interface.  The most
serious first.  **A numeric integral could miss a part of its integrand and
return the rest as the whole**, at everyday parameters: the density of two
normal laws 64 apart integrated to 0.5.  `integrate_numeric`,
`integrate_numeric_decimal`, `eval_f64` and `eval_decimal` now find where
each term of the integrand keeps its mass before they place a sample point,
check that they looked there, and refuse where they cannot.  A closed form of a sum or a product from a symbolic lower
limit was returned without the condition under which it holds: `Σ_{k=m}^{n}
1/k` was `nan` at `m = −5, n = −2`, where the sum is −77/60, and
`Π_{k=m}^{n} k` was `0` at `m = n = −6`, where the product is −6.  A limit
could be a value at a pole that a step function or an integer parameter
hides: `limit(x*gamma(floor(y) - 3), x, 0)` was `0` for every `y`, and for
`y < 4` the expression has no value at all.  An inequality with a constant
that is not real and does not show it (`acos(2)`) had solutions where it has
no meaning.  `is_diagonalizable` said no for `[[1, x], [0, 1]]`, which is the
identity matrix at `x = 0`.  A density was not 0 outside the support of its
law.  The definite integral of issue #10, refused although the declared signs
of its parameters settle it, has its value.  `solve` at high degree,
`eigenvects`, `diagonalize` and `is_routh_stable` return on inputs on which
they ran without end.  New are a budget for any call (`Budget::run`,
`CancelToken`, `Context::set_budget`), which in this release stops symbolic
integration only, and the library's own number types, `symplex::num`, which
nothing in the library uses yet.

### Breaking

One change can stop a program from compiling: the first.  The others change
results on purpose; each old result was wrong for some values, claimed more
than was proved, or did not arrive in reasonable time.  Each entry says what
changed, and what a caller should do where there is something to do.

- **`ExprTree` implements `Drop`.**  Before: a field could be moved out of an
  owned tree by a pattern (`match tree { ExprTree::SetUnion { sets } =>
  stack.extend(sets), … }`).  After: the compiler rejects that (E0509).  The
  reason is that dropping a deep tree called itself once per level and
  overflowed the stack (see *Fixed*).  What to do: match on a reference and
  clone what you keep (`match &tree { ExprTree::SetUnion { sets } =>
  stack.extend(sets.iter().cloned()), … }`), or take a child out of a mutable
  tree with `std::mem::replace`.
- **Sums and products from a symbolic lower limit carry their condition.**
  Before: `Σ_{k=m}^{n} k·k!` was `(n + 1)! − m!`, and `Σ_{k=m}^{n} 1/k`,
  `Σ_{k=m}^{n} 1/(k(k + 1))` and `Π_{k=m}^{n} k` were plain closed forms too,
  undefined or wrong for some integers `m`.  After: `summation` and
  `product_over` return `Piecewise((form, condition), (Sum, True))`, with `m
  ≥ 0` for the first and `m ≠ 0` for `1/(k(k + 1))`; such a result contains a
  `Sum`, so `has_unevaluated()` is `true` for it, and `try_summation` and
  `try_product_over` return `Err(ComputationFailed)` naming the condition.
  What to do: declare what you know about the lower limit.  With `m` declared
  a positive integer all four are the plain forms they were.
- **Limits through a possible pole have a condition or are refused.**
  Before: `limit(gamma(floor(y) - 3 + x), x, 0)` was `Gamma(floor(y) - 3)`,
  and `limit(gamma(k + x), x, 0)` for an integer `k` was `Gamma(k)`.  After:
  `Piecewise(Gamma(floor(y) - 3) if floor(y) - 3 > 0)` and
  `Piecewise(Gamma(k) if k > 0)`.  `limit(x*floor(y), x, oo)` was
  `sign(floor(y))*oo` and is `Piecewise(sign(floor(y))*oo if floor(y) != 0)`.
  Refused, because the answer differs from region to region: `limit(x*KroneckerDelta(5, y),
  x, oo)` (it was `sign(KroneckerDelta(5, y))*oo`, and is 0 for every `y` but
  5), an infinite limit whose finite part depends on an undeclared sign, and a
  `series` at a possible pole.  What to do: declare the sign of the
  parameter, or that the integer is positive.
- **`is_diagonalizable` says `Some(false)` only when the matrix is
  diagonalizable for no value of its symbols.**  Before: `[[1, x], [0, 1]]`
  was `Some(false)`, the answer for most values of `x`.  After: `None` (`x :=
  0` gives `Some(true)`, `x := 1` gives `Some(false)`).  0.60.1 made the same
  change for `Some(true)`.  `None` can also mean that a right "no" was not
  proved: on 900 symbolic matrices 196 wrong `Some(false)` became `None`, and
  so did 29 for which no exceptional value was found.  `diagonalize` keeps the
  answer for generic values (`Err(NotDiagonalizable)`) and documents it.
  What to do: read `None` as "depends on the values, or not decided";
  substitute the values and ask again.
- **`support()` of a law that is a point mass is that point.**  Before: the
  support of `Bernoulli(1)` was the integers of `[0, 1]`.  After: those of
  `[1, 1]`.  The same for `Binomial`, `Geometric`, `NegativeBinomial` and
  `Poisson` where the parameter is proved to be 0 or 1.
- **A density or probability mass is 0 at a number outside the support.**
  Before: the formula of the support was evaluated at every number;
  `Exponential(2)` had the density `2·e²` at `−1`, and `DiscreteUniform(1, 6)`
  the mass `1/6` at 7 and at `5/2`.  After: `0`, also at an end that an open
  interval excludes.
  With a symbol in the argument, or parameters that leave the support open,
  the result is the formula that holds on the support, as before.
- **`solve` factors polynomials up to degree 1,000 only.**  Beyond it the
  power of the variable, factors in `x^m` and rational roots are split off,
  and the rest stays in one piece: `RootOf(rest, k)` lists every root once,
  but the polynomial in it can be reducible, and a quadratic factor of it is
  not written in radicals.  A polynomial with more than two terms above degree
  10,000 is refused, and the reason says so.  `nroots` and the numeric value
  of a `RootOf` are errors beyond a work bound (degree 1,250 at 15 digits).
  Before, these calls did not return within a minute.
- **An inequality is refused where it is not decided whether a side is
  real.**  Before: `exp(I*t) + t > exp(I*t)` had the solution set `(0, oo)`; at
  `t = 1` its sides are not real.  After: an error (`satisfiable` is `None`).
  What to do: declare the parameters real, or give their signs.
- **A numeric integral that cannot be vouched for is an error, and an
  estimate decides nothing.**  Before: a value, right or not.  After: an error
  where the place of the integrand's mass cannot be reached or not be shown to
  have been sampled.  Some right values are lost with it: 106 calls of 24,316
  in the benchmark, 5 of 11,000 on random ordinary integrands, and a few
  textbook integrals, which are listed under *Known issues*.
  `is_zero`, `is_nonzero` and `equals` of an expression that holds an
  unevaluated definite integral are `None`: the estimate was read as a proof.
  The error that `integrate_numeric_with` states is larger than before (16
  times the internal estimate, which was up to 80,000 times too small next to
  a narrow peak).  What to do on an error: split the range near the mass of the
  integrand (`integrate_numeric_decimal` takes the points), or use a closed
  form.
- **The incomplete beta function is refused when its shapes sum to more than
  the largest double.**  Before: `Beta(4.37·10³⁰⁸, 14)` had, at its mean, a
  distribution function of `1.0` and a survival function of `0.5355`; they
  must sum to 1.  After: an error.  Of 6,912 calls with a shape between
  `4.37` and `4.37·10¹⁰⁰⁰`, 74 were wrong and none is; 1,423 values became
  refusals, all with a shape beyond `1.8·10³⁰⁸`, and many of them were right.

### Added

- **A budget for any call.**  `Budget::work(units)` allows a number of units
  of work; one unit is one expression node asked for, so the count does not
  depend on the machine or the time.  `Budget::with_cancel(&token)` ties a
  call to a `CancelToken` that another thread can cancel.  `Budget::run(||
  …)` puts a budget in force for a block and returns a `Budgeted<T>`: the
  value, and which limit ran out (`hit()`, `into_result()`).
  `Context::set_budget` sets a default for every call on a context, and each
  call gets the whole allowance.  Blocks nest, and each thread counts for
  itself.  `BudgetHit` gains `Work` and `Cancelled`, `BudgetKind` gains
  `Work`.
  **In this release only symbolic integration stops**, and with it what
  integrates (the solver of differential equations): `integrate` returns the
  unevaluated integral, and `try_integrate` returns `Err(BudgetExhausted {
  kind: Work })`, or `ComputationFailed` for a deadline or a cancellation.
  Every other operation is counted, runs to its end, and is complete;
  `hit()` reports that it went over.  Loops that build no expression nodes
  are not counted yet: numeric evaluation, quadrature, big integers, exact
  matrices, linear programs, the statistics in `f64`.  A budget does not
  yet protect a program from a slow call in general.  A result cut short by a
  budget is never remembered: the same call without the budget gives the
  whole answer.  Without a budget every result is what it was.
- **`symplex::num`: the library's own number types.**  `Integer` (any size),
  `Rational` (always in lowest terms), `Decimal` (an exact decimal number, for
  reading, printing and comparing, without arithmetic) and `Complex64`.
  Until now the library's integers and fractions were `num_bigint::BigInt` and
  `num_rational::Ratio<BigInt>`, types of crates that are themselves before
  1.0.  Nothing in the library takes or returns the new types yet; later
  releases move the interface onto them.  `Integer` and `Rational` have their
  operators with every primitive integer type on either side (`1 / &q`, `&n %
  7_u8`), three kinds of division with remainder, and a `checked_` form of
  every division that panics on a zero divisor.  `Rational::new(1, 0)` is an
  error where `Ratio::new(1, 0)` panics.  `Decimal::from_rational` rounds a
  fraction to a number of significant digits (ties to even).  The quotient of
  two `Complex64` does not overflow on the way: `1/(1e200 + 1e200i)` is
  `5e-201 - 5e-201i`, where `num_complex` gives `0`.  Until the interface has
  moved, `symplex::num::Complex64` and the `Complex64` of the prelude
  (`num_complex`) are different types.

### Fixed

The counts are "before → after" over generated cases, each compared with an
independent computation (mpmath, exact arithmetic, SymPy).

#### Definite integrals

- **Linear denominators whose parameters have declared signs (issue #10).**
  `∫₀¹ dx/(a·x + b·(1 − x))²` for `a`, `b` both declared positive, or both
  negative, was left unevaluated and is `1/(a*b)`.  The zero of the
  denominator, `−b/(a − b)`, could not be placed because the sign of `a − b`
  is open; the signs of the denominator at the two ends are known and show
  that there is no zero between them.  The value holds for `a = b` too.  Where
  a formula needs `a ≠ b` (`ln(a/b)/(a − b)`) the result is a `Piecewise` with
  both cases.  The same for products of such factors, on half-lines, and for
  logarithms, powers and exponentials of such a line.  With undeclared,
  complex or mixed signs the integral stays unevaluated: it diverges for some
  of the values.  Of 335 integrals that the declared signs settle, 153 were
  answered and all are.
- `∫_c^∞ dx/((g·x + h)³·(b·x/3 + h/3)³)` for positive parameters was divided
  by `(b − g)⁵` and `nan` at `b = g`; it has the case `b = g` now.  Some
  answers for products of lines that were right are written differently (26 of
  550 in one set): with a condition, or with one logarithm instead of several.

#### Numeric integrals

- **A numeric integral no longer loses a part of its integrand.**  Over the
  real line the density of `1/2·Normal(−64, 1) + 1/2·Normal(0, 1)` was `0.5`
  and is `1`; that of `Normal(−2805, ln 2)` was `0` and is `1`; `1/2·Gamma(5/2,
  10⁻²⁰) + 1/2·Normal(0, 1)` was `0.5` and is `1`; over `[0, ∞)`
  `LogNormal(−300, 1)` was `0` and is `1`; `10⁴·exp(−10⁴x) + 1` over `[0, 1]`
  was `1` and is `2`; `exp(−10⁴(sin x + 1/3)²)` over `[−π, π]` was `0.0188` and
  is `0.0376`.  The quadratures compared two rules that had both stepped over
  the same part and therefore agreed.  Of 24,316 calls on 10,494 integrals with
  known values, made to be hard, 3,390 were wrong and none is; 1,862 refusals
  became right values.
- `integrate_numeric` of `exp(sin(x + 10^17))` over `[0, 10]` was `9.0542` and
  is `11.0857`: a wave so far out is not evaluated in `f64` any more.
- `integrate_numeric_decimal` with `QuadRule::GaussLegendre` prints only digits
  that the default rule confirms.  Of 3,601 integrals 821 were wrong by this
  rule; 3 still are (*Known issues*).
- An integral that diverges at an end by a rest that almost cancels is refused:
  `(sin(x) − x·(1 + 10^-20))/x²` over `[0, 1]` was `−0.0813`.
- **Double precision is asked whether it holds the integrand.**  Up to 18
  digits a numeric integral is first tried in `f64`.  Its rule estimated its own
  error, and nobody asked whether the integrand survives the rounding:
  `(x + 10^20)^3 − 3·10^20·x² − 3·10^40·x − 10^60`, which is `x³`, was
  `−1.5·10^40` over `[0, 1]` and is `1/4`; `10^20·(ln(x + 10^20) − ln(10^20))`
  was `524288` and is `1/2`; the standardized density of `Triangular(A, A + 1,
  A + 1/3)` for `A = 10^17` had the total mass 3.  A running bound of the
  rounding is part of the error now, and beyond the tolerance the
  arbitrary-precision quadrature decides.  Of 2,460 calls on 820 such
  integrals 507 were wrong and none is.
- Moments of order statistics, of functions of a normal variable and of
  truncated laws are computed faster: a constant of the integrand that is itself
  an integral is computed once.
- **An estimate decides nothing.**  With `I` the integral of the density of
  `Normal(−2805, ln 2)`, which is 1, `(I − 1).is_zero()` was `Some(false)`; it is
  `None`.  A geometric series whose ratio is such an integral had a value where
  it diverges.

#### Sums and products

- **Closed forms with a symbolic lower limit** (see *Breaking*).
  `Σ_{k=m}^{n} C(k + 2, k)/2^k` was `nan` at `m = −1, n = 3` (21/4) and `−8`
  at `m = −6, n = −1` (0); `Σ_{k=m}^{n} k·k!` was `zoo` for the empty sum `m =
  −3, n = −4` (0); `Σ_{k=m}^{n} 1/k` was `nan` at `m = −5, n = −2` (−77/60);
  `Π_{k=m}^{n} k` was `0` at `m = n = −6` (−6).  4,884 forms of sums at every
  pair of limits from −6 to 6: 541 were wrong somewhere, none is; 981 products:
  212 → 0.
- **A numeric start below the first nonzero term.**
  `Σ_{k=−100}^{5000} C(k + 2, k)·k^30/2^k`, both limits numbers, was
  `−8.4·10^−1388` and is `2.5·10^40`; `Σ_{k=−6}^{n} C(k + 2, k)/2^k` was `−8` at
  `n = −1` (0).
- A term that contains the upper limit: `Σ_{k=1}^{n} 1/(n + k)` was `nan` at
  `n = −3` (47/60).

#### Limits and series

- **A pole hidden by a step function or an integer parameter** (see
  *Breaking*).  `limit(x*gamma(floor(y) - 3), x, 0)` was `0` and is
  `Piecewise(0 if floor(y) - 3 > 0)`.  The same for `ceiling`, `sign`, `max`,
  `min`, `Heaviside`, `Piecewise` and a symbol declared an integer, in every
  function with tabulated poles, in `factorial`, `harmonic`, `tan` and
  `atanh`, and in a divisor: `limit(1/(x + floor(y) - 3), x, 0)` was
  `1/(floor(y) - 3)`, infinite for `3 ≤ y < 4`.  Many limits of this kind that
  were refused have their value with its condition now.
- `series` refuses a constant that is infinite as a coefficient
  (`series(x^2*E1(0), x, 0, 4)` was `x^2*expint(1, 0)`) and an expansion that
  has another form at a hidden pole (`series(gamma(k + x), x, 0, 2)` for an
  integer `k` had no term in `1/x`).
- The incomplete beta function at an end point where its integral diverges is
  no limit value any more: `limit(betainc(-1, 1/2, x, 1/3), x, 0, '+')` was
  `betainc(-1, 1/2, 0, 1/3)` and is refused.
- **The finite part of an infinite limit.**  `limit((y - 1)*uppergamma(0, x) +
  x, x, 0, '-')` was `sign(y - 1)*oo` and is `-(y - 1)*pi*I + sign(y - 1)*oo`;
  `limit((y - 1)*x + I, x, oo)` was `sign(y - 1)*oo` and is `sign(y - 1)*oo +
  I`.  `limit(x + uppergamma(0, r/x), x, oo)` for a real `r` was `oo - I*pi`,
  right for `r < 0` only; it is refused until the sign of `r` is declared.
- The zeros of the beta function, and of the reciprocals of `gamma`,
  `factorial` and `digamma`, are seen in a divisor: `limit(ln(x +
  2)/beta(floor(y) + 1/2 + 2*(x - 1), 1/2), x, 1)` had a value where the beta
  function is 0.
- `limit(polylog(1/2, x + 1), x, 0)` was `zeta(1/2)`, where the function is
  infinite, and is refused; `series(polylog(-1, x + 1), x, 0, 4)` was a power
  series beginning with `-1/12` and is `1/x + x^(-2)`.

#### Inequalities and `solve`

- **A constant that is not real and does not show an `i`.**  An inequality
  holds only where both sides are real: `t + acos(2) > 2*t + acos(2)` was
  `(-oo, 0)` and is `EmptySet`; `(t - 1)*acos(2) + t > 0` was `EmptySet` and is
  `{1}`; `acos(2)*t > acos(2)*t - 1` was every value and is `{0}`.
  `satisfiable` agrees.
- **`±oo` has a sign in an inequality.**  `abs(t) - oo < 0` was `EmptySet` and
  is `(-oo, oo)`; `t*oo > 0` was `EmptySet` and is `(0, oo)`; `t + oo > t` was
  refused and holds.
- `abs(t - 1) + log(t) > log(t)` was `(-oo, 1) ∪ (1, oo)` and is `(0, 1) ∪ (1,
  oo)`: the domain of a term that cancels is kept next to an absolute value,
  `sign`, `min` and `max` too.  Of 8,308 inequalities 1,769 had a wrong set;
  6 of them are refused now, the others are right.
- **`solve` returns at high degree.**  `solve(x^3000 + x + 1)` did not return
  in 600 s and takes 0.03 s (see *Breaking* for what is not factored).

#### Matrices and control

- **`eigenvects` and `diagonalize` return** for matrices with constants such
  as `π`, `e` or `ln 2` in their entries, and for matrices with a symbol, where
  they ran without end; many that were refused are answered.  The eigenvectors
  are read off the characteristic polynomial where the elimination cannot
  decide a pivot or grows too large.  On 1,632 matrices: calls that do not
  return 23 → 0, lists of eigenvectors 1,170 → 1,295, all right.
- **`is_routh_stable` returns** for polynomials with constant coefficients: a
  system with poles at a distance of `10⁻⁴⁰⁰` from the imaginary axis did not
  return and is `Some(false)`.  Such coefficients are decided by certified
  enclosures.
- `is_diagonalizable` of `[[1, x], [0, 1]]` (see *Breaking*).
- `eigenvals` of some 4×4 matrices no longer panics in a debug build (a
  refused determinant inside `discriminant_symbolic`);
  `resultant_symbolic` had the same assertion.

#### Statistics

- **Densities outside the support** (see *Breaking*).  `Uniform(0, 1)` under
  `exp((x − 1/10)³)`, whose values are at least `e^(−1/1000)`, had the density
  `0.851` at `1/2` and has `0`.  Of 4,828 densities 965 were wrong, none is.
- **Mixtures with a table.**  A value of a table between two integers also got the
  mass of an integer of the lattice law beside it: `E[X²]` of 1/2
  `DiscreteUniform(1, 13)` + 1/2 {15/2: 1/2, 8: 1/2} was `63.73` and is
  `985/16`.  The variance, higher moments, expectations, the entropy, order
  statistics, affine images and truncations were wrong for the same reason.  A
  value that two components write in different forms (`√2 + √3` and `√(5 +
  2√6)`) was counted twice.  A lattice law has the mass 0 at an irrational
  number (a die with four sides had 1/4 at `2√2`).  A value of probability 0 adds
  nothing (`E[1/X]` was `nan` for a table with the probability 0 at 0).
- **A law truncated to several intervals.**  Its distribution function counted
  what lies outside them: `P(X ≤ 5/2)` of the standard normal law on `[0, 1] ∪
  [2, 3]` was `2.74` and is `0.98660`; its quantiles were wrong too.
- **Truncated log-normal laws with `μ = ln q`.**  Their moments lost the factor
  `qⁿ`: the mean of `LogNormal(ln 3, 1/100)` on `[8·10⁻⁴⁵, ∞)` was `1.00005` and
  is `3.00015`.  The cause was an antiderivative, that of `e^(−a·ln(x/q)²)` for a
  large `a`.
- For these three, 3,120 random laws with 54,764 values: 5,964 wrong → 0, and no
  value became a refusal.
- **Point masses.**  The mean of `Geometric(1)` truncated to `[1, 2049]` was
  `nan` and is 1; the entropy of `Bernoulli(1)` was `nan` and is 0.
- **Quantiles of a reflected law.**  `−X` for `X` with the law `Poisson(49/100)`
  had the quantile 0 at every level; at `10⁻⁵` it is −6.  The same for every law
  on 0, 1, 2, … with a mean of at most 1/2.  4,536 calls: 180 wrong and 321
  refused → none.
- **Quantiles among the smallest positive doubles** meet their level: the
  0.1-quantile of the cube of `Beta(1/100, 500)` was `1.925e-308` and is
  `1.4555e-309`.
- The F law at a huge parameter: `FDistribution(4.37·10⁴⁰⁰, 1).cdf(1/2)` was
  `0.1319` (right: `erfc(1) = 0.1573`) and is refused (see *Breaking*).

#### Core

- **Dropping, cloning and comparing an `ExprTree` no longer recurses.**  A
  tree of 3 million levels overflowed the stack when it was dropped or cloned.

### Performance

- `solve` at high degree, CPU seconds, 0.60.1 → now (limit 60 s):

  | polynomial | degree 1,000 | 3,000 | 10,000 |
  |---|---:|---:|---:|
  | `x^n + x + 1` | 6.4 → 1.5 | over 60 → 0.03 | over 60 → 0.40 |
  | dense, coefficients −9 to 9 | 35.0 → 4.2 | over 60 → 0.22 | over 60 → 1.9 |
  | `x^n - 2` | 0.15 → 0.11 | 0.93 → 0.42 | 4.9 → 1.1 |

  The 65,536 roots of `x^65536 - 2` take 7 s (60 s before).  Degree 1,000 is
  slower than 3,000 because it is still factored.
- Factorization over ℤ is faster at high degree: `x^600 + x + 1` took more
  than a minute and takes 2 s.
- `check_ode_solution` bounds the terms it multiplies out: a wrong candidate
  for `y′ + y/(x + 1) = e^(−x)·y⁴` took 4.6 s; the longest check of 954 took
  6.8 s and takes 1.0 s.
- Far quantiles of order statistics: the upper quantile of the first of two
  draws from `ChiSquared(61)` at the level `10⁻³⁰⁰` takes 0.03 s (0.4 s
  before).
- The integral of the density of the first of two draws from `ChiSquared(61)`
  over `[0, ∞)`: 1.1 s → 0.02 s.  It was the slow input of both red nights since
  0.60.1.
- **Slower:** numeric integrals, which now look before they sample.  The median
  of `integrate_numeric` on the benchmark goes from 4 to 7 ms; at 12 digits it
  falls from 135 to 119 ms, and the slowest hundredth falls in both (2.0 → 1.7
  s, 2.8 → 1.9 s).  Of 20,988 calls 784 are slower by more than a fifth and
  0.3 s, and 1,197 are faster by as much.  Single rare inputs are much slower
  (*Known issues*).
  Limits at 0, which check more functions for poles: the 200,000 of the golden
  corpus take 140 s instead of 125 s (12 %), `series` 3 % and all 31
  operations together 0.9 % more.  40 results of the 6.2 million are the same
  as before and more than 1.2 times slower plus 20 ms, by at most 0.5 s; 58
  others are slower because a wrong or unconditional answer became a right or
  conditional one, by up to 4 s.
  Inequalities: 8,308 calls take 26.3 s instead of 19.2 s, mostly for answers
  that were refusals.  Quantiles near `10⁻³⁰⁸`: 22 of 768 calls, the worst 58
  → 204 ms.

### Infrastructure

- **Windows and macOS are tested.**  A new workflow, `platforms.yml`, runs
  the test suite on Windows (x86-64, MSVC) and macOS (arm64) once a week and
  on demand; `ci.yml` stays on Linux.
  The first run failed in two tests, both of which assumed Linux: one
  compiled the whole C runtime with a flag under which clang rejects unused
  functions and did not know how Windows prints a NaN, the other sampled a
  cancelling quotient in `f64` further than the platform's `exp` allows.
  No library code was involved.
- **When a release may be tagged.**  CI, the tests on Windows and macOS, the
  statistics oracle and the 13 randomized targets are run on the candidate.  A
  failed check, a wrong answer and a crash always hold up the release, and so
  does a slowdown that a user would notice in ordinary work.  A rare input
  that is only slow does not; it is listed under *Known issues*.
- **A withdrawn dependency.**  Before a dependency that was withdrawn, or has
  an advisory, is replaced, the reason is looked up and written here (the rule
  is in `CONTRIBUTING.md`, "Dependency policy").
- `actions/checkout` 5 → 7 in all workflows.
- **Dependencies with security advisories updated in the lock file:**
  `serde_json` 1.0.149 → 1.0.157 (RUSTSEC-2026-0649, -0650 and -0659: two
  of them concern its `RawValue` type, whose feature this crate does not
  enable) and `rand` 0.8.5 → 0.8.8 and 0.9.2 → 0.9.5 (a soundness advisory
  of low severity; `rand` comes in through `astro-float` and `proptest`).
  `pin-project-lite` 0.2.17 → 0.2.19 (its author withdrew the older versions
  for a soundness bug in a combination of features that neither this crate
  nor `tracing`, through which it comes in, uses).  The corpus of 6.2
  million results is unchanged.
  A program that uses the crate resolves its own versions: run `cargo
  update`.

### Known issues

- **Numeric integrals are estimates.**  Two rules agree, and every place where a
  term of the integrand is known to concentrate was sampled; that is a check,
  not a proof.  An integrand with a narrow feature that its formula does not
  show can still be misjudged.  The error `integrate_numeric_with` states was
  smaller than the true one in 10 of 3,601 test integrals (the values were right to
  `1.2·10⁻⁹`).  `QuadRule::GaussLegendre` at 12 digits answers 0 for an integral
  of size `10⁻²⁵` and less.
- **Numeric integrals that 0.60.1 answered and this release refuses.**  Over `[0,
  1]`: `atanh(x)/x`, `elliptic_k(x)`, `x^2/(1 - cos(x))`, `(1 - x/tan(x))/x^2`,
  `sqrt((tan(x) - x)/x^3)`.  Over the real line `1 - exp(-exp(-(x -
  50)^2))`, over `[0, ∞)` `ln(cosh(x/30)) - x/30 + ln(2)`.  Their terms cancel or grow
  so that it is not shown that every place was sampled.  Leaving out a small
  piece next to the singular end gives most of them.
- **Numeric integrals that are slower.**  Ten of 114 saved inputs of the
  statistics fuzzer, among them the first moment of a log-normal law with `σ =
  11` (0.4 → 3.0 s); 20 are faster, and the 114 together take 1,343 s instead of
  1,480 s.  Of 44 inputs that the last campaign saved because they are slow
  now, eight are slower than in 0.60.1.  The characteristic function of an F
  law with fewer than one degree of freedom in the denominator, `F(1/7, 1/7)` or
  `F(5, 1/5)`, is refused as before, after 7 s instead of 0.2 s.  Sums of 20 and
  more narrow terms can take more than 10 s, and so can the mean of a middle
  order statistic at 12 digits when it is written out as an integral.
- **One of the 13 randomized targets was red on the release candidate.**
  `fuzz_stats` stopped at its time limit on the characteristic function of
  `F(1/7, 1/7)`, the slow refusal of the entry above (24 s for the whole input in a
  plain build, 1.8 s with 0.60.1).  No check failed.  The nightly run can stop
  on this kind of input again.
- **Definite integrals with parameters that are still refused.**  A quadratic
  denominator (`x² + a·x + b`, `a·x² + b·(1 − x²)` with positive `a`, `b`);
  two different lines under functions that are not rational; an answer that
  holds only under a condition on undeclared parameters.  An answer with a
  quadratic factor can still be divided by an expression in the parameters
  that can be 0; only linear denominators are checked.
  `∫_c^d x^10000/(a·x + b)² dx` does not return in 12 s, as before.
- **Sums.**  A free parameter in a pole is taken as generic: `Σ_{k=0}^{n}
  1/(k + a) = H(n + a) − H(a − 1)` is `nan` at `a = −5, n = 3`, where the sum
  is −77/60.  A closed form can have a value where the sum has none (`1/m −
  1/(n + 1)` for a range that contains the pole 0); it is documented to hold
  where no term is at a pole.  `Σ 0^(k − 1)` is 1 over `1..5` and `nan` over
  `1..2049` and `1..∞` (right: 1).  `Σ_{k=m}^{∞} C(k + 2, k)/2^k` stays
  unevaluated for a symbolic `m`.
- **A limit that is still wrong**, as in 0.60.1: `limit(3*ln(x)^2 + I*x + I, x,
  0)` is `oo` from both sides; from the left its imaginary part is infinite
  too.
- **Limits that are refused.**  A value with a condition is found by
  substitution, or by taking constant terms and factors off the outside, only:
  `gamma(floor(y) - 3 + x)*sin(z*x)/x` at 0 is refused.  About a dozen right
  values of the test corpus became refusals (`limit(cosh(acosh(x/y)), x,
  oo)`), because the library does not know the expression to be real.
  `limit(x*beta(k, x), x, 0, '+')` for an integer `k` is refused with a reason
  that is not true for `k > 0`.
- **Inequalities.**  A side whose imaginary part is periodic, or holds a
  parameter of undeclared sign, is refused; so is `t + log(2) > t`.  Nine of
  the 8,308 test cases had a right set, found without a proof, and are refused.
  An inequality with a dense polynomial that has real roots takes 2 s at
  degree 100, 16 to 19 s at 200 and more than a minute at 1,000.
- **Roots at high degree.**  `nroots`, and the value of a `RootOf`, take 14 to
  52 s at degree 1,000.
- **Matrices.**  `rank`, `rref` and `nullspace` have no way to refuse and can
  still run without end (`(A − λI).rank()` for an eigenvalue `λ` of a matrix
  with `π` or `e` in its entries).  Of the 1,632 test matrices `jordan_form`
  refuses ten, on which it did not return before, and `eigenvects` refuses
  seven because two eigenvalues in radicals are not proved different.  Nothing
  above 8×8 was measured.
- **Statistics.**  49 quantiles of order statistics of `Laplace(−2, 10⁻¹⁰⁰)`
  are refused.  `Poisson(0)`, which only the unchecked constructor accepts, has
  no quantiles.
- **The budget of a context counts per step.**  An operation made of several
  steps on the context (the determinant of a symbolic matrix, `diff_n`) gets
  the allowance of `Context::set_budget` for each step; `Budget::run` bounds
  the whole.  `try_integrate_definite` and `try_solve_ode` do not name the
  budget when it stopped them.
- **`ExprTree`**: its derived `Debug` and its `Serialize` and `Deserialize`
  still call themselves once per level.
- `numeric::best_rational_approx` with a bound of 0 panics (a division by
  zero); `Rational::best_approximation` does not.
- **The nightly randomized tests on the code of 0.60.1.**  In the 32 nights
  from 2026-11-26 to 2026-12-28, 30 were green.  The two red ones are one
  input of `fuzz_stats` at the edge of the 30 s limit, slow and not wrong; the
  integral in which its time went is fast now (*Performance*): the
  whole input takes 0.11 s in a plain build, where 0.60.1 takes 4.0 s.
- **The campaign on the candidates of this release** (the sanitizer build, 48
  processes, half of the nightly job's time limit, inside the envelope).
  Before the repair of the numeric integral it failed ten checks, nine of them
  because of it; on the candidate it failed none.  Slow inputs remain, as in
  0.60.1: characteristic functions of F and log-normal laws, far quantiles of
  negative binomial laws, moments of order statistics.
- **The campaign that 0.60.1 announced as still to be run** (its *Known
  issues*, "The nightly run of `fuzz_stats`, honestly") was run on the
  library code of the release: the sanitizer build, 48 processes, half of
  the nightly job's time limit.  Inside the envelope (24 minutes): 25
  timeouts, 15 slow inputs, 5 failed checks, 4 of them the numeric integral
  that misses a part of its integrand and one the truncated point mass.
  With the wider draws (26 minutes): 28, 16, and 6, all of the integral.
  One more expectation of the test program itself failed in both runs and
  was corrected before the release.  Most of the slow inputs are
  characteristic functions and moments left as integrals, and quantiles at
  far levels.

### Measured

Each group of changes was measured on its own, against the library code of
0.60.1.

- **Golden-output harness** (200,000 random expressions × 31 operations):
  the changes to limits and series alter 1,440 results, all of `series` (774),
  `limit` at 0 (477) and `limit` at infinity (189); the other groups alter
  none.  The corpus has no sums, matrices, inequalities or statistics; those
  rest on the benchmarks below.
- **Limits and series**, 70,338 calls, mpmath at 50 digits near the point:
  wrong 11,302 → 246 by the raw comparison.  Of the 246, looked at one by one,
  12 were wrong, as they were before, and 5 of them have been repaired since;
  the others are right at
  a higher precision, exceptional values of a parameter that the generic
  reading leaves out, or artefacts of the comparison.  96 values that were
  right are refused.
- **Sums and products**: 4,884 forms of sums at about 140,000 pairs of limits,
  7,384 wrong values → 0; 981 forms of products, 8,409 → 0; 189 sums with large
  degrees, far poles and long ranges, 1,081 → 0.  336 sums and 240 products
  that were plain are conditional; no form that was right at every tested pair
  became a refusal.
- **Inequalities**: 8,308 cases, membership at about 35 points each: 1,769
  wrong sets → 0, 2,393 refusals → right answers, 9 right answers → refusals.
- **Numeric integrals**: 10,494 integrals made to be hard (mixtures of eleven
  families of laws at everyday and at extreme scales, integrands that are no
  densities, finite ranges, narrow steps, sums of many terms, cancellation in
  `f64`), 24,316 calls at `f64`, 12 and 30 digits: 3,390 wrong → 0, 1,862
  refusals → right values, 106 right values → refused or not finished in 60 s.
  Moments of laws, 5,416 calls: 118 wrong → 0, 251 refusals → values, 7 values →
  refusals.  Through the other four entries (3,601 integrals each): 821, 762, 686
  and 683 wrong → 3, 0, 0 and 0.  5,500 random ordinary integrands, 11,000
  calls: no value differs, 9 calls that were answered are refused, 4 of them
  rightly (the integral diverges).  164 textbook integrals, 492 calls: none
  wrong before or after, 17 won and 12 lost.
- **Definite integrals with parameters** (issue #10): on four sets of 800 to
  4,424 cases, right answers 153 → 336, 548 → 1,391, 27 → 608 and 850 → 1,020;
  wrong 2 → 0.  No divergent integral was given a value, and no value became a
  refusal.
- **Matrices**: 1,632 matrices, calls that do not return 23 → 0, no answer
  became a refusal; `is_stable` and `is_routh_stable` on 957 systems, 2 → 0;
  `is_diagonalizable` on 900 symbolic matrices, wrong `Some(false)` 196 → 0;
  Jordan forms, calls that do not return 10 → 0.
- **Statistics**: quantiles of order statistics, 4,480 calls, 4 wrong → 0, 121
  refusals → values, 175 s → 26 s; densities, 4,828, 965 wrong → 0; point
  masses, 7,514, 36 wrong → 0 and 185 `nan` or refusals → values; 242 laws × 34
  calls, 12 wrong → 0.  The statistics oracle: 8,156 cases, no unexplained
  failure.
- **The budget's meter** costs 0.3 to 0.5 % of the cycles of building an
  expression whose nodes exist already, and nothing measurable for new nodes;
  the golden corpus runs 0.07 to 0.68 % more instructions.
- **`symplex::num`**: 1,260,000 random cases against the types it is to
  replace, no difference.  `Rational` is faster than the operators of
  `Ratio<BigInt>` in every row measured (adding two small fractions 16 ns
  against 415 ns), and `Integer` is as fast as `BigInt` (0.98 to 1.07).
- **Rubi harness** (run for the limits and for the definite integrals): no
  wrong answer, and the counts of 0.60.1.

## [0.60.1] - 2026-11-26

A release of fixes before the work on the 1.0 interface begins; no public
signature changed.  Three parts: issue #8 (`eval_decimal` to millions of
digits); the defects of 0.60.0 that a review found by reading the code and
a run then confirmed — 27 are fixed, each with the test that was switched
off until its fix; and the slow inputs of the nightly randomized tests.
The most serious first.  A matrix entry that is zero without looking it
(`sin(1)^2 + cos(1)^2 - 1`) was taken for a pivot: the matrix had rank 1
and no null space, and `inv` divided by such an entry; a pivot is now
decided by a proof, and a function that can refuse does so where there is
none.  `is_diagonalizable` said yes for `[[1, 1], [0, x]]` (false at `x =
1`), and `diagonalize` said no for an identity matrix in disguise.  A limit
declared the user's symbol `__lim_r` positive, and a parameter named like
an internal variable changed answers.  The two one-sided limits at a jump,
left unevaluated, were one expression, so their difference was `0`.
`gamma` above `3·10⁵` claimed more digits than it had,
`diff_with_dependent` by a number was `0`, and `probably_equal` refuted
identities that hold for the kind of symbol declared.  A closure in
`Ex::replace` that built an expression never returned, and neither did a
Gröbner basis of a hard system.  Thirteen findings stay, because their fix
changes a public signature: see *Known issues*.

A second part was added before publishing.  The nightly randomized test of
the statistics module had failed three nights in a row, each time on an
input on which a call is slow, not wrong, and as slow in 0.60.0.  A long run
of that test on the project's machines then saved 61 inputs, sorted into
eleven classes: three of wrong answers (a numeric integral that misses a
narrow part of its integrand and certifies the rest; an estimate that is
nothing but error returned as a value; a sum of two gamma laws that was not
recognised) and eight of calls that take seconds to minutes.  Fixed: the
second and the third of the wrong answers, a part of an integral that was
dropped left of a singular point, the F law at huge parameters (62 s and a
refusal after 18.5 s → `0.5` in 0.01 s), quantiles of discrete laws and of
their mixtures, two rules of the integrator (14 to 41 s → about 0.1 s) and
order statistics of laws on integers.  What stays: the first wrong answer —
the density of `1/2·Gamma(5/2, 10⁻²⁰) + 1/2·Normal(0, 1)` still integrates
to `0.5`, and so does that of `1/2·Normal(−64, 1) + 1/2·Normal(0, 1)` — and
characteristic functions and moments left as integrals, which take
seconds; see *Known issues*, also for the state of the nightly run.

### Breaking (behaviour)

No signature changed.  The results below changed on purpose; each old one
was wrong or needlessly undecided, but a program may have relied on it.
Each entry says what a caller should do.

- **Matrix functions refuse where a pivot is not decided.**  Before: an
  entry that the zero test could neither prove zero nor prove non-zero was
  taken for non-zero and divided by.  `inv` of `[[gamma(x + 1) -
  x*gamma(x)]]` (zero by an identity the library does not know) was
  `[[1/(gamma(x + 1) - x*gamma(x))]]`, and `lu` returned factors with that
  entry as a pivot.  After: `solve`, `lu`, `inv`, `pinv`, `qr`, `ldl`,
  `gram_schmidt`, `hessenberg`, `rank_decomposition`, `condition_number`,
  `solve_least_squares`, `eigenvects`, `diagonalize`, `jordan_form` and
  `StateSpace::ackermann` return `Err(ComputationFailed)` naming the entry.
  `rref`, `rank`, `nullspace`, `columnspace`, `rowspace` and
  `left_nullspace` return plain values and cannot refuse: they still count
  such an entry as non-zero (when its column has no entry proved non-zero),
  and their documentation now says so; their `Result` forms come with the
  interface package LA1.  An entry that is proved zero is no pivot any more,
  so a rank can be lower than in 0.60.0 (`[[sin(1)^2 + cos(1)^2 - 1]]`: 1 →
  0).  What to do: handle the error; simplify the entry, or declare what you
  know about its symbols, so that the test decides.  The price, on 3,000
  random matrices with zeros in disguise: of the answers 0.60.0 returned
  that were right without being proved, `inv` now refuses 8, `lu` 11,
  `solve` 25, `diagonalize` 80 and `eigenvects` 145.
- **`is_diagonalizable` says `Some(true)` only when the matrix is
  diagonalizable for every value of its symbols.**  Before: `[[1, 1], [0,
  x]]` was `Some(true)`, the answer for most values of `x`; at `x = 1` the
  matrix is a Jordan block.  After: `None` (`x := 1` gives `Some(false)`, `x
  := 2` gives `Some(true)`).  `[[x, y], [y, x]]`, whose eigenvectors do not
  depend on the symbols, stays `Some(true)`.  In the other direction
  `[[sin(x), 1], [0, sin(x)]]`, a Jordan block for every `x`, was `None` and
  is `Some(false)`, as `diagonalize` says.  What to do: read `None` as
  "depends on the values"; substitute the values and ask again.
  `Some(false)` is still the answer for most values (*Known issues*).
- **`diagonalize` and `jordan_form` no longer answer for a matrix they
  cannot decide, and `eigenvects` uses a multiplicity only when the
  eigenvalues are proved different.**  Before: the identity matrix written
  `[[1, gamma(x + 1) - x*gamma(x)], [0, 1]]` was `Err(NotDiagonalizable)`,
  had one eigenvector for its eigenvalue of multiplicity 2, and a Jordan
  block as its Jordan form.  After: all three calls return
  `Err(ComputationFailed)` naming the entry.  `NotDiagonalizable` is now a
  proof; `ComputationFailed` means "not decided".
- **`StateSpace::is_controllable` and `is_observable` are `true` only when
  the rank is proved.**  Before: a system with the input matrix
  `[[sin(1)^2 + cos(1)^2 - 1]]`, which is zero, was controllable; so was `A
  = [[0, 1], [0, 0]]` with `B = (0, log(6) - log(2) - log(3))ᵀ`.  After:
  `false`.  `false` therefore means "not controllable, or not proved"; what
  it means with symbols is under *Known issues*.
- **A Gröbner basis stops at a work budget.**  Before: `Ex::groebner`,
  `Context::solve_system` / `polysys::solve_system_ex`,
  `polysys::solve_polynomial_system` and `groebner::groebner_basis` ran
  until they were done: for the cyclic system in six variables there was no
  answer after 60 s, in seven variables none after 300 s.  After: the
  computation counts its work and stops at 100,000,000 units, which took 1.7
  to 5.6 s on the ten systems measured.  `Ex::groebner` and `solve_system`
  return `SymplexError::BudgetExhausted { kind: BudgetKind::GroebnerBasis,
  .. }` and `solve_polynomial_system` an `Err` text.  The plain
  `groebner::groebner_basis` and `groebner_basis_lex`, which return a list,
  **return the generators as they were given** (the same ideal, not a
  Gröbner basis), and `groebner::fglm` returns `None`.  What to do: call the
  new `try_groebner_basis` / `try_groebner_basis_lex`, which return the
  error, or test the list with `is_groebner_basis`.  The count is the same
  on every machine: a system is refused everywhere or nowhere.  A system
  whose basis 0.60.0 found only after 20 s or more can be refused now (4 of
  the 31 systems of the timing set that 0.60.0 answered; they took 28 to 51
  s), and there is no way yet to ask for a larger budget.
- **`args()` of a Boolean or a set expression returns operands of its own
  kind only.**  Before: `args()` wrapped every child in the type of its
  parent, so the numeric sides of a relation came out as Boolean
  expressions: `(x > 1).args()[0].not()` built `!x`, and the ends of an
  interval came out of `SetEx::args()` as sets.  After: a `BoolEx` returns
  the operands of `And`, `Or` and `Not`, and nothing for a relation (a
  relation is an atom, as for `atoms()`); a `SetEx` returns the operands of
  a union, an intersection and a complement, and nothing for an interval or
  a finite set.  What to do: read the sides of a relation, the ends of an
  interval and the elements of a finite set from the untyped view,
  `relation.as_ex().args()` (`[x, 1]` for `x > 1`).  `Ex::args()` is
  unchanged.
- **An unevaluated one-sided limit is an expression of its own.**  Before:
  where the limit engine gives up, `limit_left`, `limit_right` and `limit`
  returned one and the same node `Limit(f, x, a)`, so the two sides of a
  jump compared equal and `left - right` was `0` (for `abs(x)/x*Sum(1/k^(x +
  2), k, 1, oo)` at 0 the true values are `∓ζ(2)`).  After: three different
  expressions, printed `Limit(f, x, a, left)`, `Limit(f, x, a, right)` and
  `Limit(f, x, a)` (LaTeX `\lim_{x \to a^{-}}`); each keeps its side under
  substitution and reads back through `parse` and JSON.  What to do: code
  that compared such a result with the two-sided node, or matched the text
  `Limit(f, x, a)`, must expect the side.  In the JSON form and in
  `Ex::args()` the third place of a one-sided node holds the open ray of
  approach, the interval `(-oo, a)` or `(a, oo)`, not the point.  At `±oo`
  the three are one node, as before.
- **Questions that were left undecided without need are answered.**  A
  program that expected `None` in these cases gets `Some(..)`.  A query of
  several properties is their conjunction: for a positive `x`,
  `x.query(Props::POSITIVE | Props::NEGATIVE)` was `None` and is
  `Some(false)` (a query of one property is unchanged).  `Context::query` is
  `Ex::query`: `ctx.query(&cos(pi/16), Props::POSITIVE)` was `None` and is
  `Some(true)`.  `Equation::new(x, 3).is_identity()` was `None` and is
  `Some(false)`, because the equation fails at a point; `is_satisfied` keeps
  its meaning (`Some(false)` only when the sides are equal nowhere), so the
  two functions now differ for `x = 3`.  `is_prime()` of `1`, of `-7` and of
  most integers above 2⁶⁴, and `is_prime_value()` of `1/2`, were `None` and
  are decided (details under *Fixed*).
- **`probably_equal` samples only values the symbols may take.**  Before:
  for an integer `v`, `floor(v/2) + ceiling(v/2)` against `v` was
  `Some(false)`, refuted at a fraction.  After: `Some(true)`.  Where no
  value of the declared kind can be drawn — a symbol declared irrational, an
  infinite symbol — the answer is now `None` where there was one (28 cases
  of the check; 20 of the old answers were right, 8 wrong).  What to do:
  treat `None` as "no sample available".
- **`eval_decimal(0)` is an error.**  Before: `1/3` printed
  `0.333333333333333333333333333333333333334`, 38 digits nobody asked for
  and none of them certified.  After: `Err(InvalidArgument)`, in every
  function that takes a digit count (`eval_decimal`,
  `integrate_numeric_decimal`, `p_value_decimal`, the `eval_decimal` of a
  quantity with a unit).  What to do: ask for at least one digit.
- **`ntheory::mod_pow` with a negative exponent is a power of the inverse.**
  Before: `mod_pow(2, -1, 7)` was `0`, a stand-in.  After: `4` (the inverse
  of 2 modulo 7; Python `pow(2, -1, 7)`).  Without an inverse (`mod_pow(2,
  -1, 4)`) and for a modulus `≤ 0` the documented `0` stays.  What to do:
  remove a workaround that called `mod_inverse` first; do not read `0` as
  "negative exponent".
- **`diff_with_dependent` by something that is not a symbol is not `0`.**
  Before: `(x*y + sin(x)).diff_with_dependent(&2, &[&y])`, and the same by
  `2*x`, were `0`, a value where no derivative is defined.  After: the
  unevaluated `Derivative(x*y + sin(x), 2)`, the node `diff` returns for the
  same input; `eval_derivatives` leaves such a node alone (it turned it into
  `0`).  What to do: test the result with `has_unevaluated()`, or call
  `try_diff`, which returns the error.
- **`Poly` drops a coefficient that is proved zero.**  Before:
  `Poly((sin(a)^2 + cos(a)^2 - 1)*x, x)` had `is_zero() == false` and
  `total_degree() == Some(1)`.  After: it is the zero polynomial.  A
  coefficient that is zero but not proved so is kept, and `is_zero`, the
  degrees and the leading term are documented as speaking of the
  coefficients as proved.  What to do: nothing; a degree can be lower than
  in 0.60.0.
- **`Frequency` and `AngularVelocity` convert by 2π** (experimental tier).
  Before: `Frequency::from_angular_velocity`, `Frequency::from(w)` and
  `AngularVelocity::from(f)` only changed the label: 60 rpm as an angular
  velocity (2π rad/s) became 2π Hz, and 50 Hz became 50 rad/s.  After: 1 Hz
  and 100π rad/s (`ω = 2πf`).  What to do: remove a factor 2π you applied
  yourself; a quantity of dimension 1/s that is a frequency already is built
  with `Frequency::from_ex(q.into_inner())`.
- **The library's internal variables are not symbols you can name.**
  Before: `ctx.symbol("__lim_r")` was the very symbol the limit engine uses
  and declares positive: after `(sin(x)/x).limit(&x, &0)` it answered
  `is_positive() == Some(true)` and `sqrt(__lim_r^2)` was built as
  `__lim_r`.  After: the internal variables live in a name space of their
  own, which `Context::symbol`, the parser and the JSON reader never return.
  What to do: nothing.  One printed form changes: the bound variable of a
  `RootSum` is `__rs_t_1` instead of `__rs_t` when the integrand itself has
  a symbol named `__rs_t`.
- **`integrate_numeric` refuses where it returned a wrong number** (second
  part of this release; see *Fixed*, "Numeric integration").  Before: an
  estimate that was nothing but error, or a range of which one piece was
  seen by no node of the quadrature, came back as `Ok`:
  `Ok(6.130059011750917e-66)` for the density of `Normal(0, 10⁸⁰)` over the
  real line, which is 1.  After: `Err`.  Counted on the three sets of
  integrals measured for the change: of 1,744 integrals of densities at
  scales from `10⁻³⁰⁰` to `10³⁰⁰`, 212 values became refusals (by an
  independent computation 109 of them were wrong, 5 right and 3 undecided;
  95 are of a kind it does not cover); of 1,452 integrals of mixtures, 47
  wrong values became refusals and 11 became right; of 480 integrals with a
  singular point far outside the scale of the integrand, 36 and 2.  No right
  value became wrong.  The 5 right values that are refused now all have a
  parameter beyond `10^±15` (`Gamma(200, 10⁻²⁰)` four times, `Normal(10²⁰,
  10¹⁶⁰)` once).  `integrate_numeric_decimal` at 12 digits: 8 wrong values
  of the mixtures and 8 of the 480 became refusals, no right one.
  `integrate_numeric_with` no longer returns an estimate that is not larger
  than its own error estimate when that error is within the tolerance.
  What to do: handle the `Err`; the number returned before was not the
  integral.
- **`order_statistic(d, 1, 1)` is `d`, and a table that would be too long
  is the family** (second part).  Before: the first of one draw was a law
  of its own (a table or an `OrderStatistic` family), and the order
  statistic of a law on a finite range of integers was always a table
  (`Finite`).  After: `order_statistic(d, 1, 1)`, `minimum_of(d, 1)` and
  `maximum_of(d, 1)` return `d` itself; and where the exact table would
  exceed a fixed budget (the number of values times the square of the
  length of its fractions, a count decided before the work; `Binomial(843,
  99999999999991/10¹⁴)` is beyond it), the result is the `OrderStatistic`
  family: the same law, its masses computed when asked, instead of a table
  that did not come back in 70 s.  A table that is built holds its masses
  as fractions, no longer as products, and prints differently.  Four
  quantiles of the first of one draw changed, each now the parent law's own
  answer: `Uniform(-3, 7)` at 0.3, `9.4e-17` → `-1.1102230246251565e-16`
  (the correctly rounded one), and three that were `0.0` are `5e-324`, the
  smallest double at which the distribution function reaches the level
  (`Gamma(55/2²⁰, 2·ln 2)` at 0.3 and at `1e-300`, `Beta(1/2, 1/2)` at
  `1e-300`).  What to do: do not depend on the kind of law that
  `order_statistic` returns.
- **The incomplete beta function refuses some values at shapes beyond
  `2⁵⁴`** (second part).  Before: for `a + b` above `2⁵⁴` its continued
  fraction ran up to two million steps.  After: it has a budget of work
  there, and some values that took 0.35 to 2.3 s are refusals after 0.3 to
  0.5 s: 14 of the 200 values checked at such shapes, and 1 of 2,978 calls
  of the benchmark beyond the envelope (`betainc_regularized(10²⁵⁰, 10⁸, 0,
  x)` at the mean: `0.49998670192398587` after 0.48 s → refused in 0.004
  s).  They have a first shape between `10¹⁶⁰` and `10³⁰⁰`, a second
  between `10⁸` and `10¹⁴`, and an argument within `10⁻¹⁴⁰` of 1.  With the
  shapes inside `2⁻⁵³ … 2⁵³` nothing is refused that was answered (0 of
  2,422 calls).  What to do: nothing inside that range; beyond it, handle
  the refusal.

### Added

- `Context::clear_numeric_cache()` frees the constants (`π`, `e`, `ln 2`,
  `ln 10`) that numeric evaluation keeps for the calling thread (see
  "Fixed"): a few kilobytes at the default precision limit, 4 MB for each
  value kept after an evaluation to ten million digits.  Results never
  depend on the cache.
- `Ex::inverse_mellin_transform_in_strip(s, x, lower, upper)` inverts a
  Mellin transform on the strip `lower < re(s) < upper` (the bounds are
  expressions; `-oo` and `oo` are allowed).  A Mellin transform determines
  its function only together with its strip, and `inverse_mellin_transform`
  cannot be told the strip: the transform of `H(x - 1)`, which is `-1/s` on
  `re(s) < 0`, inverted to `-H(1 - x)`, the function of `re(s) > 0`.  With
  the strip that `mellin_transform` returned, the new method returns the
  function (`H(x - 1)`); on another strip without a pole it returns the
  function that differs by the residues at the poles between (`gamma(s)` on
  `-1 < re(s) < 0`: `exp(-x) - 1`); a pole inside the strip, an empty strip,
  or a strip beyond the convergence of the transform's integral is an error.
  `inverse_mellin_transform` keeps its behaviour, and its documentation now
  names the strip it takes.  Checked on 52 functions (cut powers, `exp(-x)`,
  `1/(1 + x)^k`, `sin`, `cos`, `ln(1 + x)` and sums): on the transform's own
  strip the round trip returns the function for 51 and is refused for 1
  (`x*exp(-x^2)`), where the two-argument inverse returns another function
  for 15; on 936 strips (the 52 transforms on 18 strips each) 575 are
  answered and 361 refused, and no answer disagrees with SymPy's inverse
  with its strip argument (447 answers) or with numeric integration along
  the strip by mpmath (206); 28 answers have no independent check.
- `groebner::try_groebner_basis` and `groebner::try_groebner_basis_lex`: the
  Gröbner basis, or `SymplexError::BudgetExhausted` when the work budget is
  spent (see *Breaking*).
- `BudgetKind::GroebnerBasis`, the kind of that refusal.  `BudgetKind` is
  `#[non_exhaustive]`, so the new variant breaks no `match`.
- `Context::parse` reads two more forms, both printed by `Display`:
  `Limit(f, x, a, left)` / `Limit(f, x, a, right)` and `RootSum(poly, var ->
  expr)` (see *Fixed*).

### Fixed

- **`eval_decimal` at very high precision (issue #8).**  `π` to ten
  million digits took 411 s on the reporter's machine (Windows), 115 s on
  ours, and as long again every time it was asked for.  Two causes, both
  found by the reporter.  (1) The decimal conversion built the integer of
  the binary mantissa one machine word at a time, shifting the whole
  integer for each word — quadratic and worse: 0.23 s at a million digits,
  3.2 s at three million, about a minute at ten million; it is built in
  one step now (under a millisecond).  (2) `eval_decimal` created a new
  cache of constants on every call, so `π` was computed again each time,
  while `eval_f64` kept its cache; every numeric evaluation of a thread
  now shares one, kept by band of working precision so that a 16-digit
  evaluation never copies the constants a million-digit one left behind.
  The digits are the same, warm or cold: the constants and the elementary
  functions are correctly rounded to the precision asked for (tested cold
  thread against warm thread, and the golden corpus of 6.2 million results
  is unchanged).  Release build, 64-core x86-64 Linux, `eval_decimal` of
  `π` with the precision limit raised:

  | digits | 0.60.0 | 0.60.0, second call | 0.60.1 | 0.60.1, second call |
  |---:|---:|---:|---:|---:|
  | 1,000,000 | 3.34 s | 3.33 s | 3.11 s | 0.32 s |
  | 3,000,000 | 11.25 s | 11.10 s | 8.42 s | 1.66 s |
  | 10,000,000 | 114.65 s | 114.43 s | 50.00 s | 10.50 s |

  What remains of a first call is the computation of `π` inside
  astro-float (about four fifths) and the conversion of the binary value
  to decimal digits (the second call is that conversion alone); a faster
  `π` needs a faster multiplication and is planned for 1.x.  The precision
  limit stays a 32-bit count of bits: astro-float's exponent is 32-bit.
  Everyday evaluations gain too, because none starts from an empty cache
  any more: `exp(1) + pi` to 1,000 digits takes 14 µs instead of 433 µs.

Each entry below gives the old result, the new one, and the size of the
check behind it ("before → after" counts of wrong results over generated
cases, each compared with an independent computation: mpmath at two
precisions, SymPy, Python, or exact arithmetic).

#### Numeric evaluation

- **`gamma` of a large argument claimed more digits than it had.**  `Γ(x)`
  is `exp(ln Γ(x))`, and `ln Γ` was summed with 20 spare bits whatever its
  size, so from about `x = 3·10⁵` on `Γ(x)` was less accurate than its error
  bound said (by 10 bits at `x = 7·10⁷`).  The digits of `Γ(x)` itself were
  right; a difference that cancels 50 to 62 bits of it printed wrong last
  digits: `gamma(280000001/4) - 17854627671268857*2^1723270899` at 32 digits
  ended in `…4717e518756229` and ends in `…4705e518756229` (12 units of the
  last digit).  The same held for `x!`, `binomial` and `beta` at large
  arguments (`binomial(88246489/4, k)` in such a difference: 1.09 units).
  `ln Γ` is now summed to an absolute error derived from its terms, and `Γ`
  is within half a unit of the last place (plus 2⁻¹²) at every argument.  Of
  396,500 such differences, 171 were off by more than 0.5625 units of the
  last digit and 46 by more than one; now none (largest 0.5009).  Of 865,800
  values of 23 other families that use `ln Γ`, 32 were off by more than
  0.5625 units (`factorial` 19, `binomial` 8, `beta` 5); now none.
- **`eval_decimal(0)` printed 38 uncertified digits** (`1/3` ended in
  `…334`); zero digits are refused (see *Breaking*).
- **The working precision of a digit count overflowed on 32-bit targets.**
  `digits·34/10 + 64` was computed in the machine's word: on `wasm32` a
  count from 126,322,568 on panicked in a debug build and, in a release
  build, wrapped to 128 bits, passed the check against the configured
  maximum and returned 16 good digits.  It is computed in 64 bits and
  refused (`PrecisionExhausted`) beyond the maximum.  On a 64-bit target
  nothing changes.
- **`Ei(x)` left of zero was slow, and `expint(1, x)` at a small argument
  and a high precision was refused.**  `Ei(x)` for `x ≤ -1` was summed by a
  series that loses `2.9·|x|` bits to cancellation: `Ei(-691)` at 280 digits
  took 128 ms, and `li(sin(1 + 10⁻³⁰⁰) - sin(1))` took 145 ms at 16 digits
  (the three slow inputs of the randomized tests of numeric evaluation,
  which decode to this one expression).  It is now `-E₁(-x)` by a continued
  fraction there: 0.5 ms and 1.7 ms.  In the other direction `expint(1, x)`
  and `uppergamma(0, x)` used that fraction for a small `x` at every
  precision, where its length grows with the square of the precision:
  `expint(1, 4/3)` at 600 digits was refused ("continued fraction … did not
  converge in 87440 steps") and has its digits now; `expint(1, 1)` at 1,000
  digits took 2.2 s.  Check: 346,320 values of `Ei`, `li`, `expint(1, x)`,
  `uppergamma(0, x)`, `Chi` and `Shi`: none off by more than 0.5625 units
  and none refused, before and after, in half the time (488 → 247 CPU s); 46
  values at 1,000 digits: 2 refused → 0, 19.1 s → 4.1 s.
- **The incomplete gamma functions of a huge shape took 0.4 s next to the
  mode.**  `uppergamma(s, x)/gamma(s)` for `s ≈ 1.8·10⁹` just above `x` —
  the distribution function of `Poisson(1.8·10⁹)` at its median — summed
  634,000 terms of a series: 392 ms.  Where that series is within its limit
  (shapes up to about `3·10⁹`), the value now comes from a continued
  fraction at a shape just below `x` and a recurrence up to `s`: 43 ms.  The
  values are the same, and so is the set of arguments that have one: 2,880
  results are byte-identical to those of 0.60.0 (893 of them refusals in
  both), and so are 1,072 results around the slow input (11 refusals;
  against mpmath no value is off by more than 0.5625 units).
- **A definite integral whose mass lies in a thin layer at an end of its
  range was refused only after the whole evaluation budget.**  The moment
  generating function of `FDistribution(11, 2.3·10⁻²⁵³)` at `-1/8` is an
  integral whose integrand behaves like `1/x` from `10⁻²⁵⁴` to 1.  The
  quadrature can see such a layer only at its finest level, which costs more
  evaluations than it is allowed; it bisected the range to the last depth
  first (10,775 evaluations, 1.45 s) and then refused.  The layer is now
  recognised from the first level's terms, and where no level before the
  last can resolve it the integral is refused (`PrecisionExhausted`) at
  once: 496 evaluations, 0.09 s.  An integral whose layer an earlier level
  resolves is evaluated as before.  That the rule refuses nothing 0.60.0
  evaluates is measured, not proved: of 4,454 results (three sets of
  integrals with layers 3 to 300 decades deep and the 416 integrals of the
  `eval_f64` measurement, at 8 to 30 digits) no value became a refusal and
  no value changed.  One value outside those sets is lost: `eval_decimal(1)`
  of the integral above was `7e-251` (the true value is `6.5973·10⁻²⁵¹`) and
  is refused.
- **The regularized incomplete beta function at huge shapes (the F law).**
  `FDistribution(4·10¹³⁶, 4·10²⁵⁶).cdf(1)` took 62 s to build, and its
  `eval_f64()` then answered "continued fraction for the incomplete beta
  function did not converge in 2014160 steps" after 18.5 s.  It is built in
  0.0001 s and is `0.5` in 0.01 s.  `sf(1)`: 55.8 s and a refusal after
  18.6 s → built in 0.012 s, `0.5` in 0.01 s.  `FDistribution(10¹⁵,
  10²⁵⁰).cdf(1)`: `0.5000000059470804` after 10.6 s → the same value in 3
  ms.  The cause: a number that only steers the evaluation, the variance
  `ab/(a + b)³` of the beta law, was formed as a double, and it is 0 below
  `5·10⁻³²⁴`.  The estimate of the continued fraction's length then read
  "no steps" where it is about `10⁴⁷`, and the method that covers such
  shapes was skipped.  Both are formed without underflow now.  For `a + b`
  above `2⁵⁴` the continued fraction has a budget of work (`2²⁵` steps ×
  bits) instead of two million steps: `betainc_regularized(10²⁵⁰, 10¹⁴, 0,
  x)` at the mean was refused after 2,050,000 steps (more than 40 s) and is
  refused in 4 ms (see *Breaking* for the values this budget refuses).
  Check: 260 values at shapes up to `10³⁰⁰` against mpmath at two
  precisions: with both shapes between `10¹⁰⁰` and `10³⁰⁰`, 113 of 120 right
  and 7 not back in 5 s → 120 right, 113.6 s → 4.7 s; none wrong before or
  after.  A benchmark of 5,400 calls (the function itself, and `cdf`, `sf`
  and quantiles of F, beta, Student t, binomial and negative binomial
  laws): no value differs, no call is slower beyond 1.2 times + 20 ms, the
  calls not back in 20 s went from 33 to 7, and 21 refusals or unfinished
  calls became values.

#### Numeric integration

Found by the long run of the randomized tests of the statistics module
(second part of this release).

- **An estimate that is all error is no longer returned.**
  `integrate_numeric` of the density of `Normal(0, 10⁸⁰)` over the real line
  returned `Ok(6.130059011750917e-66)`; the integral is 1.  The error
  estimate, `4.8e-62`, was larger than the value and still inside the
  absolute tolerance, so the value passed.  Likewise `Normal(0, 10⁴⁰)`
  (`6.13e-26`), `Exponential(10⁻⁸⁰)` (`7.68e-66`), `Gamma(2, 10⁸⁰)`
  (`1.80e-131`) and `Weibull(4·10⁷⁶, 27/8)` (`2.6e-250`).  An estimate that
  is not larger than its own error estimate is now decided by the
  arbitrary-precision quadrature, and where that fails the integral is
  refused: all five are refusals now, and the total mass of
  `ChiSquared(10⁻⁴⁰)`, which came out `3.57e-40`, is `1.0`.  An integral
  that is 0 stays 0 (`∫ x·φ(x) dx` over the real line: `Ok(0.0)` before and
  after).
- **A part of the range left of a singular point was dropped.**  `P(X ≤ 1)`
  for `1/2·Normal(0, 1) + 1/2·FDistribution(10⁻²⁷⁰, 1)`, an integral over
  `(-∞, 1]`, was `0.17067237303427146` from `integrate_numeric` and
  `0.170672373034` from `integrate_numeric_decimal`: the part on `[0, 1]`
  alone.  The range is split at `-10²⁷⁰` (a singular point of the F
  density's formula) and at 0; no node of the piece between them comes near
  0, and a piece on which every node gave 0 was added as an exact 0.  Such
  a piece now counts as 0 only where the integrand is an exact 0, or below
  the exponent range, next to its ends; otherwise a bound of what it holds
  there is part of the error, and the integral is refused when that leaves
  no digits.  Both calls now refuse this integral (half of its mass lies
  below every floating-point range).  The density of `1/2·Laplace(0, 1/10)
  + 1/2·FDistribution(2⁻⁹⁰⁰, 1)` over the real line, one of the failures of
  the long run, was `0.25` from both calls and is refused by both.  Check
  of this entry and the one before, against closed forms in mpmath at 40
  and 80 digits: 1,452 integrals of mixtures and 480 integrals with such a
  singular point: wrong values of `integrate_numeric` 531 → 473 and 105 →
  67, right ones 614 → 625 and 104 → 106, and no right value became wrong
  or a refusal (*Breaking* has the counts of the refusals, *Known issues*
  what the remaining wrong values are).
- **A numeric integral whose integrand underflows at most nodes was refused
  slowly.**  `integrate_numeric` of `cos(s·x)·f(x)` over `[0, ∞)`, `f` the
  density of a gamma law of scale `4·10⁻¹⁵⁶` (the check of a characteristic
  function on which the nightly run timed out), took 1.9 s to refuse: every
  node whose value had underflowed was evaluated again at each precision up
  to 2,752 bits, and the refusal was computed twice.  The same refusal
  takes 0.3 s.  Check of this change alone: 1,744 integrals of laws at
  scales from `10⁻³⁰⁰` to `10³⁰⁰`: every result identical (1,111 values,
  633 refusals), 375 s → 261 s.

#### Matrices

- **A pivot that is a hidden zero.**  The zero test of the eliminations
  stopped at the exact test for rational functions of the symbols and, for a
  constant, at a certified value; whatever those did not decide was a pivot.
  `[[sin(1)^2 + cos(1)^2 - 1]]` had `rank()` 1 and an empty `nullspace()`
  although `is_zero()` of the entry is `Some(true)` (now 0 and one vector);
  so had 15 of 24 zero forms tried (`log(6) - log(2) - log(3)`, `sin(x)^2 +
  cos(x)^2 - 1`, `exp(2*x) - exp(x)^2`, …).  `rref` of `[[1, 1], [1, 1 +
  sin(x)^2 + cos(x)^2 - 1]]` was four `nan` with pivots `[0, 1]` and is
  `[[1, 1], [0, 0]]` with pivots `[0]`; `lu`, `solve` and `inv` of it report
  a singular matrix.  The test is now three-valued — proved zero, proved
  non-zero, undecided — and one for every elimination: 20 of the 24 forms
  are proved zero, an entry with functions is proved non-zero by a certified
  value at a point of its symbols, the pivot of a column is its first entry
  proved non-zero, and an undecided entry is a refusal where the function
  can refuse (see *Breaking*).  A constant that is a rational number in
  disguise is read as that number when the difference is proved zero
  (`[[2/(erf(1) + erfc(1) - 2) + 2]]` had rank 1).  Check: 3,000 matrices up
  to 4×4 with zeros in disguise, against the exact answer for the matrix
  with the zeros written `0`: wrong `rank` / `nullspace` 678 → 283 (see
  *Known issues*), `inv` 181 → 0, `lu` 369 → 0, `solve` 369 → 0; the same
  matrices with the zeros written `0`: `rank` 3 → 0, `lu` and `solve` 3 → 0.
  Against SymPy on the 771 matrices whose zeros SymPy's `simplify` finds:
  the same rank for 596 before and 766 now (in the other 5 SymPy's rank is
  one too large).
- **`diagonalize` said `NotDiagonalizable` for an identity matrix in
  disguise**, and `eigenvects` returned one vector for an eigenvalue of
  multiplicity 2 (`[[1, gamma(x + 1) - x*gamma(x)], [0, 1]]`): the
  eigenvector solve took the undecided entry for a pivot.  Both are refused
  now (see *Breaking*).  `eigenvects` also proves the eigenvalues pairwise
  different before it uses their multiplicities: `[[2, 0, x], [0, x, 1], [z,
  0, x]]` with `z` a zero in disguise had three "simple" eigenvalues, two of
  them equal for every `x`, and one eigenvector each.  Check (the 3,000
  matrices): wrong `diagonalize` 137 → 0, wrong `eigenvects` 137 → 0.
- **`is_diagonalizable()` was `Some(true)` for `[[1, 1], [0, x]]`**, a
  Jordan block at `x = 1`, and `None` for `[[sin(x), 1], [0, sin(x)]]`, a
  Jordan block for every `x` (see *Breaking*).  Check: wrong answers 172 → 0
  on the 3,000 matrices as written and 127 → 0 with the zeros written `0`.
  Of the 360 `Some(true)` that became `None` there, 338 were wrong (the
  matrix is not diagonalizable at some value of its symbols), 5 were right
  and are given up, 16 could not be classified and 1 has a repeated
  eigenvalue for every value.
- **`StateSpace::is_controllable()` was `true` for an input matrix that is
  zero**, and `is_observable()` for such an output matrix (see *Breaking*).

#### Calculus

- **`diff_with_dependent` by a number or by `2*x` was `0`** (see
  *Breaking*); `eval_derivatives` turned `Derivative(x*y + sin(x), 2)` into
  `0` and leaves it alone.  Check: 1,000 random expressions by 11
  non-symbols: a value 1,000 → 0; by a symbol the 1,000 results are
  unchanged and agree with a finite difference.
- **The limit engine declared a user's symbol positive, and a parameter
  named like an internal variable was captured.**  After
  `(sin(x)/x).limit(&x, &0)` a symbol named `__lim_r` was positive.
  `((__lim_w*x + sin(x))/x).limit(&x, &0)` was `oo` (it is `__lim_w + 1`);
  `((x^2 + __gwp0*x)/(2*x^2 + 1)).limit(&x, &oo)` was `1` (it is `1/2`);
  `dsolve` of an equation with a parameter named `__v`, `__r_sym` or
  `__clairaut_p` returned another solution than with the parameter named
  `q`; `solve(sqrt(x) + x^(1/3) - __t_radical, x)` returned three wrong
  roots; `integrate(1/(sin(x) + __wt), x)` came back unevaluated; after a
  `summation` a symbol named `__sum_index` was real.  The internal variables
  of the limit and series engines, of the ODE solvers, of `solve`, of the
  integrator and of `summation` now live in a name space of the library's
  own (see *Breaking*).  Check: each of 136 internal names used as the name
  of a parameter in 68 operations, against the same operation with the
  parameter named `q`: names with a changed or lost answer 24 → 0; of 26
  internal names that carry an assumption, 11 → 0 reach a user's symbol of
  that name.
- **An unevaluated one-sided limit was the two-sided node** (see
  *Breaking*).  Check: 960 limits at a jump of a function the engine cannot
  evaluate; in the 812 where both sides stay unevaluated, `left == right`
  812 → 0; a side equal to the two-sided node 876 → 0; none fails to read
  back through `parse` or JSON; the 148 with a value on some side are
  unchanged.
- **`check_ode_solution` was `false` for 6 of 24 correct solutions**, for
  example `y = 2*atan(exp(x))` for `y' = 1/cosh(x)`: an antiderivative in
  another form than the one the simplifier reaches.  The six are `true`.
  The residual now also goes through the zero test for expressions with
  symbols, for itself and for its numerator, before and after the
  angle-addition formulas.  Check: of 253 correct solutions in other forms,
  54 were `false` and 8 are (all eight solve their equation on the real
  line, or a part of it, only); of 430 wrong solutions and 7 that hold on a
  part of the line none is accepted, before or after.  `false` is now
  documented as "not proved": refuted at a point, or undecided.
- **`probably_equal` refuted identities that hold for the kind of symbol
  declared.**  Its sample points were fractions whatever the symbols'
  assumptions: for an integer `v`, `floor(v/2) + ceiling(v/2)` against `v`
  was `Some(false)`; for a positive `v`, `atan(v) + atan(1/v)` against
  `pi/2`.  A symbol with assumptions is now sampled at values proved to have
  every declared property (see *Breaking* for the `None`).  A symbol that
  cancels in the difference of the two sides took no sample at all:
  `sign(v) - t^2` against `1 - t^2` for a real `v` was `Some(true)` and is
  `Some(false)`.  Check: 810 identities of a declared domain: refuted at 1 /
  8 / 32 samples 99 / 168 / 169 → 0 / 0 / 0; 310 pairs that are not
  identities: called equal at 8 / 32 samples 25 / 30 → 10 / 1.
- **The inverse Mellin transform of a transform whose strip lies left of its
  pole returned the function of the other strip.**  The old function cannot
  know the strip; the new `inverse_mellin_transform_in_strip` takes it (see
  *Added*).

- **Two rules of `integrate` spent seconds on a high power before giving
  up** (second part of this release).  `∫ x^(759/2)·e^(-x/2) dx` took 14 s
  and `∫ e^(-x/8)·x^(321/2)·(1 + 323·x)^(-162) dx` 41 s before they came
  back unevaluated, so `mean()` of a truncated `ChiSquared(759)`, `mgf` of
  `FDistribution(323, 1)` and `variance()` of a mixture with
  `ChiSquared(479)` took 14, 37 and 16 s.  The three integrals behind them
  take 0.07, 0.12 and 0.03 s (14.16, 41.45 and 5.69 s before), and the
  three statistics calls 0.08, 0.13 and 0.11 s.  Integration by parts with
  a polynomial factor whose chain of steps is longer than 64 and a
  transcendental factor now looks for the remaining integral two levels
  deep instead of twenty, and the cyclic rule (`∫ eˣ·sin x`) declines a
  factor of degree above 64; both sizes are read off the expression before
  any work.  Check: 1,757 integrals of this class: 882 found before and
  after, none lost and none gained; 4 are written in another order (equal,
  checked exactly); calls above 1 s 161 → 60, of them over the 20 s limit
  42 → 8 (those 8 are over it before the change too).

#### Core

- **A closure inside `Ex::replace` that built an expression never
  returned.**  `replace` and `try_replace` ran the caller's closure while
  they held the context's lock, so a closure that built its replacement
  (`e.replace(|v| if v == &x { Some(&x + 1) } else { None })`), called the
  context (`ctx.int(2)`), printed an expression or asked a question about
  one waited for itself for ever.  The closure now runs with no lock held.
  What it is shown is unchanged: every distinct node of the original
  expression once, children first.  Check: six kinds of closure on 300
  random expressions each: none returned (stopped after 20 s) → 1,800 right
  results.
- **A Gröbner basis had no bound on its work** (see *Breaking*).  Check: 600
  random systems against SymPy's `groebner`: 0 wrong and 0 refused, and the
  output is byte-identical to that of 0.60.0.  The largest basis of the test
  suite spends 1 % of the budget (966,189 units), no basis of the golden
  corpus 1,000 units.
- **`Poly` kept coefficients that are zero by an identity** (see
  *Breaking*).  Check: 1,000 polynomials whose coefficients are drawn from
  12 expressions that are zero by an identity and 12 that are not: 405 with
  a zero coefficient kept → 0; none with a non-zero coefficient dropped,
  before or after.
- **`mod_pow(2, -1, 7)` was `0`** (see *Breaking*).  Check: 20,000 triples
  against Python's `pow(b, e, m)`: 6,428 wrong → 0.
- **The compiled `fibonacci(x)` and `lucas(x)` were NaN off the integers.**
  `compile()`, `to_rust_fn` and `to_c_fn` gave NaN for a non-integer
  argument where `eval_f64` gives the real value (`fibonacci(1/2)` =
  0.5688644810057831).  The `f64` routines now compute the same
  continuation, `F(x) = (φ^x - cos(πx)·φ^(-x))/√5` and `L(x) = φ^x +
  cos(πx)·φ^(-x)`; integers are computed as before, bit for bit.  The
  compiled `lucas(n)` of an integer beyond ±1475 was NaN (`∞ - ∞`) and is
  `±∞`, as `fibonacci(n)`.  Check: 2,687 points against mpmath on each of
  the three back ends: NaN at 2,543 (`fibonacci`) and 2,573 (`lucas`) → 0,
  largest relative error 1.8·10⁻¹⁵.
- **`(x > 1).args()[0].not()` built `!x`** (see *Breaking*).  Check: 2,000
  random Boolean and 2,000 random set expressions: a handle of the wrong
  kind reachable through `args()` in 2,000 and 1,949 of them → 0 and 0.
- **`Frequency::from_angular_velocity` did not divide by 2π**, and neither
  did the two `From` conversions (see *Breaking*).  Check: 500 speeds, both
  directions: 1,000 wrong of 1,000 → 0.

#### Statistics

- **Quantiles found by a root search.**  `quantile_f64` and `isf_f64` of a
  density without a closed quantile (a truncation, a mixture, an order
  statistic, a transformed law) searched for the root by halving the *width*
  of a bracket, each step a certified evaluation of the distribution
  function: a bracket of 300 decades cost a thousand evaluations.  The
  quartile of a Cauchy law truncated to `[-3.2·10²⁹⁹, 3.08]` took 12.1 s
  (and the nine quantiles the randomized test asks for, minutes).  The
  search now has a bound on its evaluations.  Where there is no starting
  estimate it first looks near the point where 0.60.0 started (at most 11
  evaluations, in steps that grow) and remembers what it learns, so that
  the distribution function is not evaluated at the largest double and at
  other far-away numbers, where one evaluation can take more than a second.
  Then the bracket is the support itself, narrowed in the order of the
  floating-point numbers (at most 12 evaluations), and the root search gets
  128 steps, which always suffice then.  The median of such a law that is
  symmetric about 0 is exactly 0, as in 0.60.0.  A truncated or mixed law
  is no longer simplified at each point (10 ms of the 12 ms of an
  evaluation).
  The quartile takes 0.12 s.  Results that needed no wide bracket are
  bit-identical; the others agree within the documented tolerance
  (`-1.1708495661125393` for `-1.170849566112539`, the two doubles next to
  the root).  Check: 611 mixtures and truncations at levels from `10⁻³⁰⁰`,
  against mpmath at 700 digits: 0 wrong before and after, the same 17
  refusals, 26.2 s → 4.1 s of CPU.
- **Student t and F distribution functions at extreme shapes.**  `cdf` and
  `sf` of `StudentT(ν)` wrote the incomplete beta function at the argument
  `ν/(ν + x²)`, which for `ν = 6.6·10²³⁶` is `1 - 1.5·10⁻²³⁶`: 0.19 s per
  evaluation, and every call evaluated its result a second time only to ask
  whether the point lies in a far tail, although these families have no
  other form for a far tail.  At a number the function is now written in the
  complementary argument where that is below `2⁻¹⁶` (the same value by
  reflection; likewise `FDistribution`), and the question is asked only of a
  family that has the other form.  `StudentT(6.6·10²³⁶).cdf(-3.1067)`: 0.40
  s → 0.03 s, the same 25 digits.  Check: 611 `cdf` / `sf` values at shapes
  up to `10^±300`: 61 that 0.60.0 refused ("precision exhausted") are
  answered, the other 519 are identical to 25 digits, none became a refusal;
  493 of the 496 with an independent value agree to `10⁻²⁰`, and the other 3
  were checked by hand (there mpmath rounds an argument next to 1 to 1).
- **`Distribution::transformed` of a long list of equally likely values.**
  A map proved strictly increasing or decreasing on the interval the values
  span has distinct images in the order of the values, so a table of more
  than 256 values is built without evaluating its images, and `cdf`, `sf`,
  the mass function and the quantiles find a point by bisection and add the
  masses as integers.  `√X` of a 100,000-sided die: the table 1.36 s → 0.33
  s; `sinh X`: 4.7 s for the table and 2.6 s per query → 0.21 s and 0.05 s;
  `tanh X`, which did not finish in five minutes (its images are `1.0` in
  doubles from `X = 19` on), 0.21 s.  The values are the same wherever
  0.60.0 answered.  Check: 400 lattices of 257 to 3,000 values under 13
  monotone maps, exact against the lattice: 0 wrong before and after, 28.2 s
  → 5.4 s of CPU.  A lattice with unequal masses (`Binomial`,
  `Hypergeometric`) gains nothing (*Known issues*).

- **Quantiles of a mixture of discrete laws** (this entry and those below:
  second part of this release).  `quantile_f64` and `isf_f64` ran a
  symbolic summation before the search, to ask whether the mixture has a
  closed distribution function.  `1/2·Hypergeometric(10, 6, 4) +
  1/2·NegativeBinomial(36, 1/2)`: `quantile_f64(0.3)` 0.95 s → 2 ms (`3`),
  `quantile_f64(1e-300)` 0.95 s → 2 ms (`0`), `isf_f64(1e-300)` 1.3 s →
  0.015 s (`1185`); the values are those of exact fractions.
- **Quantiles of a large hypergeometric law** are decided in one pass over
  integers; each step of the search used to build both tails as fractions
  of 49,000 bits.  `Hypergeometric(90000, 36562, 78750)`:
  `quantile_f64(0.3)` 1.2 s → 0.10 s (`31966`), `isf_f64(1e-300)` 8.5 s →
  0.12 s (`33749`).  Check: 288 quantiles of hypergeometric laws against
  exact integers, none differs.
- **A truncated hypergeometric law had no quantile.**  Every quantile of
  `Hypergeometric(60000, 46875, 10312)` truncated to `[12, 6573]` was the
  error `FreeSymbol("_t")`, which names an internal variable, after 0.39 s;
  `quantile_f64(1e-300)` is `5927` in 0.07 s.  `cdf` and `sf` of a
  truncated law at a number are now formed from the inner law's forms at
  that number.
- **Quantiles of geometric, negative binomial and truncated Poisson laws.**
  The search stepped by 1 from its guess; beyond `2⁵³` that does not move a
  double, and the same point was asked again and again.  It now steps by
  the spacing of the doubles there, starts from a closed form (geometric)
  or from the gamma law that a negative binomial law approaches, and has a
  bound of 2,048 steps, at which it refuses.  `Geometric(1/(25·10²⁵⁰))`:
  `quantile_f64(1e-4)` 0.78 s → 2 ms, `isf_f64(1e-4)` 1.2 s → 4 ms.
  `NegativeBinomial(21590, 1/(1.25·10¹⁸¹))`: `quantile_f64(1e-300)` 11.7 s →
  0.06 s, `isf_f64(1e-300)` 17.5 s → 0.03 s.  `NegativeBinomial(1000,
  10⁻¹⁰⁰).quantile_f64(0.3)`: 2.0 s → 0.012 s.  The same doubles in each
  case.  `Poisson(3974955008)` truncated to `[0, 3974720536]`:
  `quantile_f64(1e-300)` was refused after 0.7 s ("factorial … overflows")
  and is `3972603912` in 0.007 s.  Check of the four entries: a benchmark of
  298 laws, of which both trees complete 9,632 quantile calls in the time
  allowed: no value differs, no value became a refusal, 86 refusals became
  values (25 of the truncated Poisson law, 61 of two truncated
  hypergeometric laws; all 86 checked, none wrong), 1,103 calls are faster
  beyond 1.2 times + 20 ms and 2 slower (both were refusals after 9 ms and
  are values), 1,775.8 s → 489.0 s of CPU.
- **A sum of two gamma laws whose common scale is written in two ways.**
  `sum_distribution` compared the parameter that two laws must share (`p`
  of two binomial or two negative binomial laws, the scale of two gamma,
  exponential or chi-squared laws) as written, so `Gamma(55/2²⁰, 2·ln 2) +
  Exponential(1/(2·ln 2))` was `None`: the exponential law's scale comes out
  as `ln 4`.  Two parameters are now equal when their difference is proved
  zero; a pair that is not proved equal still gives `None`.  The sum is
  `Gamma(55/2²⁰ + 1, 2·ln 2)`.  Check: 517 sums: sums not recognised
  although the parameters are equal 50 → 0; a law returned although they
  differ 0 → 0; 1,018 means and variances of the returned laws checked,
  none wrong.
- **The order statistic of a law on a finite range of integers.**
  `order_statistic(Binomial(843, 99999999999991/10¹⁴), 2, 1)` did not
  return in 70 s: the table was built by expanding a polynomial in the
  partial sums of the masses, kept as expressions.  The masses are now
  computed in integers from the law's exact tails, and a table whose
  fractions would be too long is returned as the `OrderStatistic` family
  (see *Breaking*): 0.05 s, for each of the 21 pairs up to six draws.  The
  tables of `Binomial(200, 123456789/10⁹)` held products of powers, and 18
  of its 21 cases did not finish their quantiles in 20 s; they hold
  fractions, all 21 answer, and a quantile takes 1 to 2 ms.
- **The first of one draw is the law itself.**
  `order_statistic(Poisson(4), 1, 1).variance()` took 0.7 s to form a sum
  that `eval_f64` refused; it is `4`.  The distribution function of a
  maximum is `F(x)ⁿ` and the survival function of a minimum `S(x)ⁿ`,
  written in the parent law's own functions: to refuse the mean of the
  minimum of two `NegativeBinomial(36, 1/2)` took 7.1 s and takes 0.007 s.
- **`transformed` of a finite law under `tanh`.**  `tanh X` for `X ~
  Hypergeometric(4955, 4800, 1703)` took 12.5 s: every image is the double
  `1.0`, and each of the 12,090 pairs of images was compared by a proof of
  equality.  A map proved strictly increasing or decreasing on the range of
  the values has distinct images, and they are no longer compared: 0.014 s,
  the same table.  Check of the last three entries: a benchmark of 1,463
  cases (882 order statistics, 517 sums, 64 transformed laws): 10,425 calls
  answered, 346 more than before and none fewer; no value became a refusal
  and 60 refusals became values; 4,614 values checked against the
  definition in exact integers and against SciPy, none wrong; the 64
  transformed laws give identical results in 3.0 s instead of 16.2 s.

#### Questions and round trips

- **A query of several properties was `None` when one of them is false.**
  `x.query(Props::POSITIVE | Props::NEGATIVE)` for a positive `x`, and
  `query(POSITIVE | INTEGER)` of `1/2`, were `None`: a set of properties was
  false only when every one of them was known false.  It is `Some(false)` as
  soon as one property is false, `Some(true)` when all are true and `None`
  otherwise (`cos(pi/16).query(POSITIVE | REAL)` was `None` and is
  `Some(true)`).  Nothing inside the library asked for more than one
  property.  Check: 784 expressions by 276 pairs of properties: answers that
  are not the conjunction of the two single answers 67,302 → 0.
- **`Context::query` was `None` where `Ex::query` was `Some(true)`**:
  `ctx.query(&e, Props::POSITIVE)` for `e = cos(pi/16)`, `cos(1)`, `sin(3)`,
  `pi - 3`, `sqrt(2) - 1`, `log(2)`.  The two are one function now.  Check
  (the same 784 expressions): answers on which the two differ 1,594 → 0.
- **`Equation::new(x, 3).is_identity()` was `None`.**  An equation that
  `equals` neither proves nor refutes is now evaluated at six fixed points;
  one point that is proved to lie in the declared domain of every symbol, at
  which both sides have a finite value and the values are certified
  different, makes the answer `Some(false)`: `x = 3`, `x = y`, `sqrt(x^2) =
  x`, `abs(x) = x`, `atan(tan(x)) = x`.  `sqrt(p^2) = p` for a positive `p`
  is `Some(true)` as before, and an equation that is neither proved nor
  refuted (`f(x) = 3` for an undefined `f`) stays `None`.  Check: 1,851
  equations: of the 1,322 that fail at some point, `Some(false)` for 112 →
  1,322; of the 505 identities, `Some(true)` for 502 and `None` for 3,
  before and after; no wrong answer, before or after.
- **A fraction is not a prime, and neither is 1.**  `is_prime_value()` was
  `None` for `1/2` and for `pi`; it is `Some(false)`.  `is_prime()` and
  `is_composite()` were `None` for `1`, for negative integers and for every
  integer above 2⁶⁴.  Now an integer below 2 is neither, an integer below
  `3.3·10²⁴` is decided by the test that is a proof there (`2^64 + 13` is
  prime, `2^67 - 1` is not), and beyond that a number with a witness of
  compositeness is composite.  A probable prime beyond `3.3·10²⁴` (`2^89 -
  1`) stays `None` in `is_prime()`, because the test there is not a proof;
  `is_prime_value()` reports the test's verdict as before, and its
  documentation says so.  Check: 2,599 inputs against SymPy: undecided by
  `is_prime` 1,499 → 142; no wrong answer, before or after.
- **The printed form of a `RootSum` did not read back.**
  `integrate(1/(x^5 - x + 1))` prints `RootSum(2869*__rs_t^5 + …, __rs_t ->
  …)`, which `parse` refused ("expected expression, got Gt").  The parser
  reads the form, and `parse(e.to_string()) == e` for such a result.  Check:
  284 integrals with a `RootSum`: refused 284 → the same expression 284.
- **`to_mathml` refused `RootOf` and `RootSum`**, which `solve` and
  `integrate` return and `to_latex` prints.  They are written as a call
  under their name: `RootOf(poly, index)` and `RootSum(poly, var ↦ expr)`.
  Check: 1,465 roots and 284 integrals: refused → well-formed MathML, all of
  them.
- **Documentation: `compile` does not evaluate every function that
  `eval_f64` does.**  Four sentences (README, and the book's pages on known
  limitations, complex analysis and code generation) said that `compile`
  evaluates the incomplete gamma functions and the Gegenbauer, Jacobi and
  associated Legendre / Laguerre polynomials with symbolic parameters, and
  one said "every numerically evaluable node is supported".  `compile`
  refuses them, like `to_rust_fn` and `to_c_fn`; with literal parameters
  `eval` expands them first and `compile` takes the expansion.  The book
  also said that `to_mathml` refuses `RootOf` and `RootSum`.

### Changed

- **The documentation of `Ex::eval_f64` says what it certifies for a
  definite integral.**  It promised "the nearest `f64`" for every
  expression.  An expression with an unevaluated definite integral
  (`Integral(f, x, a, b)`) is certified to 8 digits (a relative error below
  `2⁻³⁰`).  Of 416 such integrals 149 were the nearest `f64`; the worst was
  1,914 units in the last place off (`3.5·10⁻¹³` relative).  Certifying 16
  digits makes all 416 the nearest `f64`, but costs 7.5 times as much in
  total (2.86 s → 21.5 s) and 500 times for the median integral (0.07 ms →
  36 ms), so the behaviour stays and the sentence was corrected.  For the
  nearest `f64`, parse `eval_decimal(20)`.
- **`gamma` costs more.**  The bits that were missing are now computed: at
  ordinary arguments `gamma`, `binomial`, `beta` and `factorial` take 1.6 %
  more time at 16 digits, 4.7 % at 30, 6.0 % at 100 and 0.4 % at 1,000; at
  arguments up to `7·10⁷`, up to 10 % more (at 30 digits).  The values
  printed by the timing runs are identical.
- **The zero tests of a matrix call have a work budget**, counted in nodes
  of the entries tested (the same on every machine); when it is spent, or an
  entry is too large for the proofs, the entry is undecided.  The cost of
  the stronger test: the 1,657 matrix tests of the suite take the same time
  (394.2 s → 392.0 s); the worst case built for it, one elimination of a 4×4
  matrix of sixteen entries that no test decides, takes 165 ms where 0.60.0
  took 1 to 2 ms (and divided by the entries); on the 3,000 matrices of the
  check the whole run takes 8 % less CPU (2,449 s → 2,248 s), and 16
  matrices take more than twice as long plus 0.3 s for the nine calls of the
  check together (the largest: 1.14 s → 3.12 s), each a refusal now where
  0.60.0 answered on an undecided pivot.
- **`Poly::new` with coefficients that hold functions or irrational
  constants runs the zero test on each coefficient**: 200 constructions of
  `(sin(a)*x + exp(b)*y + log(c) + pi)^4` take 0.12 s instead of 0.05 s, of
  `(sqrt(2)*x + pi*y + e + log(3))^5` 0.14 s instead of 0.09 s.
  Coefficients that are rational numbers take the old path (same times);
  coefficients that are polynomials in symbols cost 1 to 3 % more (`(a*x +
  b*y + c)^6`: 162 µs → 166–168 µs).
- **`check_ode_solution` and `Equation::is_identity` do more work**: the 690
  calls of the check of `check_ode_solution` take 2.8 s instead of 1.7 s,
  the 1,851 of `is_identity` 1.23 s instead of 1.02 s.
  `symplex::ode::checkodesol`, which the solvers call, is the proof alone
  and does not pay for the refutation at points.
- **Distribution functions print differently at a number in two cases**:
  `cdf` and `sf` of a truncated or mixed law are no longer simplified there
  (the value is the same; the expression may print in another form), and
  those of `StudentT` and `FDistribution` use the complementary argument of
  the incomplete beta function where the usual one is within `2⁻¹⁶` of 1.
- `Ex::replace` walks as fast as before (300 walks of a sum of 455 terms:
  0.15 s → 0.16 s), and a Gröbner basis that is computed takes the time it
  took (within 4 %: katsura-5 in lex order 1.43 s → 1.42 s, katsura-6 in
  grevlex 2.75 s → 2.81 s).
- **`integrate_numeric` costs more where its first estimate is not
  trusted** (this entry and those below: second part of this release).  A
  wrong value that came back in milliseconds is now a refusal, or the right
  value, after the time of the arbitrary-precision quadrature.  Of the
  values that became refusals in the three sets of *Breaking*, the 291 that
  are slower than before (209, 47 and 35) take a median of 0.24 s, 0.19 s
  and 0.80 s; 120 of them more than 0.3 s, 45 more than 1 s, the slowest
  4.05 s (8 ms before).  The
  sets as a whole: 308 s → 423 s, 100 s → 120 s and 187 s → 221 s; calls
  above 0.3 s: 448 and 460 in two runs before, 585 after, of 3,676.  Of the
  calls that return a value before and after, 109 are slower beyond 1.2
  times + 20 ms (59 of them with no parameter beyond `10^±15`); 68 of the
  109 print the same value.  Ten have ordinary parameters, among them
  `StudentT(10)`, `∫ x·f` = 0: 4 → 75 ms; `Beta(40, 1/3)` with a cosine:
  129 → 226 ms; `Gamma(200, 1)`, `∫ x·f`: 76 → 126 ms; three mixtures with
  `Beta(1/2, 1/2)`: 104 → 195, 176 → 270 and 227 → 315 ms.  The largest
  increase for an unchanged value: 1.47 s → 2.35 s.
- **A refusal can take seconds.**  `integrate_numeric` refuses after up to
  4 s (above); the incomplete beta function beyond `a + b = 2⁵⁴` refuses
  when its budget is spent (0.3 to 0.5 s measured) where its estimate does
  not refuse at once.  The bounds are counts of work (steps, evaluations,
  bits) fixed before the work starts, never a clock.
- **Order statistics of binomial laws with long fractions cost more to
  build and far less to ask.**  `Binomial(200, 123456789/10⁹)`: building
  the table 0.10–1.0 s → 0.30–1.9 s and its first `cdf` 0.004–0.08 s →
  0.2–1.7 s (201 exact fractions of up to 35,900 bits); its quantiles went
  from up to 19 s to 2 ms.  `Binomial(843, 1/3)`, the maximum of six:
  building 0.40 s → 0.53 s.  In the benchmark of 1,463 cases 38 calls are
  slower beyond 1.2 times + 20 ms: these 32, 2 of `Binomial(40, p)` with a
  14-digit `p` (first `cdf` 6 → 30 ms) and 4 beyond the envelope (2–6 ms →
  29 ms).  `sum_distribution`: the largest call 1.0 ms → 1.8 ms.
- **The quantile search without a starting estimate** makes up to 11
  evaluations before it brackets (see *Fixed*).  Against 0.60.0, on 7,779
  quantile calls of 242 laws, measured on that change alone: 1,616 s → 493
  s of CPU, and 14 calls are slower beyond 1.2 times + 20 ms (1.3 to 1.7
  times, 37 to 116 ms more): quantiles of the first of five `Gamma(25,
  12√2/7)`, of the first of five `χ²(60)` and of the first of three
  `Gamma(25, 12√2/7)`.
- **`integrate`**: four of the 882 integrals of the check are written in
  another order (see *Fixed*), and one entry of the Rubi suite that ran
  into its time limit comes back unevaluated in 0.3 s instead of 10 s; the
  integrals that suite finds are the same (30,768 and 115).

### Infrastructure

- **The API snapshot.**  `api/public.txt` lists every public item with its
  full signature (7,743 lines), generated by `scripts/api_snapshot/` from
  rustdoc's JSON; the CI job "API snapshot" fails when it differs from the
  code, on a pinned nightly (`API_TOOLCHAIN`).  It shows what
  `cargo semver-checks` does not report: a changed parameter or return
  type, and an addition.
- `scripts/codemod/`: the rewrite toolkit for the user side of the 1.0 API
  changes (131 rules in 7 sets, dry run by default, 54 tests of its own).
- `tests/v36/v36_s17c_review_findings.rs`: the defects of 0.60.0 that the
  review of the public API predicted by reading and a run confirmed, one
  test each, switched off with the reason until its fix.
- Tests of this release, `tests/v36/`: `v36_s18_issue8.rs` (2 tests),
  `v36_s18b_numeric.rs` (10), `v36_s18c_matrices.rs` (15),
  `v36_s18d_calculus.rs` (19), `v36_s18e_core.rs` (21; one of them,
  `the_default_budget_refuses_cyclic_6`, is switched off because it takes
  about 90 s in a debug build and 5.5 s in a release build, where it
  passes), `v36_s18f_stats.rs` (8) and `v36_s18g_deciders.rs` (14), and unit
  tests beside the code (`evalf::gamma`, `evalf::wp`, `evalf::quad`,
  `poly::groebner`, `calculus::ode`).
- `tests/v36/v36_s17c_review_findings.rs`: 27 of its 38 switched-off tests
  run now; 11 stay off (*Known issues*).  Three of the 27 state another
  contract than they did while switched off, because the fix chose it: the
  test of `eval_f64` on a definite integral asserts 8 certified digits and
  is renamed (`…_is_the_nearest_double` → `…_is_certified_to_eight_digits`);
  the test of the inverse Mellin transform asserts the round trip through
  the new method; the test of `args()` asserts that a relation has none.
- Nine older tests pinned a value that this release corrects and were
  changed with it, one assertion or one name each: `v35_linalg`
  (`is_diagonalizable` of a matrix with a double eigenvalue at `k =
  0.5951…`: `Some(true)` → `None`), `v02_transforms_limits` (the one-sided
  node), `v21_units` and `legacy/round2_domains` (50 Hz → 50 rad/s),
  `v02_backends_compile` (`fibonacci(2.5)` compiled to NaN),
  `unit/test_assume_queries` (`is_prime(1)`), `unit/test_ntheory`
  (`is_prime_value(1/2)`), `v02_ergonomics_equation` (`is_identity` of `x =
  2`), `v09_output` (MathML of a `RootOf`).
- **The harness of the statistics fuzzer, `fuzz_stats`, changed with the
  fixes; it checks more in one place and less in four.**  More: a lattice of
  equally likely values (`Die`, `DiscreteUniform`) is transformed into a
  table whatever its length (the cap was 20,000 values).  Less: (1) a
  lattice with unequal masses is transformed only up to 512 values
  (`MAX_TRANSFORMED_UNEQUAL`; the cap was 20,000, and the queries of such
  tables were as slow in 0.60.0); (2) a new skip, `leaves_the_doubles`: an
  integral check, or the evaluation of a moment generating or characteristic
  function left as an integral, is not started when the integrand, compiled
  to `f64`, is not finite at a sample point; (3) the check of a
  characteristic function against its quadrature is left out for tails of
  order below 4 (it was: below 1); (4) an input starts no new step after 2 s
  (it was 5 s), read from the clock.  Unchanged: the skip of long lattices
  whose tails are sums of their masses (`tails_are_long_sums`,
  `MAX_SUMMED_ATOMS`) and the limit `|mean| ≤ 10⁸` of the first-moment
  check.  `fuzz/README.md` lists the five skips and what would remove each.
- `api/public.txt` has five lines more: the three functions and the variant
  under *Added*, and `__macro_support::with_groebner_work_cap`, a hidden
  hook by which the tests run a Gröbner basis under a small budget (not part
  of the interface).
- **The randomized test program of the statistics module, `fuzz_stats`,
  draws inside the envelope by default** (this entry and those below:
  second part of this release).  The working rule for the statistics code
  is: never a wrong answer anywhere; inside the envelope the call answers;
  beyond it a fast, honest refusal is enough.  The envelope: finite `f64`
  arguments, distribution parameters between `2⁻⁵³` and `2⁵³` in magnitude,
  probabilities and levels down to `10⁻³⁰⁰`.  This is the roadmap's
  decision D-2, taken for now on the roadmap's recommended default.  The
  test program therefore draws distribution parameters inside `2⁻⁵³ … 2⁵³`,
  and that is what the nightly job runs; `FUZZ_STATS_BEYOND=1` in the
  environment restores the wider draws of 0.60.0 (powers of ten to
  `10^±300`), for the campaign before a release.  The saved inputs serve
  both modes: the same bytes are read, and a draw beyond the range is
  folded into it.  Levels and sample points are drawn as before in both
  modes, so a law truncated at a far quantile still has far ends.
- **A certified integral that contradicts the expected value fails the
  test.**  Before: the test program split the range at nine quantiles and
  asked again; it said "ok" when that found the missing mass, a skip when
  the second call refused, and a failure when it had no time left for the
  quantiles.  So the verdict depended on the clock: a certified `0.25` for
  an integral that is 1 failed only in the slower build of the nightly job.
  After: the check fails at once, and the split is used only when the
  first certified call refuses.  The check of a moment generating or
  characteristic function also names the integral checks it skipped because
  the quadrature refused; it said "ok".
- **A campaign that predicts the nightly job.**  A script kept outside the
  repository runs `fuzz_stats` as the nightly job does (its build with the
  memory checker, many processes side by side, half of the job's time limit
  per input) on a copy of the saved inputs, and replays every input it
  saves on a plain build.  `CONTRIBUTING.md`, "Before a release", says when
  to run it; its first two runs are under *Known issues*.
- `probes/hunt/` (`hunt.sh`, `hunt_diff.sh`, `oracle.py`): the kit by which
  a fix is shown to hold beyond its reproducer.  It evaluates a list of
  expressions on the tree before the fix and on the tree with it, sorts the
  changed pairs by kind (value → value, value → refusal, refusal → value,
  slower) and gives a verdict per line against mpmath.
- The nightly job uploads the saved inputs of the night as an artifact
  (`fuzz-corpus-<target>`, kept 7 days), whatever the outcome of the run,
  so that a fix can be tested against them; a failing input is uploaded
  before it (`fuzz-<target>`).
- `tests/v36/v36_s18h_fuzz_findings.rs`: the wrong answers that the long
  run found, six tests, each switched off with its reason until the fix.
  Four run now; two stay off, both the narrow part that a numeric integral
  misses (*Known issues*).
- Tests of the second part, `tests/v36/`: `v36_s18j_betainc.rs` (5 tests),
  `v36_s18k_quantiles.rs` (7), `v36_s18l_integrate.rs` (4),
  `v36_s18m_order.rs` (7) and `v36_s18q_quadrature.rs` (5).

### Known issues

- **Findings of the review that stay until the interface changes.**  Each is
  confirmed by a run and has a test that stays switched off in
  `tests/v36/v36_s17c_review_findings.rs` (the two macro findings are
  compile errors and have none); the fix of each changes a public signature,
  so it comes with the named package of the 1.0 interface work.
  - Declaring a symbol a second time (`symbol_with` on an existing name)
    leaves expressions built under the first declaration: with `n` an
    integer `cos(pi*n)` is built as `(-1)^n`; after `ctx.symbol_with("n",
    &[Real])` that expression is still `(-1)^n`, which is `I` at `n = 1/2`
    where `cos(π/2) = 0` (package V2a).
  - A symbol named like a constant prints as the constant and reads back as
    it: `ctx.symbol("i")` in `i^2 + 1` prints `i^2 + 1`, which `parse` reads
    as `0`; the same for `e`, `E`, `I`, `pi`, `oo`, `inf`, `nan`, `zoo`,
    `EulerGamma`, `Catalan`, `GoldenRatio` and their other spellings
    (package M1).  JSON keeps the symbol.
  - `expr!` reads `E` and `I` as the constants although variables of those
    names are in scope: `expr!(ctx, E - I*R)` is `e - i·R` (package M1).
  - `kurtosis` is two quantities under one name: `Distribution::kurtosis` is
    `E[(X - μ)⁴]/σ⁴` and `stats::data::kurtosis` is that minus 3
    (Bernoulli(1/2): 1; its population `[0, 1]`: -2) (package ST1).
  - The plain distribution constructors do not check their parameters:
    `Distribution::normal(0, -1)` has a negative density of total mass -1
    (package ST1; the `try_` constructors check).
  - A fit that did not converge is returned: `logit` with `max_iter = 1` is
    `Ok` with `converged == false`, the coefficients `[0.0495, 0.396]` and
    the p-value 0.0050, where the converged fit has `[0.0639, 0.5115]` and
    0.0015 (package ST2).
  - "No root in the declared domain" is reported in two ways by `solve`:
    `Ok([])` for a polynomial (`x + 3` for a positive `x`),
    `Err(NoSolution)` for anything else (`exp(x) - 1`) (package SV1).
  - Six assumption flags are accepted and read by nothing: with `A` and `B`
    declared `NotCommutative`, `A*B - B*A` is `0` (package TR1).
  - A NaN or infinite `f64` operand is accepted silently by the operators
    (`&x * f64::NAN` is the `nan` node) where `Context::from_f64` refuses it
    (the N packages).
  - A non-symbol where a variable belongs is not refused everywhere:
    `sin(x).limit(&zero, &x)`, the arguments swapped, builds `Limit(sin(x),
    0, x)`, and `assume(Negative)` on the number 3 is `Ok` and does nothing
    (the `Symbol` parameter type).  The internal `diff` still returns `0`
    for such a variable; `Ex::diff`, `diff_with_dependent` and
    `eval_derivatives` are guarded since this release, `Matrix::diff`,
    `Quaternion::diff` and the `diff` of a quantity with a unit pass their
    variable on unchecked (read, not run).
  - `dim!` accepts a dimension error: `dim!(ctx, Dimensionless: sin(len))`
    compiles for a `Length`, and `sqrt(area)` passes as dimensionless
    (experimental tier).
  - `sym!` expands to an expression with `?` and cannot be used in a
    function that does not return `Result`.
  - An order relation with a side proved non-real is undecided, not false:
    `I.is_less_than(1)` and `is_greater_than` are `None`, and the relation
    `I < 1` stays as it is; the inequality solvers already return the empty
    set (convention D-3 of the 1.0 design, not implemented).
- **Numerical evaluation.**
  - **A numeric integral can miss a narrow part of its integrand and
    certify the rest.**  Found by the long run of the randomized tests, the
    same in 0.60.0, not fixed (roadmap B-C07-01).  The density of
    `1/2·Gamma(5/2, 10⁻²⁰) + 1/2·Normal(0, 1)` over the real line
    integrates to `0.5`: `integrate_numeric` returns `Ok(0.5)` with a
    claimed error of `1.2e-11`, and `integrate_numeric_decimal` prints
    `0.5` with 12 and with 30 certified digits.  The integral is 1.  The
    gamma half lies within `10⁻²⁰` of 0, behind the values of the normal
    half on the same piece of the range; no node of the quadrature reaches
    it, and a sum that agrees with itself on what it missed is taken as
    converged.  With a scale of `10⁻⁶` only `integrate_numeric` is wrong
    (the certified digits are `1`).  On the 1,452 integrals of mixtures
    whose scales differ by `10³` to `10³⁰⁰` measured for this release, 473
    values of `integrate_numeric` and 378 at 12 certified digits are still
    wrong (531 and 386 before); of the 480 integrals with a far singular
    point, 67 and 30 (105 and 38 before).  They were not gone through one
    by one; those looked at are of this kind.  The closed forms of the
    statistics module do not take this route (the closed characteristic
    function of the failing input is right).  Two tests of
    `tests/v36/v36_s18h_fuzz_findings.rs` stay switched off for it.
    **It does not need extreme numbers.**  The run of the randomized tests
    on this release's code found it with everyday parameters, and 0.60.0
    returns the same values: the density of `1/2·Normal(−64, 1) +
    1/2·Normal(0, 1)` over the real line integrates to `0.5`, by
    `integrate_numeric` and with 12 certified digits (two bumps 64 apart;
    with 8 or 20 between them the answer is 1); the density of
    `Normal(−2805, ln 2)` over the real line integrates to `0`, by both
    (`Normal(300, 1)` is right); `1/2·Exponential(160432) + 1/2·Gamma(1,
    1)` over `[0, ∞)` gives `0.5`, by both.  Until this is fixed, do not
    rely on a numeric integral over a long range of an integrand whose mass
    sits in a short part of it far from 0: split the range at points near
    the mass, or use the closed forms (`cdf`, `mean`, `mgf`, …).
  - `integrate_numeric` returns `0.0` for a density whose mass lies between
    two nodes of the quadrature and does not underflow there:
    `LogNormal(-300, 1)` over `[0, ∞)`, whose integral is 1.  Ten such
    cases were counted among the 1,744 integrals before the changes under
    "Numeric integration" (`LogNormal(±300, ·)`, `Weibull(10¹⁶⁰, 31/2)`,
    `Gamma(5, 10¹⁶⁰)` with a cosine or a sine); three of them, of
    `LogNormal(-300, ·)`, are confirmed `0.0` after those changes, and the
    others were not looked at again.  A law with ordinary parameters did
    the same in the test program's run:
    the density of `Normal(393, ln 2)` shifted by −9 gave `Ok(0)`, and `0`
    at 12 certified digits (measured before the changes under "Numeric
    integration" were merged; not measured again).
  - `integrate_numeric` refuses the densities of `Normal(0, 10⁸⁰)`,
    `Normal(0, 10⁴⁰)` and `Exponential(10⁻⁸⁰)` although
    `integrate_numeric_decimal` at 12 digits answers `1`: the 17-digit
    certified computation that it asks for fails (cause not found).  Five
    right values with a parameter beyond `10^±15` are refused now (see
    *Breaking*).
  - The refusals of `integrate_numeric` are slow, and slower than before
    (see *Changed*): of the three sets measured, 283 of 1,744, 88 of 1,452
    and 214 of 480 calls take more than 0.3 s.  `(cos(s·x)·f)` for the
    density of `1/2·χ²(809) + 1/2·Normal(0, 1)` took 9.9 s to refuse in the
    long run and was not worked on.
  - `integrate_numeric_decimal` at many digits on an integrand with a
    narrow peak can now end in "precision exhausted" where it printed
    digits (no such case at 12 digits among the integrals measured; 30
    digits were not measured).
  - The density of `1/2·Exponential(1) + 1/2·Gamma(5/2, 1)` over the real
    line: `integrate_numeric` fails with "integrand is not finite near x =
    0.9999999999995453" and 12 certified digits are refused too, before
    and after this release's changes.
  - The incomplete beta function beyond the envelope: 14 right values of
    the check at huge shapes are refusals now (see *Breaking*); two things
    would bring them back, neither done.  Its estimate of the continued
    fraction's length is calibrated for shapes `10⁴ … 10¹⁶` only and can be
    15 times too low beyond.
  - `integrate` (symbolic) is still slow on some products of a high power
    and a transcendental factor: the integrand of the moment generating
    function of an F law takes 0.55 s at `d₁ = 801`, 1.8 s at 1201 and 9.7
    s at 1999 (over 20 s from `d₁ = 323` before); `x^(n/2)·e^(-x/2)` times
    a polynomial for small odd `n` (13 to 61) takes 0.5 to 2.1 s (0.9 to
    3.6 s before); `x^k·e^(-x/2)/(1 + x)` for `k ≥ 500` takes 2 to 16 s;
    `∫ x^(321/2)/(1 + 323·x)^162 dx` is found in 49 s, as before (a bound
    there would turn found integrals into refusals).  Closed forms for the
    moments of a truncated gamma law would be the proper fix.
  - `eval_f64` of an expression with an unevaluated definite integral is
    certified to 8 digits, not to the nearest `f64` (see *Changed*).
  - The error bound of `binomial(n, k)` and `beta(a, b)` computed as a
    quotient of three Gamma values is not proved: by the rounding analysis
    the error can reach 2.25 times the bound when every rounding is at its
    worst; none of 153,920 values checked was off by more than 0.5625 units
    of the last digit.
  - An integral whose mass lies in a thin layer at an end of its range is
    refused, not evaluated (the one of *Fixed* has the value
    `6.5973·10⁻²⁵¹`); the refusal is immediate only for a layer about 170
    decades or more deep, a layer 110 to 165 decades deep is refused after
    1.5 to 1.9 s as in 0.60.0, and one 40 to 100 decades deep is evaluated
    in 1.2 to 4.4 s.  The rule that refuses at once rests on an estimate
    tuned to the present limits of the quadrature; it is measured, not
    proved, to refuse nothing that was evaluated before.
  - The incomplete gamma functions of a shape above about `3·10⁹` next to
    the mode are refused at once ("overflows the exponent range"), as in
    0.60.0, although the new route computes them (0.1 to 0.2 s for shapes of
    `2.8·10¹⁰` and `1.9·10¹¹`): the limit was kept so that no call becomes
    slow.  Between 2 and 9 standard deviations above `x` at a shape of
    `2·10⁹` a value still takes 55 to 150 ms.
  - `uppergamma(s, x)` and `expint(n, x)` for `s ≠ 0` at a small argument
    and a high precision are refused: `uppergamma(1/10, 4/3)`, `expint(2,
    4/3)` and `expint(3/2, 4/3)` at 600 digits are `ComputationFailed` after
    0.64 s (only `s = 0` was fixed).
  - `besselj(ν, x)` with `x ≈ 1.2·ν` and `ν` between about 2,000 and 5,000
    is refused from 71 digits on (`besselj(8171/4, 9805/4)`:
    `PrecisionExhausted`).
  - Euler's constant is computed again in every call that needs it: `Ei(1)`,
    `Ei(-1)` and `Ci(1)` take 31 ms at 600 digits and 134 ms at 1,000,
    nearly all of it the constant.
  - A real power costs 53 µs at 150 to 180 bits, so an integrand with two
    powers and an exponential costs 4 s for the quadrature's 30,000
    evaluations; `integrate_numeric` of `cos(s·x)·f(x)` for a density with a
    polynomial tail of order up to 3 (a Student t with `ν ≤ 3`) refuses only
    after 0.8 to 3.7 s.
  - `integrate_numeric_decimal` returns 0.964749425077 for the density of a
    Cauchy law truncated to `[-3.2·10²⁹⁹, 3.08]`, whose integral is 1: it
    steps over the mass near 0 (the documented weakness for a spike far
    narrower than the range).
  - `Ex::nroots` and `Poly::nroots` read a digit count of 0 as 1 (documented
    as clamped; the result is `f64`).
- **Matrices.**
  - `rank`, `rref`, `nullspace`, `columnspace`, `rowspace` and
    `left_nullspace` are still wrong for an entry that is zero and that no
    zero test proves zero: 283 of the 3,000 matrices of the check (678 in
    0.60.0).  In all 283 the entry is one that `Ex::is_zero()` itself leaves
    undecided: one of four identities (`atan(x) + atan(1/x) - pi/2` for `x >
    0`, `gamma(x + 1) - x*gamma(x)`, `asin(x) + acos(x) - pi/2`,
    `besselj(1/2, x) - sqrt(2/(pi*x))*sin(x)`) in 280, a sum of two
    different constant identities (`atan(1/2) + atan(1/3) - pi/4 + erf(1) +
    erfc(1) - 1`) in 3.  These functions cannot refuse; their `Result` forms
    come with the interface package LA1.
  - `is_diagonalizable` answers `Some(false)` for most values of the
    symbols, not for every value: `[[1, x], [0, 1]]` is `Some(false)` and is
    the identity matrix at `x = 0`.  Only `Some(true)` holds for every
    value.
  - `StateSpace::is_controllable` and `is_observable` with symbols answer
    for most values: `A = diag(1, x)`, `B = (1, 1)ᵀ` is `true` and is not
    controllable at `x = 1`; and `false` also means "not proved".
  - `eigenvects`, `diagonalize` and `jordan_form` refuse a matrix whose
    eigenvalues are large radicals and cannot be proved different cheaply,
    or whose zero tests exceed the work budget: 145 answers of `eigenvects`
    and 80 of `diagonalize` that 0.60.0 gave right in the check are
    refusals, and `is_diagonalizable` gives up 5 right `Some(true)`.
  - `eigenvals_with_multiplicity` lists two eigenvalues of different blocks
    separately when they are not proved equal (the list is right as a
    multiset, the multiplicities of the two entries are not proved).
  - In a debug build `eigenvals` can panic on a `debug_assert!` in
    `Ex::discriminant_symbolic` where a determinant with large coefficients
    is refused (a 4×4 matrix of the check); a release build returns the
    refusal.  As in 0.60.0.
  - `matrix_log` and the symbolic matrix power pass an eigenvalue that is
    zero, but not proved zero, to `ln`.
  - One elimination of a matrix whose entries no test decides is slower (165
    ms for a 4×4 matrix of sixteen such entries; see *Changed*).
- **Calculus.**
  - `inverse_mellin_transform` (two arguments) still returns the function of
    the strip right of the pole whatever strip the transform had; use
    `inverse_mellin_transform_in_strip`.  Neither has a rule for
    `Gamma(k*s + c)` with `k ≠ 1` and `c ≠ 0`: the round trip of
    `x*exp(-x^2)` is refused.
  - MathML writes an unevaluated one-sided limit with the ray of approach
    under the limit sign, `x → (-∞, a)`, where LaTeX writes `x → a⁻`.
  - `probably_equal` answers `None` for a symbol declared irrational (no
    value of that kind is proved to be one) and still calls some pairs equal
    that differ on a small part of the domain (10 of 310 at 8 samples, 1 at
    32: `(-1)^v = -1` for a prime `v` fails at 2 only).
  - `check_ode_solution` returns `false` for a correct solution it cannot
    prove (8 of 253 in the check); `false` is "not proved" until the
    function returns three values.
  - Internal variables of the integrator, `solve`, the transforms and the
    Risch code are still created in the user's name space in 60 places
    (`__t0`, `__cse_k`, …).  None of 136 names tried in 68 operations
    changes an answer, which shows only what those operations reach.  The
    parameters `_n`, `_i`, `_j` of solution families and sums are results
    you read and name, by design.
- **Core.**
  - The Gröbner budget is a cost model, about five seconds of work, with no
    way to ask for more: 4 systems of the timing set that 0.60.0 answered
    after 28 to 51 s are refused.  The algorithm is the limit: SymPy
    computes the basis of the cyclic system in six variables in 43 s; this
    library refuses it after 5.4 s and had no answer after 60 s.
  - `polysys::solve_system_ex` can return a list of solutions without the
    check of their number for a system with 513 to 2,048 solutions (read in
    the code; not reproduced with a concrete system), and `groebner::fglm`,
    called directly, allocates its matrices before any budget is asked.
  - One compiled value moved by one unit in the last place without being a
    fix: `expint(0, fibonacci(3/2))/x` at `x = 0.7` was 0.6182478175115288
    (the correctly rounded value) and is 0.6182478175115289.  The compiler
    folds the constant factors of a product into one constant only when its
    plain `f64` pass cannot evaluate them; in 0.60.0 that pass gave NaN for
    `fibonacci(3/2)`, so this product was rounded once; now it is rounded
    twice, like every other compiled product of constants (`expint(0,
    zeta(3))/x` is 0.6 units off, `expint(0, sqrt(2))/x` 1.1, in 0.60.0 and
    now).  The cure is to fold always, which moves the last bit of many
    compiled expressions and needs its own check.
  - `ntheory::mod_pow` (a modulus `≤ 0`, or a negative exponent of a base
    without an inverse), `totient(0)`, `mobius(0)`, `divisors(0)`,
    `divisor_count(0)`, `divisor_sigma(0, k)`, `multiplicity(p, 0)` and
    `is_quad_residue(a, 0)` return a documented stand-in and have no `try_`
    form (package R1).
  - `Poly` keeps a coefficient that is zero but not proved zero:
    `Poly(sin(y*besselj(-1/2, pi/2))*x, x)` has degree 1.
  - `Ex::args()` hands out children of every kind as `Ex` (the conditions of
    a `Piecewise`, the operands of a set, the ray of a one-sided limit):
    `Ex` is the untyped view.
- **Statistics, and the randomized tests of the statistics code.**
  - What became of the three slow inputs listed after 0.60.0 (all slow, none
    wrong).  (1) The moment generating function of `FDistribution(11, d₂)`
    with `d₂ ≈ 2.3·10⁻²⁵³` at `-1/8`, 5.5 s: the integral is now refused in
    0.09 s instead of 1.45 s (see *Fixed*), and the test harness no longer
    asks for it; the library still does not compute its value.  (2)
    `StudentT(ν ≈ 6.6·10²³⁶)` against its double-precision routine, 5.4 s:
    fixed, 0.32 s.  (3) The density checks of a Cauchy law truncated to
    `±3.2·10²⁹⁹`, minutes: fixed (each quantile 12 s → 0.12 s); the input
    takes 2.5 s.  (The entry written after 0.60.0 gave `d₂ ≈ 2.2·10⁻²⁴⁹` and
    `ν ≈ 6.6·10²³⁸`; the numbers here are those of the replayed inputs.)
  - A table from `transformed` of a lattice with unequal masses (`Binomial`,
    `Hypergeometric`) still sums its masses as expressions at every query:
    `√X` for `X ~ Binomial(9000, 1/3)`, one `cdf` and one quantile, 35 s, as
    in 0.60.0.
  - A hypergeometric law beyond the bounds of the exact tails: a tail is a
    sum evaluated in 5 to 50 ms, but each step of a quantile search is one
    such sum, and `quantile_f64(0.3)` took 0.23 s and 0.55 s for the two
    laws measured in the first part of this release.  The second part
    gave the search of such a law a better starting guess and did not
    measure these two again; in its own benchmark four calls on such laws,
    `isf_f64` at `1e-300` and `1e-100`, take 0.4 to 1.2 s.
  - `quantile_f64` of a table returns `Ok(inf)` when the value of the answer
    overflows the doubles (`exp X` of a 100,000-sided die at 0.3), as in
    0.60.0.
  - `fuzz_stats` has five temporary skips (`fuzz/README.md`): three as in
    0.60.0, one narrowed for equal masses and tightened for unequal ones,
    one new, and the check of characteristic functions by quadrature is left
    out for more tails than before (see *Infrastructure*).  Its limit of 2 s
    per input is read from the clock, so a slower machine checks less of an
    input.
  - Slow inputs that remain, as each was last measured, on the code of its
    own fix (there is no measurement on the merged code yet): in a
    fifteen-minute run of `fuzz_stats` on the statistics fixes alone no
    input timed out or crashed, and five took 3.3 to 3.7 s — `Poisson(λ)`
    for `λ` between `1.3·10⁹` and `1.8·10⁹` against its double-precision
    routine; with the incomplete-gamma fix of this release the same inputs
    took 0.81 to 0.90 s.  `ChiSquared(≈ 10⁹)` against its routine took 2.85
    to 2.94 s and was not measured again.  An F law with `d₂` between about
    `10⁻⁴⁰` and `10⁻¹⁶⁵` makes an input of 5 to 20 s where the harness asks
    for the integral.
  - **Characteristic and moment generating functions left as integrals,
    and moments computed by quadrature, take seconds** (two classes of the
    long run; the same times in 0.60.0; not worked on).
    `FDistribution(11/8·e, 31/13).characteristic_function(-1/8)
    .eval_complex64()` is refused (`PrecisionExhausted`) after 2.95 s;
    `Weibull(330, √2/15).mgf(t)` takes 0.97 s; the variance of
    `StudentT(7/2)` truncated to `[-6.1·10⁸⁵, 4.4·10²⁸]` takes 1.4 s;
    `order_statistic(StudentT(2·10¹⁷¹), 4, 4).variance().eval_f64()` is
    refused after 2.8 s.  These calls are slow, and none is known to be
    wrong; the values of the first class were not checked against an
    independent computation.
  - Quantiles of discrete laws, what is left.  A mixture with a large
    hypergeometric component, inside the envelope:
    `1/2·Hypergeometric(90000, 36562, 78750) + 1/2·Poisson(30000)`, up to
    5.1 s per quantile (up to 19 s before).  Beyond the envelope and without
    a bound on the work: `Hypergeometric(10³⁰, 10²⁹, 1000)`, up to 25 s per
    call, and `Geometric(10⁻³²⁰)`, 0.3 to 1.1 s; the values are unchanged,
    and no refusal was added because no bound was found that separates
    them from laws that must be answered.  `1/3·Geometric(1/3) +
    2/3·Geometric(10⁻¹²)`: `quantile_f64` is refused ("precision exhausted")
    wherever the answer lies in the second component's range, before and
    after.  A quantile on integers beyond `2⁵³` is the smallest *double*
    whose tail has crossed the level, which can be one unit in the last
    place above the rounded exact quantile.
  - Negative binomial laws.  `cdf(k)` is a sum of its terms: at `k = 1000`,
    inside the envelope, 10 values of the benchmark take 0.3 to 1.9 s and 4
    calls are refused after 5.6 to 7.2 s (`NegativeBinomial(10¹⁵,
    1/100).cdf(1000)`: "precision exhausted" after 7.2 s, where the value
    underflows); a closed form of the lower tail exists and is not used
    yet.  Quantiles at the level `10⁻³⁰⁰` inside the envelope took 0.31 to
    0.75 s, and beyond it 7 calls did not return in 20 s
    (`NegativeBinomial(21590, 1/10²⁵⁰)`), in the benchmark of the
    incomplete-beta change; they were not measured again with the new
    search of *Fixed*.
  - Order statistics, what is left.  The `OrderStatistic` family returned
    for `Binomial(843, p)` with a 14-digit `p` is slow to ask: a quantile
    takes 0.47 to 8.1 s, and `mean()` and `variance()` do not return in 20
    s (before, the law itself was never built).  With a parameter that is
    not a fraction (`Binomial(30, 1/π)`) the table is still built by
    expanding expressions: 11 to 15 s for five draws, more than 20 s for
    six.  Exact tables with long fractions are right and not fast (see
    *Changed*).  To refuse a moment of an order statistic of a law on
    infinitely many integers takes up to 19 s
    (`order_statistic(NegativeBinomial(36, 1/2), 4, 2).mean().eval_f64()`).
    `cdf` of the `tanh` table of *Fixed* at one of its values is refused
    ("precision exhausted") after 0.25 to 0.3 s, before and after.
  - **A truncated point mass.**  `Geometric(1)` is the constant 1; truncated
    to `[1, 2049]`, which removes nothing, its `mgf` and its `mean` are the
    literal `nan` (in 0.60.0 too; the untruncated law answers).  Found by
    the campaign on this release's code; a switched-off test holds it.
  - **The nightly run of `fuzz_stats`, honestly.**  It was red on three
    runs in a row, each time on an input on which a call is slow, not
    wrong, and as slow in 0.60.0.  The long run that followed saved 61
    inputs; this release fixes the calls behind many of them (*Fixed*) and
    leaves the classes listed above.  How many inputs a run still saves on
    the code of this release is not measured: the two runs of the new
    campaign were made with the new test program on the library as it was
    before the fixes of the second part.  Their numbers, for the default
    draws (inside the envelope): the pass over the 4,509 saved inputs took
    12 min 39 s, with no timeout and one slow input; then 48 processes ran
    for 7 min 34 s (33,069 inputs tried) and saved 31 more, about 4 a
    minute.  The 32 in all: 20 over the time limit of 15 s, 11 slow ones
    and 1 failed check.  By class: 11 negative binomial quantiles at far
    levels, 8 characteristic functions left as integrals, 4 moments by
    quadrature, 2 quantiles of truncated chi-squared laws with `ν` of
    `9·10⁸` and `5.3·10⁹`, 1 hypergeometric quantile, 1 not placed, 4 new
    ones, and the failed check, which is the `Normal(393, ln 2)` integral
    above.  With the wider draws the pass took
    17 min 40 s, which left 2 min 36 s for the 48 processes on a machine
    that was busy with other runs: 8 inputs saved (1 over the limit, 7
    slow, none failed), too short a run to conclude anything.  So the
    envelope alone does not make the nightly job green, and it will fail
    wherever the library certifies wrong digits (the first entry of
    "Numerical evaluation"), which is intended.  The four new slow inputs:
    the moments of `exp(-X)`, `X ~ ChiSquared(33019904)` (not back in 120
    s); the check of `Poisson(4)` at `k = 1024` (3.1 s); rejecting
    `Gamma(4·10¹⁴, 623 + i)` (2.9 s); `Die(100000)` under a cube root (1.9
    s).  The campaign must be run again on this release's code, with 20
    minutes for the processes in each mode, before the job is called green.
- **Questions.**
  - `is_prime()` is `None` for a probable prime above `3.3·10²⁴` (`2^89 -
    1`): the library has no primality proof beyond the range in which its
    test is one.  `is_prime_value()` answers `Some(true)` there on the
    Baillie–PSW test, which is not a proof.  An integer written with more
    than 4,096 bits is not tested by `is_prime()`, and `is_prime()` does not
    evaluate (`factorial(5) + 1` is `None`; `is_prime_value()` decides it).
  - `sqrt(2).query(Props::INTEGER)` is `None`: the value of a constant
    decides its sign, whether it is zero and whether it is real, but not
    whether it is an integer.
  - `is_identity` tries six fixed points; an equation that fails only
    elsewhere (only for `|x| > 10`, say) stays `None`.
  - `NONZERO` is true of `I` (not zero); SymPy's `is_nonzero` means "real
    and not zero" and is false.
- **Printing and parsing.**  `parse("lgamma(x)")`, `parse("psi(x)")` and
  `parse("min(x)")` are errors: the first two are spellings of the
  two-dimensional printer, the third is a `min` of one argument, which the
  parser cannot build.  As in 0.60.0.
- Of the known issues listed for 0.60.0, this release fixes one —
  `diagonalize` no longer returns `NotDiagonalizable` where zero tests of
  symbolic entries were undecided — and replaces the entry on the skips of
  `fuzz_stats` (above).  The others were not worked on.

### Measured

- `tests/v36/` (0.49–0.60.1): 101 files.  nextest 15,342 tests (30 skipped:
  the 11 findings of the review that wait for their interface package, the
  3 tests of the numeric integral that misses a narrow component, the
  truncated point mass and one test of the default Gröbner budget are
  among them), doctests 1,388 — run
  on a 64-core x86-64 machine.  14 ratchet tests.
- Rubi harness: 30,768 verified, 115 real_verified, 0 wrong (unchanged);
  one integral of the suite that used to run into the 10 s limit is now
  returned unevaluated in 0.3 s (the bound of the cyclic rule); self-test
  56,153 / 0 wrong / 64; `--negative-params` 115 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical
  (checked for each lane alone and for the release tree).  MSRV 1.93 passes
  for all four crates.  The API snapshot gained six lines, all additions.
- Golden-output harness (200,000 random expressions × 31 operations)
  against 0.60.0: 496 changed pairs, all of the operation `compile` and all
  from the compiled `fibonacci`/`lucas`: 490 were NaN and are the value
  `eval_f64` gives, 5 were NaN and are `±∞` (an integer `lucas` beyond the
  doubles), and 1 moved by one unit in the last place (*Known issues*).
  Nothing else changed: not one result of the numeric evaluator, the
  matrices, the limits, the queries or the integrator that the corpus
  reaches; the second part of the release changed none of the 6.2 million
  results (the corpus has no statistics operations: those were checked by
  the lanes' own benchmarks, 1,463 to 9,632 calls each, and by the
  statistics oracle, 8,156 cases).
- Randomized tests: the 13 targets for 10–15 minutes each in the plain
  build on the first part's tree, no crash, no timeout, no out-of-memory.
  The statistics target `fuzz_stats` under AddressSanitizer with half of
  CI's time limit, 48 processes: on the first part's tree 61 saved inputs
  in 30 minutes (3 failed checks, 39 timeouts, 19 slow units), which the
  second part was made from; the saved corpus of 4,509 inputs replays in
  459 s where 0.60.0 takes 845 s (inputs above 3 s: 45 → 2).  The state of
  the nightly run after the second part: *Known issues*.
- Issue #8, release build, `eval_decimal` of `π`: the table under *Fixed*.

## [0.60.0] - 2026-11-24

A reorganisation of the source, and seven fixes.  The eight largest source
files, between 8,500 and 15,400 lines each, are split into a parent and
child modules of one topic each.  The code was moved, not edited: every
path, every result and every test name is what it was, and a contributor
who looks for the Riccati solver, the Bessel kernels or the Lambert-W
equations opens a file of that name instead of searching 15,000 lines.  How
a function is written and ordered — its name, the names the parser reads,
its LaTeX, two-dimensional and MathML forms, the leading bytes of its sort
key — is data of its entry in the function table, read by the four
printers, the parser and the sort key, which each had an arm per function:
adding a function no longer means finding its name in six files.  The
helpers of the Laplace, Z, Fourier and Mellin transforms have one home, and
the set deciders answer in the three-valued `Truth` inside the crate.
For a user, the most serious first: `eval_decimal` and `eval_f64` printed
wrong trailing digits next to a zero of a Bessel or Airy function, of `Ci`,
`Chi` or `li`, or of an orthogonal polynomial evaluated by its recurrence,
at an exactly representable argument, and now print digits covered by an
absolute bound (no value became a refusal); a set of real numbers — an
interval, ℝ — no longer contains, absorbs or removes an element that is not
proved real (`{I} \ ℝ` was `EmptySet`, `{I} ∪ ℝ` simplified to `(-oo, oo)`,
`|t| + i > 0` had the solution set `(-I, oo) ∪ (-oo, I)`), and `is_subset`
no longer calls a set with non-real members a subset of the reals;
`eigenvals` and what is built on it return the whole spectrum or an error,
never a shorter list, and `StateSpace::is_stable` and `is_routh_stable`
decide from proved signs; the Laplace, Fourier and Mellin transforms were
wrong for an expression in which the transform variable also occurs bound
(the index of a `Sum`, the variable of an `Integral` or a `Limit` inside it)
and are right or refused; a limit through a constant that stands at a pole
of its function (`x²·E1(0)`) was `0` and is refused; and the series that
failed the nightly fuzzing by its running time takes a millisecond.

### Breaking (behaviour)

- **A variable bound inside an expression is not the transform variable.**
  The Laplace, Fourier and Mellin transforms and the inverse Fourier
  transform returned wrong results for an expression in which the transform
  variable also occurs bound — as the index of a `Sum` or `Product`, the
  variable of a definite `Integral` or of a `Limit`.  Their passes that
  rewrite the function being transformed (`Piecewise` into Heaviside steps,
  which agrees almost everywhere but not at the breakpoints a bound index
  runs through; steps read on the positive axis, where the Laplace and
  Mellin integrals live) walked into such binders, and the Fourier and
  Mellin transforms counted a bound occurrence as dependence on the
  variable.  Old → new, each checked against mpmath's `quad` of the
  defining integral at 20 and 40 digits (the constants from their
  definitions, `H(0) = 1/2`):
  `laplace(Sum(Piecewise(1 if t < 2, 0 if True), t, 1, 3)*exp(-2*t), t, s)`
  was `3/(2*(s + 2))` and is `Sum(…)/(s + 2)` (the sum is 1);
  `laplace(Sum(Heaviside(t + 1), t, -3, 3)*sin(3*t), t, s)` was `21/(s^2 +
  9)` and is `3*Sum(…)/(s^2 + 9)` (the sum is 9/2);
  `laplace(Integral(Heaviside(t + 1), t, -3, 3)*t^2, t, s)` was `12*s^(-3)`
  and is `2*s^(-3)*Integral(…)` (the integral is 4);
  `laplace(exp(-Sum(Heaviside(-t - 1), t, -3, 3)*t), t, s)` was `1/s` and is
  `1/(s + Sum(…))` (the sum is 5/2); `laplace(Product(Heaviside(t + 3) + 1,
  t, -3, 0)*Heaviside(t - 1), t, s)` was `16*exp(-s)/s` and is
  `exp(-s)*Product(…)/s` (the product is 12); `laplace(Limit(Heaviside(t +
  1), t, -2)*exp(-t) + t, t, s)` was `s^(-2) + Limit(1, t, -2)/(s + 1)` and
  keeps `Limit(Heaviside(t + 1), t, -2)` (which is 0);
  `fourier_transform(Sum(Piecewise(1 if x < 2, 0 if True), x, 1,
  3)*exp(-x^2), x, w)` was `3/2*sqrt(pi)*exp(-1/4*w^2)` and is
  `sqrt(pi)*exp(-1/4*w^2)`, and its inverse transform likewise
  (`3*exp(-1/4*x^2)/(4*sqrt(pi))` → `exp(-1/4*x^2)/(2*sqrt(pi))`);
  `fourier_transform(Sum(Piecewise(x if x <= 2, 0 if True), x, 1, 3)/(x^2 +
  1), x, w)` was `2*exp(-abs(w))*pi` and is `3*exp(-abs(w))*pi`;
  `mellin_transform(Sum(Heaviside(x + 1), x, -3, 3)*exp(-x), x, s)` was
  `7*Gamma(s)` and is `9/2*Gamma(s)`; `mellin_transform(Sum(Piecewise(1 if x
  < 2, 0 if True), x, 1, 3)/(1 + x), x, s)` was `3*pi/(2*sin(s*pi))` and is
  `pi/sin(s*pi)`; `mellin_transform(Product(Heaviside(x + 3) + 1, x, -3,
  0)*Heaviside(1 - x)*x, x, s)` was `16/(s + 1)` and is `12/(s + 1)`.  Three
  wrong results became refusals: `mellin_transform(sin(x)/x +
  Sum(Heaviside(-x - 1), x, -3, 3), x, s)` returned the transform of
  `sin(x)/x` alone (the constant 5/2 has no Mellin transform);
  `fourier_transform(Integral(Heaviside(x + 1), x, -3, 3), x, w)` was
  `-6*exp(w*I)*I/w` (the constant 4 was taken for a function with compact
  support; the transform is `8π·δ(w)`), and the same constant times
  `Heaviside(x + 1) - Heaviside(x - 1)` was `-6*exp(w*I)*I/w +
  6*exp(-w*I)*I/w` (10.0977 at `w = 1`; it is `8 sin(w)/w`, 6.7318) — the
  Fourier transform returns no result that holds an unevaluated integral
  (*Known issues*).  The Z transform and the inverse Laplace and Z
  transforms were right, and a binder of another variable is unaffected
  (`Sum(exp(-k*t), k, 1, 3)` transforms term by term as before).  The text
  of the refusal changed for constants with a bound variable that the
  Fourier and Mellin transforms still refuse ("no transform rule applies to
  …" became "result would require a distribution that cannot be represented
  (e.g. δ′)" or "result still depends on the variable").  Differential run
  (6,527 generated inputs through the eight transforms, 0.59 against this
  tree): the 4,447 inputs without a bound occurrence of the variable are
  identical; of the 2,080 with one, 527 differ — 72 wrong results are
  right, 2 are refused although the same input without the binder is
  answered (*Known issues*), 4 answers that had dropped a term are refused
  as the input without the binder is, 28 refusals are answered (see
  *Fixed*) and 421 refusals have another text.
- **A function at a pole place is no factor of a limit.**  A constant that
  is a function of the table standing where its `Poles` facet has a pole,
  and that the constructors leave unevaluated — `E1(0)`, `expint(1/2, 0)`,
  `uppergamma(0, 0)`, `uppergamma(−1/2, 0)`, `lowergamma(−1/2, 0)`,
  `polylog(0, 1)` before `eval`, `B(π, −1)`, or with a parameter
  `besselk(y, 0)`, `besselj(y, 0)`, `expint(y, 0)`, `B(0, y)` — has no
  value, and an expression that holds one has no limit.  Up to 0.59 a
  factor tending to 0 annihilated it (`0·c = 0`) before any rule looked at
  it: `limit(x²·E1(0), x, 0)` was `0` from every side,
  `limit(sin(x)·uppergamma(0, 0) + 1, x, 0)` was `1`, `limit(E1(0)/x, x,
  ∞)` was `0`, `limit(x + E1(0), x, ∞)` was `∞`; all are refused ("a part
  of the expression has no value at any point").  The values the
  constructors fold at such a place are unchanged (`expint(2, 0) = 1`,
  `uppergamma(1/2, 0) = √π`, `besselj(1, 0) = 0`), as are the signed
  infinities they fold (`x²·besselk(0, 0)` is `∞`, `x²·Ei(0)` is `−∞`, as
  `x²·∞` is), and a numeric `B(a, b)` whose pole cancels in
  `Γ(a)·Γ(b)/Γ(a + b)` (`B(−3, 1) = −1/3`).  A limit whose generic value was right keeps it with the exact
  condition where a parameter puts a function at such a place: `limit((y −
  x)/E1(y), x, 0)` is `Piecewise((y/E1(y), y ≠ 0))`.
- **The same where a step function reaches the pole place.**
  `limit(x²·E1(Heaviside(x − 1)), x, 0)`, `limit(x²·uppergamma(0, floor(x +
  1/2)), x, 0)`, `limit(x²·E1(KroneckerDelta(x, 0)), x, 0)` and
  `limit(x²·E1(DiracDelta(x + 1)), x, 0)` were `0`,
  `limit(sin(x)·lowergamma(−1/2, Max(x − 1, 0)) + 1, x, 0)` was `1`, and
  `limit(x²·E1(KroneckerDelta(x + 1, −1)), x, 0, '+')` was `0` although the
  two-sided limit was refused since 0.59: the step is constant near the
  point, at the value where the function has its pole.  All are refused.
  Hunt (6,193 limits: constants at pole places, and 32 step functions
  inside 55 functions with a pole at the step's value; mpmath at 40 digits
  at four distances from the point): 761 had a finite answer where the
  expression has no finite value at any nearby point; none has now, and no
  right answer became a refusal.  In the golden corpus 147 results change,
  all through these two rules: 119 "values" of expressions that hold a
  function at a pole place are refused (118 limits, and the series of
  `log(uppergamma(0, betainc_regularized(2, 0, x, x)), 3)`, which was
  `ln(uppergamma(0, 0))/ln 3`); 11 limits that were right on part of the
  parameter range only are refused (`(y − x) + uppergamma(y, erf(0))` was
  `y + Γ(y)`, which holds for `re y > 0`); 11 limits at infinity that were
  `∞` next to such a constant are refused (`E1(0) + x`, which is `∞` in the
  extended-real reading: see *Known issues*); 5 keep their value with the
  exact condition attached; and one wrong value is unchanged but for an
  attached condition (*Known issues*).
- **`SetEx::is_subset` and `is_superset` against the real line.**  A set
  was a subset of ℝ, or of any set that evaluates to the whole line,
  whatever it held: the evaluator did not tell ℝ from the universal set,
  and "everything is a subset of the universal set" was applied to ℝ.  The
  members must now be proved real.  `{I}.is_subset(reals)`, `{1,
  I}.is_subset(reals)`, `{sqrt(-2), 3}.is_subset(reals)`, the solution set
  `{2nπi : n ∈ ℤ}` of `exp(x) − 1` and `UniversalSet.is_subset(reals)` were
  `Some(true)` and are `Some(false)`; `{x}.is_subset(reals)` for a symbol
  `x` without assumptions was `Some(true)` and is `None`; the same holds
  with `reals ∪ {5}` on the right.  Unchanged, `Some(true)`: `{r}` for a
  real symbol `r`, `{2kπ}`, `{k²}`, `(0, oo)`, `[x, x + 1]` and `∅` in the
  reals, every set in `UniversalSet`, and `ConditionSet(x, x > 1)` in the
  reals for a plain `x` (the order relation forces a real `x`).
  Differential run of this change alone, before the set fixes below (6,600
  generated set, formula and solver cases, 237,988 lines of output): 130
  lines differ, all subset verdicts — 42 from true to false (the subset
  holds `I`, `1 + I`, `acos(2)`, `zoo`, `−oo`, or is the universal set) and
  88 from true to undecided (members not known real).
- **A set of real numbers contains, absorbs and removes only what is proved
  real.**  An interval, the real line `ℝ = (−∞, ∞)` and every set in normal
  form hold real numbers only, and the set evaluator now asks for the proof
  (`transforms/sets.rs`, "Real members"): an element proved real is compared
  with the ends; one that is certainly not real (`i`, `acos 2`, `p·i` for a
  positive `p`, `±∞`, `zoo`) is not a member; for one not known to be real
  (a symbol without assumptions, `√a`, `nan`) the membership is undecided
  and the expression stays.  Changed outputs, old → new.  Differences: `{i}
  \ ℝ` was `EmptySet` and is `{I}`; `{1, i, x} \ ℝ` is `{I} ∪ ({x} \ (-oo,
  oo))`; `{x} \ ℝ` for a plain `x` and `{2nπi} \ ℝ` stay (all were
  `EmptySet`); SymPy 1.14: `{I}`, `Union(Complement({x}, Reals), {I})`.
  Unions: `({i} ∪ ℝ).simplify()` was `(-oo, oo)` and is `(-oo, oo) ∪ {I}`;
  likewise `{x} ∪ ℝ`, `{2nπi} ∪ ℝ`, `{zoo} ∪ ℝ`; `inf`, `sup` and `measure`
  of a set with a member off the line are `None` (were `-oo`, `oo`, `oo`),
  and `contains(i)` of such a union is `Some(true)` (was `None`); `{i} △ ℝ`
  is `(-oo, oo) ∪ {I}` (was `(-oo, oo) \ {I}`).  Intersections: `{i} ∩ ((−∞,
  0] ∪ (0, ∞))` was `{I}` and is `EmptySet`; `ℝ ∩ {x | x = cos x}` keeps its
  `ℝ` for a plain `x`; `{i} ∩ [0, 1]`, `{i} \ [0, 1]`, `[0, 1] \ {i}` are
  `EmptySet`, `{I}`, `[0, 1]` (were left unevaluated).  Complements:
  `absolute_complement` is taken in ℝ: `{i}ᶜ` is `(-oo, oo)` and `({i}ᶜ)ᶜ`
  is `EmptySet` (was `{I}`); `({x}ᶜ)ᶜ` is `(-oo, oo) ∩ {x}` for a plain `x`
  (was `{x}`); `(Aᶜ)ᶜ = A` for sets of real numbers as before.  Membership:
  `[i, i + 1].contains(i + 1/2)` was `Some(true)` and is `Some(false)`; `{1,
  2}.contains(i)`, `[x, x + 1].contains(i)` and `{i} ⊆ [0, 1]` are
  `Some(false)` (were `None`); `ℝ.contains(r + π)` is `Some(true)` for a
  real `r` (was `None`).  Constants: a constant is a point of the line only
  when it is proved real (the assumptions, or a certified imaginary part):
  `1 + i·(sin²1 + cos²1 − 1 + e⁻⁵⁰⁰⁰)`, whose imaginary part reads as 0 at
  every precision reached, was the point `1` of `[0, 2]` and is undecided.
- **`UniversalSet` is not the real line.**  The evaluator gave the two one
  value.  `UniversalSet \ {0}` was `(-oo, 0) ∪ (0, oo)` and stays
  `UniversalSet \ {0}` (it holds `i`); `UniversalSet \ ℝ` was `EmptySet`;
  `inf`, `sup`, `measure`, `closure`, `interior`, `boundary`, `as_intervals`
  of `UniversalSet` are `None` (were those of ℝ).  Exact: `U \ U = ∅`, `A \
  U = ∅`, `U \ (U \ A) = A`, `A ∩ (U \ X) = A \ X`, `A \ (U \ X) = A ∩ X`.
  The declared domain of a nonzero symbol that is not declared real is
  `UniversalSet \ {0}`: `(z² + a).solve_as_set(z)` was `{√(−a), −√(−a)} ∩
  ((−∞, 0) ∪ (0, ∞))` — real roots only — and is `{sqrt(-a), -sqrt(-a)} \
  {0}`.
- **An order relation with a side that is not real holds nowhere.**  `(|t| +
  i).try_solve_gt(t)` was `(-I, oo) ∪ (-oo, I)` and is `EmptySet` (so are
  `<`, `≥`, `≤`, and `|t| + acos 2 > 0`): the shortcut `c·|a·t + b| + d rel
  0 ⇔ |a·t + b| rel k` took `k = −d/c` for a real bound.  Through
  `reduce_inequalities` / `solve_for`: `|t| > i` was `(I, oo) ∪ (-oo, -I)`,
  `t + i > i` was `(0, oo)`, `t + i > 2t + i` was `(-oo, 0)` — all
  `EmptySet` — and `i·t > i·t − 1` was `UniversalSet` and is `{0}`; `(t + i
  > i).satisfiable()` was `Some(true)`.  SymPy 1.14 raises "Invalid
  comparison of non-real".  A bound not known to be real is refused: `(|t| −
  √a).try_solve_lt(t)` for a plain `a` was `(-sqrt(a), sqrt(a))` and is an
  error (`solve_lt` returns the `ConditionSet`), as `t − √a > 0` always was;
  `|t| − x < 0` is still `(-x, x)` (a plain parameter is read as real).
- **A list of eigenvalues is complete or the call is an error.**
  `Matrix::eigenvals`, `eigenvals_with_multiplicity` and `eigenvects`
  returned the eigenvalues they had found when a factor of the
  characteristic polynomial had no roots in closed form, with a log line: a
  6×6 matrix with the characteristic polynomial `(λ − 1)·(λ⁵ − a·λ − 1)` had
  the eigenvalues `[1]` and one eigenvector, `diagonalize` called it
  `NotDiagonalizable` ("insufficient eigenvectors found") and
  `StateSpace::poles` listed one pole for six states.  The multiplicities
  now sum to the size of the matrix or the result is
  `Err(ComputationFailed)`, whose message names the eigenvalues that were
  found ("found 1 of its 6 roots (1), the other 5 are not known");
  `diagonalize`, `jordan_form`, `matrix_exp`, the matrix functions,
  `singular_values` and `condition_number` report that error,
  `is_diagonalizable` is `None`, and `StateSpace::poles` is empty
  (`try_poles` gives the reason).  A matrix of rational numbers always has
  its whole spectrum: an irreducible factor of any degree has the exact
  roots `RootOf(factor, k)`.
- **`StateSpace::is_stable` and `is_routh_stable` answer from proved
  signs.**  `is_stable` compared the `f64` value of each pole with `0.0`; a
  pole below the range of `f64` rounds to `−0.0`, and `−0.0 >= 0.0`: `A =
  [[−e^(−1000)]]` and the pair `−e^(−1000) ± i` were `Some(false)` and are
  `Some(true)`.  The sign of the real part of a pole is now the one the
  certified queries prove (`Some(true)` needs every pole found and proved in
  the open left half-plane, `Some(false)` one pole proved on the axis — an
  exact zero, not a tolerance — or to its right); a pole with symbols is
  decided by the assumption system (`[[−1 + i·k]]`, `k > 0`: `None` →
  `Some(true)`).  `is_routh_stable` read a coefficient or table entry that
  was not positive and not zero as negative, also when it was not real: `i·s
  + 1 − i` (root `1 + i`) was `Some(true)`, `s + 1 + i` (root `−1 − i`)
  `Some(false)`, `i·s² + 2i·s + i − 100` (a root with real part `+6.07`)
  `Some(true)`; they are `Some(false)`, `Some(true)`, `Some(false)`.  It now
  needs every coefficient proved real and the leading one of proved sign; a
  polynomial with constant coefficients that are not all real is decided
  through `p·p̄`, any polynomial by the sum of its roots where that proves a
  root with a real part `≥ 0`, and the answer is `None` otherwise — a
  refusal where 0.59 answered, because a symbol without assumptions may be
  complex (`s³ + s² − s + K` with a plain `K`: `Some(false)` → `None`;
  declare `K` real).
- **Trailing digits next to a zero of a real special function.**
  `eval_decimal` and `eval_f64` of `besselj`, `bessely`, `Ci`, `Chi`, the
  Airy functions, `li`, `besseli` of a negative non-integer order and the
  orthogonal polynomials of a large integer degree, at an exactly
  representable argument next to a zero of the function, print other
  trailing digits than 0.59 did — the right ones (the list is under
  *Fixed*): `besselj(0, 164953124686495525949401102535850027511/2^121)` at
  16 digits was `1.072899793541053e-38` and is `1.072899793541027e-38`.  No
  value became a refusal, and the 5,280 values of the same routes compared
  away from zeros are byte-identical.

### Added

- `StateSpace::try_poles`: the poles, or the error that says why they are
  not all known (as `TransferFunction::try_poles`).

### Fixed

- **A `RootOf` in the transform variable is a constant of the Fourier and
  Mellin transforms.**  `fourier_transform(RootOf(x^5 - x + 1, 0)*exp(-x^2),
  x, w)` was refused ("no transform rule applies"); it is
  `sqrt(pi)*exp(-1/4*w^2)*RootOf(x^5 - x + 1, 0)`.  Likewise
  `mellin_transform(RootOf(x^3 + x + 1, 0)*exp(-x^2), x, s)`
  (`1/2*Gamma(1/2*s)` times the root, for `re(s) > 0`),
  `inverse_mellin_transform(RootOf(s^5 - s + 1, 0)*gamma(s), s, x)`
  (`exp(-x)` times the root) and `inverse_fourier_transform(RootOf(w^3 + w +
  1, 0)/(w^2 + 1), w, x)` (`1/2*exp(-abs(x))` times the root).  The Laplace
  transform already answered these; it now also goes on where a bound step
  had made it give up: `laplace((1 - cos(t/2))/t*Sum(Heaviside(t + 1), t,
  -3, 3), t, s)` came back unevaluated and is `1/2*ln(1/4*s^(-2) + 1)` times
  the sum.
- **`series(atanh(π^x + x^(3/2)), x, 1, 4)`** (the input `c9feedf1241f` of
  the nightly fuzzing, listed as open under 0.59) takes 1 ms instead of
  1.8 s (0.5 s instead of 57 s as CI builds the fuzz target, with
  AddressSanitizer).  Two causes.  The argument lies on the cut of `atanh`,
  and a power with a constant base (`π^(x + 1)`) was not shown real near
  the point, so the expansion was repeated with 12 and with 28 terms: a
  constant is now its own limit.  And every zero test of a coefficient
  evaluated the whole coefficient again at 30 digits, although it is built
  from coefficients tested before (713 tests on constants of up to 5,200
  distinct nodes): the test now first encloses the constant by interval
  arithmetic on the certified enclosures of its parts, kept per node, and
  evaluates as before only where the enclosure contains 0.  The same series
  to order 12 or 20, refused up to 0.59 after 4.2 s and 5.4 s (the tests
  used up the evaluation budget), is expanded in 14 ms and 80 ms;
  `series(ln(2^x + x^π − 5)·atanh(π^x + x^(3/2)), x, 1, 6)`, refused after
  4.3 s, is expanded in 3 ms; `limit(Chi(acsch(π − x)), x, ∞)`, refused by
  that budget, is refused in 0.08 s instead of 0.45 s.  The limit and
  series operations of the golden corpus take 20 % less CPU time (46.9 s →
  37.7 s for 8,000 cases), and 7 of their 35 harness timeouts finish.
- **Digits next to a zero of a real special function are certified by an
  absolute bound.**  `besselj`, `bessely`, `Ci`, `Chi`, `airyai`, `airybi`,
  `airyaiprime`, `airybiprime`, `li`, `besseli` of a negative non-integer
  order and the orthogonal polynomials of a large integer degree compute
  their value as a sum that cancels — an alternating series, `cos ω·P − sin
  ω·Q`, `γ + ln x + Σ`, the end of a three-term recurrence — to an absolute
  accuracy of about `2^(−prec − 40)`, and the bound was two ulps of the
  *result*.  At an exactly representable argument (a dyadic rational, so
  that the argument brings no error of its own) next to a zero the result is
  small, and its trailing digits were printed without being covered, by
  `eval_decimal` and by `eval_f64`.  Old → new: `besselj(0,
  28117251920540589153062978256639537926577956413888/2^163)` at 30 digits
  `6.49874092411216031186725338065e-51` → `…338325e-51`; next to the 20th
  zero (the Hankel expansion), `besselj(0,
  164953124686495525949401102535850027511/2^121)` at 16 digits
  `1.072899793541053e-38` → `1.072899793541027e-38` (`eval_f64` likewise);
  `bessely(0, 83581708755083798884794722849114268496462373033861/2^166)` at
  30 digits `-2.31612143674128605044602699707e-51` → `…044115419236e-51`;
  `bessely(1/2, x)` (= `−J_(−1/2)`) next to `3π/2` `…130537e-51` →
  `…130886e-51`; `Ci(150343892697503437547800758175296216755/2^120)` (the
  zero at 113.9, asymptotic expansion) at 16 digits `-8.880722468532212e-40`
  → `-8.880722468443551e-40`; `Ci(x)` and `Ci(−x)` next to 0.6165 at 30
  digits from the 25th digit;
  `Chi(178247584439155322669533330017089363757/2^128)` at 16 digits
  `-1.464288802275449e-39` → `-1.464288802275443e-39` (and `Chi(−x)`);
  `airyai(-27337182469139736116683211541402392898793557384887/2^163)` at 30
  digits `-1.98879268556479007370830765028e-50` →
  `-1.9887926855647900737080324357e-50`;
  `airybi(-137865860165465727328921580036660048953/2^121)` (the 80th zero)
  at 16 digits `1.269913975064016e-37` → `1.269913975063954e-37`;
  `airyaiprime`, `airybiprime` next to their first zeros at 30 digits from
  the 21st and 23rd digit;
  `li(33938856210460179588780149376788169124828439945919/2^164)` at 30
  digits `…490625093e-50` → `…490625023e-50`; `besseli(-3/2,
  28053316752121428210351574332014715515080983425197/2^164)` `…559942e-50` →
  `…559945e-50`; `legendre(100,
  17798794606925014998078840683233776870609402119942521049963006112341786/2^235)`
  at 50 digits `4.6124217044228027324163396646113…e-71` →
  `4.6124217044228027324163396714093…e-71`, and likewise `chebyshev_t`,
  `chebyshev_u`, `hermite`, `laguerre`, `gegenbauer`, `assoc_laguerre`,
  `assoc_legendre` of degree 40 and more at such an argument (below that
  `eval` folds a polynomial of a rational exactly).  The routes now state
  the absolute error of what they summed — the sizes of the terms
  (`wp::Summed`), the envelope of a recurrence (`wp::Recurred`), charged to
  the working precision they were called with (`Wp::charge`, `Wp::carry`;
  `transforms/evalf/wp.rs`, "A route's own error") —
  `sensitivity::special_error` adds it to the node's bound
  (`cspecial::bound` on the cut), and the adaptive loop raises the precision
  until the requested digits are certified, or refuses.  No zero is
  detected.  Measured on 28,539 arguments next to zeros (dyadic and decimal,
  16/30/50 digits and `eval_f64`, against mpmath at two precisions):
  56/554/550/56 wrong before, 0 after; refusals unchanged (175/160/231, and
  the complex values in `eval_f64`).  Away from zeros nothing changes: 5,280
  values of the same routes are byte-identical, at +0.45 % CPU on that batch
  (one exponent read per term); the golden corpus is unchanged (empty diff)
  and its CPU time within noise (+0.02 %).
- **`{i}.difference(reals)`, `({i} ∪ reals).simplify()`, `(|t| +
  i).try_solve_gt(t)`** (the three results under *Breaking*), with their
  neighbours: the set evaluator took every operand next to "the whole line"
  for a set of real numbers, and read realness off a comparison or a
  16-digit value.  A differential probe of 13,400 generated cases (set
  algebra over real, non-real, non-finite and unassumed members; the
  solvers; inequalities with sides that are not real) against a membership
  oracle by definition (mpmath, 110 digits, real and non-real test points):
  118,453 lines differ from the tree before this fix; with the same input,
  50,921 were wrong and are right or refused, 11,439 were refused and are
  right, 4,725 are right in another form, 2,816 are right answers now left
  unevaluated or refused (members real but not proved real, such as `x·conj
  x`), and none is refuted.  The golden harness (6.2 million pairs) is
  unchanged.
- **`eigenvals` of a matrix whose characteristic polynomial has a factor
  that is not solved, and stability read from `f64` values** (the results
  under *Breaking*).  The two helpers behind `eigenvals` called
  `solve_or_empty`, which turns every refusal into `[]`, and the roots of a
  factor that was not solved were dropped behind a log line.  The
  eigenvalues now travel inside the crate as a `Spectrum` — `Complete` when
  the multiplicities sum to the size of the matrix, `Partial { found,
  missing }` otherwise — which has no `len` and no iterator: a consumer
  takes all of them or the error, or says why a part is enough
  (`StateSpace::is_stable`: one pole proved in the closed right half-plane
  decides "not stable"; "stable" needs them all).  An irreducible factor
  over ℚ whose solve fails, or returns a number of roots other than its
  degree, gets its exact roots anyway (`−b/a`, the quadratic formula,
  `RootOf(factor, k)` from degree 3 on).  Hunt of the spectra (1,564
  matrices up to 8×8: companion blocks of degrees 1–7 with rational,
  parametric, algebraic and transcendental coefficients, repeated and
  squared factors, as blocks and conjugated into one block; oracle: SymPy's
  exact characteristic polynomial and its factors, their roots at 50
  digits): 0.59 returned a short list for 123 of them, 0.60 for none; the
  1,171 complete spectra agree with the oracle in count, multiplicities and
  values.  Hunt of the verdicts (957 systems of 1–7 states: poles at ±
  values down to `e^(−1000)`, at exact zeros, pairs on and next to the axis,
  integer companions, a parameter `k > 0`; oracle: mpmath eigenvalues at 650
  and 1,300 digits): 0.59 gave 30 verdicts against the oracle and decided
  837, 0.60 gives none against it and decides 912 (43 of the 45 left open
  depend on `k`).

### Changed

- **The eight largest source files are split into a parent and child
  modules.**  `transforms/integrate.rs` (15,385 lines), `evalf.rs`,
  `solve.rs`, `eval.rs`, `calculus/definite.rs`, `ode.rs`, `base/canon.rs`
  and `domains/matrix.rs` (88,769 lines together) are now eight parents
  (32,036 lines) and 66 new child modules in `transforms/integrate/`,
  `transforms/evalf/`, `transforms/solve/`, `transforms/eval/`,
  `calculus/definite/`, `calculus/ode/`, `base/canon/` and
  `domains/matrix/` (one family of rules, one equation class or one kernel
  family per file; CONTRIBUTING.md, "The split files", lists them).  The
  largest file of `src/` is now `domains/ntheory.rs` with 7,136 lines.  No
  public path, no behaviour and no test name changed: a child starts with
  `use super::*;`, its parent imports it with a glob, and the inline test
  modules stayed in the parents.  The proof: a comparison of every
  top-level item before and after — 1,801 items, 1,366 of them in a new
  file, each present once and textually equal but for the visibility
  `pub(super)` added to 555 items and fields that a parent or a sibling
  names, and for rustfmt's re-wrapping of those lines; the 36 child
  modules that existed are byte-identical; `cargo nextest list` names the
  same 15,099 tests before and after; the golden-output harness shows no
  changed pair of 6.2 million; the Rubi harness, the byte-identity check
  and the doctests give the results of 0.59.  Cost: CPU time of the golden
  run +0.2 %, of the test suite +0.3 %, of the Rubi check −1.1 %; a clean
  release build takes 62.7 s as before.
- **Ratchet tables moved with the code.**  The per-file allowlists of the
  ratchets `test_float_casts`, `test_float_evidence`, `test_truth_values`,
  `test_special_atoms` and `test_alloc_bounds` (`tests/unit/`) have rows
  for the child modules; the sum over a parent and its children is the old
  row in every column.  `test_layering` counts distinct upward targets per
  file, so its list grows from 29 to 41 files and its total from 85 to 94
  while no module gained a dependency (the union over a parent and its
  children is the old set).  `test_homogeneous_tuples` reads `pub` and
  `pub(crate)` as the public surface; `pub(super)`, which reaches one
  module tree, is no longer counted.  `THIRD-PARTY-NOTICES.md` names the
  child files (16 rows).
- **The printers, the parser and the sort key read the function table.**
  Internal, no output changed.  `output/display.rs`, `output/latex.rs`,
  `output/pretty.rs`, `output/mathml.rs` and `base/sort_key.rs` each have
  one `match` arm for every function node (`func_nodes!() =>`, a pattern
  kept next to `ExprNode::func_head` in `base/func.rs`; the matches stay
  exhaustive) where they had one arm per function — 45 in `display.rs`, 45
  and a list of 12 heads in `latex.rs`, 36 in `pretty.rs`, 45 and two lists
  in `mathml.rs`, 45 in `sort_key.rs` — and `output/parse.rs` looks a call
  name up with `Func::parsed` and builds it with `Arena::func` where
  `call_1`/`call_2` had 42 arms; its list of 94 known names keeps the 36
  that are not functions of the table (`sqrt`, `cot`, `Integral`, …).  The
  table gains two facets, `pretty` (the layout of the two-dimensional
  printer: a function without an arm used to fall to a wildcard arm) and
  `mathml` (the MathML head: `arcsin`, `sgn`, `Γ`), and the predicate
  `Func::bare_argument` (the functions `parse_implicit` applies without
  parentheses, a list of 31 names before).  The sort-key bytes are the
  `sort` facet, unchanged; the constants `FN_SIN` … `FN_KRONECKER_DELTA`,
  `RANK_MIN` and `RANK_MAX` of `sort_key.rs` are gone.  New ratchet
  `tests/unit/test_func_names.rs`: the string literals of those six files
  that spell a function of the table (its name, its name in lower case, a
  parse name) are counted against an allowlist — 14 remain (Greek letters
  of symbol names, Euler's `γ`, and `log(x, b)`, a quotient), down from
  274.  Proved by an empty golden diff, byte-identical sort keys, and a
  probe that prints every form of every function and every parse of every
  name on the old and the new tree (8,241 expressions; identical output).
  A function node costs 2 ns more to key (11 → 13 ns) and up to 5 % more
  to print (a second dispatch; the differences between two builds of the
  same code are of that size); parsing is as fast as before.
- **One home for the helpers of the integral transforms.**  The helpers
  the Laplace, Z, Fourier and Mellin transforms each had a copy of — the
  dependence test, `linear_in` (`a·v + b`, four copies), `split_independent`
  / `split_factors`, `extract_linear_coeff`, `require_symbol`, `param_sign`,
  `need_sign`, `fail` — live in `calculus/transform_util.rs`, with one
  reading of "depends on the variable" (free occurrences) and a walk that
  does not enter the scope of a binder of the variable; the four modules
  lost 575 lines, and `linear_in` no longer recurses.  The last test of
  `tests/v36/v36_s17a_transforms.rs` keeps the four modules from growing a
  private copy of a shared helper, or a structural dependence test, again.
- **Set verdicts are `Truth` inside the crate.**  The deciders of
  `transforms/sets.rs` (membership, emptiness, fullness, subset,
  disjointness, open/closed, image-set membership and realness — 16
  functions), the integer-domain test of `transforms/logic.rs` and their
  callers in `inequalities.rs` and `solve/context.rs` return and combine
  `Truth` instead of `Option<bool>`; the two local Kleene helpers
  `and3`/`or3` are gone (`Truth::and`/`or`/`all`/`any`), three `match`es
  name their undecided arm, and `inequalities::sign_of` returns a
  `SignSet`.  The public queries (`SetEx::contains`, `is_subset`,
  `is_disjoint`, `is_empty`, `is_open`, `is_closed`) keep `Option<bool>` and
  convert once with `Truth::to_option`.  The translation alone changes no
  output (golden harness: no changed pair; the differential run of 6,600
  set, formula and solver cases is identical before the subset fix).  The
  truth-value ratchet loses these four files, and with the three transform
  modules that shared a sign helper its totals go from 257 to 234
  comparisons with `Some(bool)`, from 50 to 31 internal functions that
  return `Option<bool>` and from 26 to 23 sign encodings.
- Internal: `calculus_util::enclosure` (certified complex rectangles of
  constants: outward-rounded `f64` interval arithmetic for sums, products,
  integer powers and rationals, one `evalf` at 20 digits for any other
  node; a thread-local memo keyed by arena serial and node), asked by
  `hidden_zero` before its ladder.  `limit::holds_valueless_part` takes the
  variable and covers constants at pole places (`constant_at_pole`); Gruntz
  asks it at its entries (`refuse_valueless`) and after resolving steps
  (`rewrite_tractable`: the guard 0.59 had for `KroneckerDelta`, for every
  step).
- Tests: `tests/v36/v36_s17a_transforms.rs` (13 tests), five tests in
  `tests/v36/v36_s15r2_limits.rs` (the series and the limits at pole
  places), `tests/unit/test_sets.rs::a_subset_of_the_reals_has_real_members`,
  and unit tests of `transform_util`, of the enclosures and of the function
  table.
- Tests of the three fixes merged last: `tests/v36/v36_s17n1_zeros.rs` (10
  tests), `v36_s17b_sets.rs` (6) and `v36_s17b_spectrum.rs` (11), unit tests
  of `evalf/wp.rs` (`a_sum_charges_its_terms`,
  `a_recurrence_charges_its_envelope`), and a new ratchet,
  `partial_root_lists_are_not_read_as_complete` in
  `tests/unit/test_matrix_linalg.rs`: exact per-file counts of the four ways
  a list of roots that may be incomplete is still read (16 calls of
  `solve::known_real_roots`, 10 of `Solutions::claimed_points`, 1 of
  `solve_or_empty`, 1 use of `Spectrum::Partial`), which may only shrink.

### Infrastructure

- The GitHub Actions the workflows use are raised to their current major
  versions (five pull requests of Dependabot, merged after 0.59.0):
  `actions/cache` 4 → 6 (the corpus cache of `fuzz.yml`),
  `actions/upload-artifact` 4 → 7 (`fuzz.yml`, `stats-oracle.yml`),
  `actions/setup-python` 5 → 7 (`stats-oracle.yml`), `actions/deploy-pages`
  4 → 5 and `actions/upload-pages-artifact` 3 → 5 (`deploy-book.yml`).

### Known issues

- **Numerical evaluation next to zeros.**  The bound of a three-term
  recurrence (`wp::Recurred`) is, like the other bounds of
  `evalf/accuracy.rs`, an estimate with a margin, not interval arithmetic (0
  wrong of the 2,571 polynomial values of degree 90 to 1,000 in the hunt).
  A part far below the other is not printed, without a sign that it is not
  0: `Ci(-x)` for `x` the first zero of `Ci` to 500 bits and more prints
  `3.141592653589793*i` (the real part is about `1e-150`).  Refusals next to
  a zero of `J` or `Y` of a large order (the Debye route) are not monotone
  in the digits: `besselj(1000, 200273630423430773792713/10^20)` prints at
  16 and 30 digits and is `PrecisionExhausted` at 50.  `beta(x, -5/2)` for
  `x` within `1e-39` of the zero 1/2 is `Unevaluable` at 16 digits and has a
  value at 30 and 50.  `assoc_legendre(7/2, 1, x)` is `Unevaluable` (no
  route for a non-integer degree with an order).  A zero rounded to 1140
  bits is refused (`PrecisionExhausted`) at every digit count while the same
  zero to 1160 or 1500 bits is evaluated at 16 digits (the search ends 1024
  bits above its first precision, where the 1140-bit argument has just
  become exact).  Not hunted: the values of these routes inside quadrature
  nodes and sums.  All but the first are as in 0.59.
- **Integral transforms.**  The Fourier and Mellin transforms refuse every
  result that holds an unevaluated node, also a formal constant free of the
  variable, and with a misleading text: `fourier_transform(Sum(sin(k^2), k,
  1, m)*exp(-x^2), x, w)` is an error ("result would require a distribution
  that cannot be represented (e.g. δ′)"), `mellin_transform(Sum(sin(k^2),
  k, 1, m)*exp(-x), x, s)` likewise ("result still depends on the
  variable"), where `laplace` returns `Sum(sin(k^2), k=1..m)/(s + 1)`.
  That is why the two Fourier transforms of `Integral(Heaviside(x + 1), x,
  -3, 3)` listed above are refused rather than answered.  `Ex::try_laplace`
  and `try_inverse_laplace` report "could not compute" whenever the result
  holds an unevaluated node, also for such a constant.  `eval` leaves
  `Integral(Heaviside(x + 1), x, -3, 3)` (4) and `Limit(Heaviside(t + 1),
  t, -2)` (0) unevaluated.  A formal sum of zeros is not folded (`Sum(0,
  t=1..m)` inside a result), and Laplace prints `exp(-7/3*s)*exp(7/3*s)`
  uncombined in one result (the value is right).
- **Sets.**  A side of an inequality that is not real through a constant
  without a literal `i`, next to the variable, is not seen: `(t +
  acos(2)).gt(2*t + acos(2)).solve_for(t)` is `(-oo, 0)` and `satisfiable`
  is `Some(true)` (the relation holds nowhere: `acos 2 ≈ 1.317i`); with a
  literal `i` (`t + i > 2t + i`) or with the constant alone on a side (`t +
  acos(2) > acos(2)`) the result is `EmptySet`.  The assumption engine does
  not prove some realness facts, and the set stays undecided: `{p + I} \ ℝ`
  for a positive `p` stays `{p + I} \ (-oo, oo)` (it is `{p + I}`),
  `{x*conjugate(x)} ∪ ℝ` keeps its point (it is ℝ), `reals.contains(p + I)`
  is `None`.  A constant that is real by an identity the certified zero test
  does not find is no point of the line any more: for `e = 1 + i·(sin²1 +
  cos²1 − 1)` (= 1), `[0, 2].contains(e)` is `None` (was `Some(true)`,
  right) and `{e} ∪ [0, 2]` keeps `{e}`; and the proof costs time (1,200 set
  operations with 3–7 irrational ends: 95 ms → 221 ms).  An interval with an
  end that is certainly not real can still be built: `ctx.interval(I, 2*I,
  Closed)` is `[I, 2*I]` (its `is_empty` and `contains(1)` are `None`).
  Undecided where an answer exists: `ConditionSet(x, x > 1).contains(I)`,
  `{1, I}.contains(1 + I)`, `{I}.is_disjoint(reals)` and `({I} \
  reals).is_empty()` are `None`, and `{-I} ∩ {2*I}` stays unevaluated.
- **Eigenvalues and stability.**  The eigenvalues are an error where the
  crate has no exact form for the roots of a factor of the characteristic
  polynomial: an irreducible factor with symbolic coefficients of degree 5
  or more, a quintic over `ℚ(√2, i)` (`λ⁵ − 2λ³ − 3λ² + 3λ + √2·i`), a
  factor of degree 3 or more with `π`, `e` or `ln 2` in it — there is no
  `RootOf` over an algebraic or transcendental coefficient field.
  `StateSpace::is_controllable` and `is_observable` return a `bool` from the
  generic rank: for `A = diag(1, 2)`, `B = (k, 1)ᵀ` with a plain `k` and `C
  = (1, 1)`, `is_controllable()` is `true` although it is false at `k = 0`,
  and `false` also means "the matrix could not be computed".
  `is_routh_stable` with complex coefficients that hold symbols is `None`
  (`p·p̄` is taken for constants only); `StateSpace::is_stable` decides such
  systems from the poles.  `Matrix::diagonalize` still returns
  `NotDiagonalizable` when `eigenvects` has fewer vectors than the
  multiplicity because zero tests of symbolic entries were undecided, the
  case in which `is_diagonalizable` answers `None` (by reading).  Slow, in
  0.59 and now alike: `eigenvects` and `diagonalize` of 5×5 and 6×6 matrices
  with `π`, `e`, `ln 2` entries (some without an answer in 13 minutes), and
  `is_stable` of a 6-state system with pairs `x ± i·w`, `x` of size `10⁻⁴⁰⁰`
  (none in 5 minutes).  By reading, no wrong result known: the path for
  matrices that are not rational takes the solver's list for distinct roots
  and checks the sum of the multiplicities against the degree;
  `matrix_decomp::RealAxis::negative` decides by `f64` thresholds that an
  eigenvalue in Cardano form is real and negative; `solve_ode_system_eigen`
  keeps one eigenvalue of a conjugate pair by an `f64` sign (below the range
  of `f64` it refuses); and the 16 call sites of `known_real_roots` still
  read a list that may be incomplete (the new ratchet counts them).
- **Limits and series.**  `eval` folds `polylog(s, 1)` to `zeta(s)` for
  every `s` (`polylog(0, 1)` is `−1/2`), which holds for `re s > 1` only,
  and `uppergamma(y, 0)` to `Gamma(y)` for a plain `y` (as in 0.59); limits
  are protected only where the unevaluated form reaches them.  `eval` does
  not fold `expint(n, 0) = +∞` for `n ≤ 1` as it folds `Ei(0)` and
  `besselk(0, 0)`, so `limit(x²·besselk(0, 0), x, 0)` is `∞` while
  `limit(x²·E1(0), x, 0)` is refused, and the 11 limits of the golden
  corpus that were `∞` are refused.  The series engine keeps a constant at
  a pole as a coefficient (`series(x^2*E1(0), x, 0, 4)` is `x^2*expint(1,
  0)`).  An integer-valued argument that is not proved positive is taken
  for a generic point: `limit(gamma(floor(y) − 3 + x), x, 0)` is
  `Gamma(floor(y) − 3)`, a pole for every `y < 4`, and
  `limit(x·gamma(floor(y) − 3), x, 0)` is 0.  `limit((y − 1)·uppergamma(0,
  x) + x, x, 0, '−')` is `sign(y − 1)·∞` without its finite part (as in
  0.59).  One limit of the golden corpus through `betainc`, which has no
  pole facet, keeps a wrong value.  `limit(Chi(acsch(π − x)), x, ∞)` is
  still refused by the evaluation budget.
- **Printing and parsing**, found while the printers were moved to the
  table and kept as they were: the two-dimensional printer writes
  `lgamma(x)` for `LogGamma(x)` and, in ASCII mode, `psi(x)` for
  `Digamma(x)`, which the parser does not read (`sgn` and `ceil`, its other
  two heads of its own, parse); its ASCII `floor(x)` and `ceil(x)` have
  parentheses that do not grow with a tall argument, and seven node-backed
  functions (`min`, `max`, `atan2`, `H`, `DiracDelta`, `B`, `C`) and every
  library function print on one line there.  LaTeX prints `asinh(x)^2` as
  `\operatorname{asinh}^{2}\left(x\right)`, MathML as `(asinh(x))²`.  A
  `min` or `max` of one argument (built through the arena, never by the
  parser) prints `min(x)`, which does not parse back.  `lambertw(x, y, z)`
  is refused with a hint meant for undefined functions.
  `parse_implicit("arcsec x")` is the product `arcsec*x` although
  `parse_implicit("arccot x")` is `acot(x)`.
- **The slow series of the nightly fuzzing is fixed** (see *Fixed*);
  **`fuzz_stats` still skips three things**, each a slow path that is open,
  as in 0.59: lattices of more than 20,000 atoms are not transformed into
  tables (`MAX_TRANSFORMED_ATOMS`; 1.4 s for 100,000 atoms); a lattice of
  more than 4,096 atoms whose tails the library can only sum mass by mass
  is not checked (`tails_are_long_sums`, `MAX_SUMMED_ATOMS`: a
  hypergeometric law beyond the exact bounds, minutes for a quantile); and
  without a finite variance the first moment is checked only while `|mean|
  ≤ 10⁸` (`integrate_numeric` takes 5 s to refuse the cancellation at
  `10¹⁵⁰` of `LogNormal(0, 8π²/3)`).

### Measured

- `tests/v36/` (0.49–0.60): 87 files.  nextest 15,164 tests (15 skipped),
  doctests 1,381 — run on a 64-core x86-64 machine; as CI runs the suite
  (`cargo nextest run --profile ci`, the UI snapshots apart): 15,163 passed.
  14 ratchet tests.
- Rubi harness: 30,768 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,153 / 0 wrong / 64; `--negative-params` 115 real_verified,
  0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical
  (checked for the split alone, for the function table alone, for the set
  and the matrix changes, and for the release tree).  MSRV 1.93 passes for
  all four crates.  `cargo semver-checks` against 0.59.0: no semver update
  required (`StateSpace::try_poles` is an addition).
- The split: 54,637 non-blank lines moved into 66 new child modules, 555
  `pub(super)` insertions, nothing else edited — proved by a move checker
  (the line multiset of each of the eight files is conserved; every child
  is a run of the parent's lines in the parent's order), by identical test
  names (`cargo nextest list`), by an empty golden diff and by byte
  identity.  CPU of the golden run +0.2 %, of the suite +0.3 %, of Rubi
  −1 %; a release build from clean takes the same 63 s.  The largest file
  has 7,136 lines (was 15,385).
- Golden-output harness (200,000 random expressions × 31 operations): 147
  changed pairs from 0.59 (series 1, limit0 66, limitoo 80), all from the
  limits through a constant at a pole, every one classified (119 fixes, 11
  values that held on part of a parameter's range and are now refused, 11
  right infinite answers lost to a refusal, 5 unchanged values with a
  condition attached, 1 unchanged); none from the split, the function
  table, the transforms, the sets, the evaluation next to zeros or the
  spectrum (6,199,973 pairs compared; 27 timeouts of the harness, 36 at
  0.59).  Series and limits of the harness take 37.7 s of CPU on seeds
  0..8000 (46.9 s at 0.59).
- Hunts: digits next to zeros of special functions and orthogonal
  polynomials (about 28,500 points, mpmath at 150 and 230 digits): wrong
  digits at 16 / 30 / 50 digits and in `eval_f64` 56 / 554 / 550 / 56 → 0,
  no new refusal, +0.02 % CPU on the golden run; transforms of expressions
  with binders (6,527 cases, quadrature of the defining integral at two
  precisions): 72 wrong → right, 27 refusals → right, 6 wrong → refused;
  set operations with non-real members (13,400 cases, pointwise membership
  oracle): 21,804 result lines wrong → right, 29,117 wrong → refused,
  11,439 refused → right, 2,816 right answers lost to an unevaluated form,
  0 new results refuted; spectra (1,564 matrices, numeric eigenvalues at 50
  digits): 123 short lists returned as complete → 0; stability (957
  systems): 30 verdicts against the oracle → 0; limits through a constant
  at a pole (6,193 limits): 761 finite answers where no finite value
  exists → 0.  Statistics oracle 8,156 cases, 0 unexplained failures.
- Printers and parser: for every function of the table and each arity, the
  display, pretty, LaTeX, MathML and JSON forms, the sort-key bytes and the
  parse of the display form — 116,565 lines, byte-identical before and
  after.  Hand-kept function names outside the table: 274 → 14 (Greek
  letters of symbol names and `log(x, b)`).
- Fuzzing (64-core x86-64 machine, all 13 targets, two forks each, 10 s and
  4 GB limits, debug assertions as CI builds them) on the release code:
  `fuzz_numdist` 66,493,713 inputs, `fuzz_refine` 13,700,299,
  `fuzz_lambertw` 2,606,445, `fuzz_parser` 916,713, `fuzz_exact_matrix`
  188,069, `fuzz_eigenvects` 165,571, `fuzz_evalf` 57,244, `fuzz_calculus`
  44,144, `fuzz_stats` 29,820, `fuzz_roundtrip` 17,551, `fuzz_poly` 15,687,
  `fuzz_simplify` 3,410, `fuzz_integrate` 2,341: 0 crashes, 0 timeouts, 0
  out-of-memory.  Built as CI builds them (AddressSanitizer), 20 forks for
  fifteen minutes with a 15 s limit: `fuzz_evalf` 468,851 inputs,
  `fuzz_calculus` 279,864, `fuzz_stats` 161,373, none failing.
- The slow series of the nightly fuzzing, `series(atanh(π^x + x^(3/2)), x,
  1, 4)`: 1.83 s → 0.001 s in a release build, 56.5 s → 0.44 s as CI
  builds the fuzzer (the Fuzz run on 0.59.0 failed on it).  Still skipped
  by the statistics fuzzer: the three cases under *Known issues*.

## [0.59.0] - 2026-11-24

Wrong answers, crashes and slow cases at the edges of what 0.58 covered.  A
power `0^y` with a symbolic exponent is 0, 1 or infinite depending on `y`:
products and quotients of such powers, and `0` or `zoo` times a step
function, no longer fold to a value that holds on part of the parameter
space only (`0^y·0^(−y)` was `1`, `0/H(y)` was `0`).  Limits no longer take
`γ(s, 0) = 0` for every `s`, lose the finite part next to an infinity whose
direction depends on a parameter, or give a `KroneckerDelta` the value it
has at the one point where its arguments meet, and the crate's root
searches find the real member of a solution family with a complex step.  A
count, an index or a degree from the caller is bounded before it sizes a
value or an allocation: `fibonacci(2⁴⁰)`, `coefficients(2⁴⁰)` of a formal
series, a polynomial of degree `2³¹` and a tree nested 100,000 deep aborted
the process, panicked or did not return; they are refused at once, with
`try_` functions that report the refusal.  A part of a number that is
certainly not 0 but lies below the exponent range is refused instead of
dropped (`1 + i·e^(−10¹⁰)` printed `1`).  Long sums whose terms peak far
from their ends are summed over a window with a proved bound on the rest,
which gives the entropy of large discrete laws; far gamma tails, the F and
t densities at huge degrees of freedom and integrals of `R(cˣ)` with a
complex base are answered; and five of the slow inputs of the nightly
fuzzing listed under 0.58 are fast.  CI lints on a pinned toolchain and
checks the public API against the last release, and the lock file is
committed.

### Breaking (behaviour)

- **Powers of 0 with a symbolic exponent are piecewise in the exponent.**
  `0^y` is 0 for `re y > 0`, 1 at `y = 0` and `zoo` for `re y < 0`, so its
  exponents add only where the powers are of one kind.  `0^y·0^(−y)` was `1`
  and is `Piecewise((1, y = 0), (nan, True))` (`0·zoo` for every `y ≠ 0`);
  `0^y·0^z` was `0^(y + z)` and stays a product (at `y = 13/10`, `z =
  −13/10` it is `nan`, not `0^0 = 1`); `0^y·0^(2y)` is still `0^(3y)`, and
  `0^(2y)·0^(−y)` (was `0^y`) is that `Piecewise`.  The powers of 0 have one
  form: `1/0^y` is `0^(−y)`, `(0^y)²` is `0^(2y)`, `√(0^y)` is `0^(y/2)`, so
  `0^y/0^y` — which stayed when built and which `simplify`, `ratsimp` and
  `powdenest` turned into `1` — is that `Piecewise` when built.
  `simplify(0^y/0^z)` was `0^(y − z)` and is `0^y·0^(−z)`.
- **`zoo` times, and `0` over, a quantity that is 0 on a region of its
  symbols is a `Piecewise`**, not `zoo` or `0`: `zoo·0^y` is
  `Piecewise((zoo, re(y) < 0 ∨ y = 0), (nan, True))`, `zoo/0^y` the same with
  `re(y) > 0`, `zoo·H(y)` is `Piecewise((zoo, y ≥ 0), (nan, True))` (all were
  `zoo`); `0/(0^y − 0^z)` is `Piecewise((0, |0^y − 0^z| > 0), (nan, True))`,
  `0/(0^y + 1)` likewise (`nan` at `y = i`), `0/H(y)` is `Piecewise((0, y ≥
  0), (nan, True))`, `0/floor(y)` and `0/max(y, 0)` likewise with `|d| > 0`,
  `0/KroneckerDelta(y, 1)` is `Piecewise((0, y = 1), (nan, True))`, `0/δ(y)`
  is `Piecewise((0, y = 0), (nan, True))` (all were `0`: wrong on a region,
  the last two for almost every `y`).  A denominator that vanishes at
  isolated points only keeps the generic `0/y = 0`, and `0·H(y)`,
  `0·floor(y)` stay 0.  Consequences in the golden corpus: the derivative of
  `0^x` is `Piecewise((zoo, re(x) < 0 ∨ x = 0), (nan, True))` (was `zoo`; the
  formula `0^x·ln 0` has no value for `x > 0`), and ten results that were
  right by continuity carry the case distinction or are refused
  (`integrate(ln(floor(x)))` has two extra `Piecewise` terms,
  `solve(√(γ·x·floor(y)), x)` is refused, `limit(y/floor(x²), x, ∞)` is
  `Piecewise((0, y ≠ 0))`).  Hunt (7,712 expressions with `0^y`, steps and
  deltas under a zero or `zoo` coefficient and in products, 15 operations,
  6–36 points each): 57,004 value claims differed from the value at the
  point in 0.58, 5,697 do now, all in the classes listed under *Known
  issues*.
- **Limits with a constant power `0^y`** are taken for each case of `re y`:
  `limit(x/0^y, x, 0)` was 0 and is `Piecewise((0, re(y) < 0 ∨ y = 0))`
  (`x·zoo` has no limit for `re y > 0`), `limit(x·0^y + 1, x, 0)` was 1 and
  is `Piecewise((1, re(y) > 0 ∨ y = 0))`; limits that stayed unevaluated or
  were refused are answered (`limit(x + 0^y − 1, x, 0)` is `Piecewise((−1,
  re(y) > 0), (0, y = 0))`, `limit(sin(x)/(x + 0^y), x, 0)` is
  `Piecewise((1, re(y) > 0), (0, re(y) < 0 ∨ y = 0))`; 14 limits of the
  golden corpus).  A generic limit that every case confirms stays
  (`limit(x/(0^y + 1), x, 0) = 0`); one that a case cannot confirm is
  refused (`limit(x·loggamma(0^y), x, 0)` was 0).
- `eval` of a `Piecewise` whose condition is an order relation with a `nan`
  operand is `nan` (it stayed, with the dead condition `nan > 0`).
- **`lowergamma(s, 0)` folds to `0` only where `re s > 0` is known** (a
  positive number, the assumptions, the certified value of a constant):
  `γ(s, x) ~ xˢ/s`, so the fold was wrong on the half plane `re s ≤ 0`.
  `lowergamma(y, 0)` for a plain `y`, `lowergamma(−√2, 0)` and
  `lowergamma(i, 0)` (all `0` up to 0.58) stay unevaluated; declare `y`
  positive for the old value.  `limit(lowergamma(y, x), x, 0)` was
  `Piecewise((0, y ≠ 0))`, `limit(lowergamma(−1/2, x), x, 0)` was the
  "value" `lowergamma(−1/2, 0)`, and `limit(√x·lowergamma(−1/2, x), x, 0⁺)`
  was `0` (it is `−2`): all three are refused (the engines have no expansion
  of `γ(s, x)` at 0 yet).  A constant `lowergamma(−n, c)` (a pole of `γ` in
  its order for every `c`) is no limit value: `limit(lowergamma(−1, 1) + x,
  x, 0)` is refused (was `lowergamma(−1, 1)`), and limits of
  `c/lowergamma(−1, x)` are refused (were 0, from `1/zoo`).
- **A limit that is infinite in a direction given by a parameter keeps its
  finite part:** `limit((y − 1)·uppergamma(0, x), x, 0, '−')` is `sign(y −
  1)·∞ − iπ·(y − 1)` (was `sign(y − 1)·∞`), `y·ln x` at `0⁻` is `iπ·y −
  sign(y)·∞`, as numeric factors always gave (`2·uppergamma(0, x)` → `∞ −
  2πi`).  The two-sided limits, which were claimed (`sign(y − 1)·∞`), are
  refused: the sides differ by the finite part.  Two equal one-sided values
  `sign(k)·∞` are a two-sided limit only where `f/k` has the same finite
  imaginary part on both sides (or a diverging one on both); where that
  comparison cannot be made the two-sided limit is refused although the
  sides agree (five cases of the golden corpus, among them the limits of
  `coth(asin(x)·x·y)` and `asin(−x) + (y·x)^(−2)`, were `±sign(…)·∞`).
- **`limit(KroneckerDelta(1, x + 1), x, 0)` is `0`** (was `1`): the delta is
  0 at every point but the one where its arguments meet, and the limit
  substituted that point.  Likewise `limit(exp(KroneckerDelta(1, x + 1)), x,
  0)` is `1` (was `e`), `limit(elliptic_e(KroneckerDelta(1, x + 1)), x, 0)`
  is `π/2` (was `1`), `KroneckerDelta(x, 3)` at 3 is `0`, and
  `KroneckerDelta(y, x)` at 0 is `Piecewise((0, y = 0), (KroneckerDelta(0,
  y), y ≠ 0))`.  (The series of the same shape was refused in 0.58 already
  and still is.)  One limit that had a value is refused: `csc(x²) −
  falling_factorial(KroneckerDelta(x, y), 3)` at 0 (was `∞`; the difference
  of the delta's arguments has no sign).
- A sum of step parts that vanishes on a region of the parameters is not
  "nonzero for generic parameters": `limit(B(U₃(max(x, −4/5, y)), Ai′(x −
  y)), x, 0)` is refused (was the value of `B` at its pole `B(0, ·)` for
  every `y ≤ 0`), as are limits through `8·max(0, y)³ − 4·max(0, y)`, `H(y)
  − 1` and `y − max(0, y)`.  Two series of the golden corpus whose
  coefficient `H(y) − 1` is now undecided are refused with them
  (`series(x·H(y) − (x − 3), x, 0, 4)` was `x·(H(y) − 1) + 3`).
- **A part of a number that is certainly not 0 is never dropped (decision
  D3), also below the exponent range.**  `(1 +
  I*exp(-10^10)).eval_decimal(16)` printed `1`, `exp(-10^10) + I` printed
  `i`, `lowergamma(1, 10^10 + I)` printed `1` (`lowergamma(3, …)`: `2`),
  `I*besselk(0, 10^10) + 1` printed `1`, `pi + I*exp(-10^10)` printed π, and
  `eval_f64` returned the real part: the imaginary part
  (`9.28·10^(−4342944820)` by mpmath, whose exponents are unbounded) was
  treated like a part whose error ball contains 0.  Such a part cannot be
  printed, so the number is refused, as a whole value below the range is
  since 0.58: `SymplexError::Unevaluable` ("the imaginary part is not 0 but
  underflows the arbitrary-precision exponent range … next to a real part
  within it"); `eval_f64` reports a nonzero imaginary part;
  `eval_complex64` returns the part as `0.0`, its correctly rounded `f64`.
  A part is certified through sums, products, `−`, `conj`, integer and
  positive-base powers and the functions whose derivative is known nonzero
  without evaluation (`exp`, `ln`, `sinh`, `tanh`, `tan`, `atan`, `asinh`,
  `erf`, `cosh`, `sin`, `cos`): `2*(1 + I*exp(-10^10))`, `sinh(2 +
  I*exp(-10^10))`.  Unchanged: a part that is exactly 0 (`1 +
  I*exp(-10^10) - I*exp(-10^10)`, a conjugate pair), a real sum (`1 +
  exp(-10^10)` is `1`), and a part within the underflow bound that is not
  certified nonzero (`1 + I*(besselk(0, 10^10) - airyai(10^7))`), dropped as
  any part whose ball contains 0 — except in a number that depends on
  `E_n(z)`, `Γ(a, z)` or `erfc(z)` below the range off the real axis
  (refused up to 0.58 because that function failed): there a part without
  a certificate is refused too ("not known to be 0, and not dropped"), as
  in `(pi + pi*expint(2, 10^10 - I))*(-3 + (1 + I)*besselk(0, 10^10))`.
  Hunt (generic arithmetic and functions of values with a part below the
  range, 699 cases, mpmath at 70 and 110 digits): 238 printed without the
  part in 0.58, 25 do now (listed under *Known issues*); no printed part
  disagrees with mpmath.
- `E1`, `expint`, `uppergamma` and `erfc` off the real axis below the
  exponent range are `SymplexError::Unevaluable` ("the value is not 0 but
  underflows …", the error of every value below the range) instead of
  `PrecisionExhausted`; see *Fixed*.
- **Counts, indices and degrees from the caller have size caps**, each
  documented under `# Refusal` and with a `try_` twin that reports it (up
  to 0.58 these calls aborted the process or did not return):
  `FormalPowerSeries::coefficients(n)` returns an empty list for `n > 2¹⁴ +
  1` (more than a series computes; a polynomial lists at least its own);
  `ntheory::fibonacci`/`lucas` return `0` beyond `|n| = 2²⁷`, `primorial`
  beyond `n = 5·10⁶`, `primorial_up_to` beyond `86,028,121`;
  `discrete::convolution_cyclic` returns an empty list for a length beyond
  both the linear length and `2²⁴`.
- `Ex::z_transform` is an error for a power of the index beyond `n²⁵⁶`;
  `MultiPoly::try_pow` (and `Poly::pow`) refuse a polynomial of two or more
  terms beyond the exponent `2¹⁶` and a coefficient's power beyond `2²⁷`
  bits (`MultiPoly::pow` panics there, as for an exponent overflow);
  `MultiPoly::eval` is an error for a power beyond `2²⁷` bits (`2²²` in a
  denominator); `MultiPoly::try_gcd` refuses after `2¹⁸` steps of one
  pseudo-division (`gcd` then returns its documented refusal value, the
  content's gcd).
- The stand-in coefficient of a refused formal series is `Residue(f·(x −
  a)^−(k+1), x, a)`, no longer `Subs(Derivative(…), x, a)/k!`.
- The entropy of a hypergeometric law with numeric parameters and more
  than 64 atoms is returned as the formal `Sum` (as a binomial law's is),
  not as the exact sum with its logarithms merged; the value is the same.

### Added

- `FormalPowerSeries::try_coefficients`, `ntheory::try_fibonacci`,
  `try_lucas`, `try_primorial`, `try_primorial_up_to` and
  `discrete::try_convolution_cyclic`: the value of the plain function, or
  `SymplexError::ComputationFailed` beyond the caps listed above (where the
  plain function returns its documented empty list or `0`).

### Fixed

- **The crate's root searches find the real member of a solution family
  with a complex step.**  `singularities(1/((−2)^x − 4), x, [0, 10])` was
  `∅` for `{2}`: the family `(ln 4 + 2nπi)/(ln 2 + iπ)` is real at `n = 1`
  only, and was dropped because its offset is not real.  The one real
  member of such a family is found exactly
  (`solve::real_members_of_family`, for `Ex::singularities` and
  `stationary_points`): also `(−2)^(x+1) = 4` (`{1}`), `(−2)^x = −8`
  (`{3}`), `e^{(1+i)x} = e^{2π}` (`{2π}`), `(−1/2)^x = 4` on `[−10, 10]`
  (`{−2}`); `(1 + i)^x = 2i` (`{2}`) and `(−2)^(x/2) = −2` (`{2}`) were
  refused.
- Equations polynomial in `b^x` for a base that is no power of an integer
  `≥ 2` — negative, `2/3`, `π` — were refused: `(−2)^(2x) − 6·(−2)^x + 8 =
  0` for a real `x` is `[2]`, `(2/3)^(2x) − 5·(2/3)^x + 6 = 0` is `[ln
  3/ln(2/3), ln 2/ln(2/3)]`.
- Limits at infinity of an expression with a `KroneckerDelta` that were
  refused are answered: beyond the point where its arguments meet the
  delta is 0, and Gruntz rewrites it so where the difference of the
  arguments has an eventual sign.
- **Lengths, indices and degrees from the caller are bounded.**
  `sin(x).fps_maclaurin(x).coefficients(2⁴⁰)` asked for 17.6 TB and
  aborted; `convolution_cyclic(a, b, 2⁴⁰)` aborted and
  `convolution_cyclic(a, b, usize::MAX)` panicked ("capacity overflow");
  `MultiPoly::eval` tabulated every power of the point up to the degree
  (`x^(2³¹) + 1` at `x = 1`: 68 GB; `x^(10⁶) + 1` at `x = 3`: killed at
  32 GB — now 0.03 s, only the powers of the exponents present are formed,
  and the value is reduced by one division instead of a binary gcd);
  `Context::from_tree` of a tree nested 100,000 deep overflowed the stack
  (the conversion called itself once per level; now an explicit stack,
  3·10⁶ levels in 1.6 s).
- **Calls that did not return.**  `ntheory::fibonacci(2⁴⁰)` (a value of
  95 GB), `lucas`, `primorial(2⁴⁰)` (2⁴⁰ calls of `nextprime`),
  `primorial_up_to(2³¹)`; `z_transform(n^65537)` (`−z·d/dz` applied 65,536
  times; `n^400` already took 2.9 s and 500 MB); `Poly::pow(u32::MAX)` of
  `x + 1`; `MultiPoly::gcd(x^(2³¹ − 1) − 1, x² − 1)` (a pseudo-division of
  2³⁰ steps: refused after 2¹⁸, 0.6 s).  Each is refused at once.  Hunt (86
  operations that take a count, a length, a degree or an index, at `n =
  2²⁰, 2³¹, 2⁴⁰, 2⁶⁴ − 1`; 8 s and 32 GB per case): 68 timeouts, 29 aborts
  and 11 panics of 344 cases in 0.58; 44, 18 and 9 now (37 cases fixed,
  none worse; the rest is listed under *Known issues*).
- **Factorizations verified by exponent arithmetic.**
  `factor_multivariate(x^N·y + x^N)` multiplied its product by `x` once per
  unit of the multiplicity `N` to verify it (5.1 s at `N = 2²⁴`, about 14
  minutes at `2³¹`; now immediate: the monomial factors add exponents, the
  others are raised by `try_pow`), and `factor_hensel::factor_primitive`
  returned each factor cloned once per unit of its multiplicity.  The
  univariate `factor_zassenhaus(x^N + x^(N−1))` took 0.8 s at `N = 4000`
  and more than 20 s at 20,000 (the power of `x` went through the
  square-free decomposition and was multiplied back `N` times): it is read
  off the coefficients (1 ms).
- **No panic in the coefficient field of the integrator and of `apart`.**
  `paramfield::PFrac` multiplied with the asserting `MultiPoly::mul`: a
  product with an exponent beyond `u32` panicked ("MultiPoly::mul: exponent
  overflow").  The products are checked; on an overflow the integrator's
  attempt is abandoned as beyond its budget, and the exact field of
  `cancel`/`apart` marks its computation so that the size test of the
  result fails.
- **`Distribution::transformed` with images outside or at the edge of the
  doubles.**  An image beyond the `f64` range had no key and was compared
  with every entry by `equals`: `sinh X` of a 2000-sided die took 25 s and
  of a 5000-sided one more than 50 s and 1.4 GB (now 0.2 s; the key is `ln
  |image|`, and the bounds between the scales are widened so that no
  rounding puts one number into two).  Images that share a double (`tanh k
  = 1.0` from `k = 19` on) are told apart by the certified residual `image
  − double`: a 350-sided die under `tanh` took 24.8 s (8 ms).  Equal images
  still merge only by `equals`.
- **Formal series: no Taylor stand-ins where there is no Taylor
  expansion.**  The coefficients of a refused series (`fps(1/x + x^a)`,
  `fps(sqrt(x^3))`, `fps(|x|)` at 0) and of an order at which the expansion
  failed were written `Subs(Derivative(…), x, 0)/k!`, naming derivatives
  that do not exist at the point; they are the unevaluated residues
  `Res_{x=0} f·x^−(k+1)` (the definition of a Laurent coefficient where one
  exists).
- **`E1`, `expint`, `uppergamma`, `erfc` off the real axis below the
  exponent range are an underflow**, not `PrecisionExhausted`: `E1(10^10 ±
  I)`, `expint(2, 10^10 - I)`, `uppergamma(1/3, 10^10 + I)`, `erfc(10^5 +
  I)` (the prefactor's 0 was read as a total cancellation).  They are held
  scaled like `exp(-10^10)`, so what brings them back into the range has a
  value: `E1(10^10 + I)*exp(10^10) = 5.4030230572996·10⁻¹¹ −
  8.4147098477778·10⁻¹¹ i`, `log(E1(10^10 + I)) = −10000000023.0258509300 −
  1.0000000001 i`, `uppergamma(1/3, 10^10)/exp(-10^10) =
  2.1544346898883·10⁻⁷` (mpmath at 40 and 80 digits).
- **`elliptic_e` far off the axis:** `elliptic_e(10^1300 + I) =
  1.285398163397448·10⁻⁶⁵⁰ − 10⁶⁵⁰ i` (mpmath `ellipe` at 3,100 and 3,600
  digits) was refused ("the value cancels beyond the working precision"): a
  part far below the other is now pursued as far as the exponent of the
  argument explains the gap, within a work bound of 5,120 working bits
  (about a second); beyond it (`10^2000`) the refusal comes at once.
- **Long sums whose terms peak far from their ends.**  `evalf` refused a
  finite `Sum` of more than 10,000 terms and summed an infinite one from
  its lower limit (refused beyond 20,000 terms, after 3–15 s): the entropy
  of `Binomial(10^5, 13/100)` (`6.08565578279555002917`), of
  `Poisson(10^5)`, of `NegativeBinomial(60000, 599/600)`, `E[ln(1 + X)]`,
  `E[sqrt X]`.  Such a sum is now evaluated over a window around its mode
  (`evalf/windowsum.rs`): hypergeometric factors are moved by their
  recurrences, and each side stops where the rest is proved below the
  precision by a geometric series whose ratio is proved from the
  term-ratio polynomials (Descartes isolation; log-concavity is not
  assumed).  `Binomial(10^6, p)` takes 0.5 s; a window beyond 65,536 terms
  (`Binomial(10^9, p)`) is refused at once.  900 random sums agree with
  direct mpmath sums at two precisions.
- **The entropy of a hypergeometric law with more than 64 atoms** is the
  formal `Sum` (as a binomial's): the generic route summed the masses
  exactly and merged their logarithms (`Hypergeometric(4196, 3749, 3300)`:
  more than a minute, now 0.3 s).
- **Densities with a huge degree of freedom.**  `F(d1, d2).density(x)` was
  refused from `d1 ~ 10^9` or `d2 ~ 10^19` on ("a power: the value
  overflows" at `d1 = 3*10^128`), `StudentT(10^128).density` likewise: at a
  numeric point the powers are combined in logarithms first (`exp(-d1
  atanh(1/(2u+1)) - d2 atanh(u/(u+2)))/(x B(d1/2, d2/2))`, `u = d1 x/d2`).
  `F(3*10^128, 1).density(728/10^6) = 1.06791298073867544820e-294` (mpmath
  at 320 and 420 digits).
- **Integrals of rational functions of `c^x` for a complex `c`:** `∫
  dx/((1+i)^x − 2i)` (a pole at `x = 2`) stayed unevaluated and `∫₁²
  dx/((2−i)^(2x) − 1 + i) = 0.0280498057725226786 +
  0.1109894591859010007i` was refused: the point where the spiral meets a
  root is read with `ln √q = ½ ln q` (so that `ln 2/ln √2` is 2 and the turn
  count at a pole is an exact integer), and a logarithm's argument is
  multiplied out before its linear coefficients are read.  An integral
  across the pole stays `Divergent`.  Hunt (600 integrals `∫ₐᵇ R(cˣ) dx`
  with a Gaussian `c`, mpmath quadrature at 30 and 50 digits): 559 values,
  0 wrong.
- **The lower tail of a gamma law with a huge shape.**  `F(x)` of
  `ChiSquared(3.4*10^10)` at its quantile of `10^-300` took 0.3 s, and
  1.9–2.6 s for the law shifted by a constant (`fuzz_stats` slow units of
  14–28 s): the series of `γ(s, x)` needs `wp·ln 2·s/(s − x)` terms.  Far
  below the mean its sum now comes from an expansion in `s/(s − x)²` whose
  error is at most the first omitted term (`evalf/gammatail.rs`): 1–4 ms,
  the same digits.  The expansion also answers some far tails that were
  refused because the series needed more than 10⁶ steps.
- **Sums that were summed term by term:** `Binomial(10^4, p).entropy` 4.2 s
  → 0.05 s, `Hypergeometric(50000, 20000, 10000).entropy` 8.9 s → 0.06 s; a
  hopeless infinite sum (`NegativeBinomial(18141, 23/500).entropy`) is
  refused in milliseconds instead of after 14 s.
- **Four slow evaluations found by the nightly fuzzing** (release build,
  the fuzzer's five evaluations each): `polylog(-3/2, -1 + 10^(-70))` 0.91 s
  → 0.07 s (`Li_s(−x)` next to `x = 1` by its expansion at `z = −1`, `−Σ η(s
  − k)·ln(x)^k/k!`, instead of two expansions at `z = 1` that cancel 580
  bits; Borwein's coefficients as integers, kept); `sinh(LambertW(-1/E +
  3*10^(-300)))` 0.42 s → 0.01 s (the branch-point coefficients on demand,
  kept); `zeta(-2 + 10^(-300))` 0.44 s → 0.005 s (`ζ` of a rational next to
  a trivial zero from the exact offset); `floor(erfc(sqrt(2)) - 1 +
  erf(sqrt(2)))` refused after 1.0 s → `0` in 0.01 s (`erf(u) + erfc(u)` is
  1 exactly in a sum).  Every printed digit is unchanged.
- **Slow refusals of the series and limit engines.**  A series holding a
  function without an expansion whose derivative stays formal (`B(a, b)`)
  is refused at once (was 0.2–1.2 s: the limits for the pole retries were
  taken first).  `limit(|(x − 1)^tanh(x − 1)|^(x − 1), x, 1, '−')` (fuzz
  input `bc61d72d0ea7`) is refused in 0.05 s (1.2 s; 5.6 s in the fuzz
  build): every `expand` of `gruntz::leadterm_add_by_series` is charged by
  the terms it distributes.
- `reliability`: the helper `pearson_of` relabelled every error of
  `data::pearson`, shape errors included, as `DegenerateData(ZeroVariance)`
  ("… is constant"); only a constant column is.  (The public callers check
  the shapes first, so no public result changes.)

### Changed

- Tests that pinned a changed result say what changed and why:
  `tests/v31/v31_values.rs` (`1 + I*exp(-10^10)` printed `1`),
  `tests/v09/v09_special.rs` and `tests/v11/v11_special_fixes.rs`
  (`lowergamma(s, 0)` for a plain `s` was `0`),
  `tests/v36/v36_s15k1_silent.rs` (the same fold; `limit(sin(x)/(x + 0^y),
  x, 0)` was a refusal) and `tests/v36/v36_s15q3_consistency.rs` (`x/0^y`
  prints `x*0^(-y)`; `0/(0^y + 1)` was `0`).
- Ratchet `tests/unit/test_alloc_bounds.rs`: the allowlist entry of
  `transforms/evalf.rs` shrinks from 7 to 5 (the two Borwein tables are
  built by one function whose length is a parameter).
- The statistics oracle's seed set gains 13 rows
  (`scripts/stats_oracle/cases/r5_regressions.tsv`: 8,156 cases); 12
  allowlist entries that recorded a refusal are removed or replaced by
  entries recording scipy's error at values symplex now gives (binomial and
  Poisson entropies, an F density, far gamma tails).
- Internal: the predicate `may_vanish_on_a_region` lives in
  `base/canon.rs` (the constructors need it; `simplify` re-exports it);
  the function table has a pole facet with both kinds of place
  (`Poles::NonPositiveIntegerOrZero`, used by `lowergamma`); new evaluator
  modules `evalf/windowsum.rs` and `evalf/gammatail.rs`.

### Infrastructure

- **CI lints on a pinned toolchain.**  Format, Clippy, Docs and the new
  Semver job run on `LINT_TOOLCHAIN` (1.100.0) instead of the floating
  `stable`, which broke three jobs on unchanged code on 2026-11-24
  (rustfmt, clippy and rustdoc change what they accept from one release to
  the next).  The pin is raised on purpose, in a commit that also fixes
  what the new version reports.  The tests and the examples stay on
  `stable`, so a compiler change that breaks behaviour is still seen at
  once.
- **The Test job runs under nextest**: `cargo nextest run --profile ci …`,
  every test in its own process with the per-test limit of the `ci`
  profile in `.config/nextest.toml` (a test that hangs is killed and named
  after five minutes instead of holding the job), then the benches and the
  doctests with `cargo test`.  Every job of `ci.yml` and `deploy-book.yml`
  has a `timeout-minutes`.
- **New job "Semver"**: `cargo semver-checks` against the newest release
  tag.  An API break fails the job unless the part of this file newer than
  that tag has a `### Breaking` (or `### Breaking (API)`) section.
- `Cargo.lock` of the root crate is committed, so that CI, the gate and
  the golden outputs build the same dependency versions (`.gitignore`
  says so; the side crates resolve on their own).
- **The version floors of the dependencies are true, and tested weekly.**
  With the lock committed the ordinary CI no longer sees new dependency
  releases, and nobody had ever built with the oldest versions the
  manifests allowed (`cargo update -Z direct-minimal-versions` did not even
  resolve: `num-integer = "0.1"` against `num-bigint 0.4.8`).  The floors
  are raised to versions that resolve and build on Rust 1.93 and on stable
  (`num-integer` 0.1.46, `num-traits` 0.2.18, `num-rational` 0.4.2, `serde`
  1.0.147, `tracing` 0.1.30, `rustc-hash` 2.1.1, and a few
  dev-dependencies; likewise in the three side crates), and the new
  workflow `dependencies.yml` runs the suite on the latest versions and
  checks the minimal ones every week.  `rustc-hash` 2.1.0 hashes
  differently from 2.1.1 and changes the order of long sums in the output
  (one test fails with it): the floor excludes it.
- `#![forbid(unsafe_code)]` in all four crates (the libraries had no
  `unsafe`; now the compiler keeps it that way.  Test builds of the main
  crate are exempt: the CPU clock of the test suite calls `clock_gettime`).
- New repository files: `SECURITY.md` (how to report, what counts, how to
  run symplex on untrusted input), issue templates
  (`.github/ISSUE_TEMPLATE/`: wrong answer, crash or hang; refusal or
  missing feature), `.github/PULL_REQUEST_TEMPLATE.md`,
  `.github/CODEOWNERS`, and `.github/dependabot.yml` (GitHub Actions only).
- The `homepage` manifest key, which repeated `repository`, is removed
  (cargo 1.100 warned about it on every build).

### Known issues

- **Powers of 0 and steps, still generic in places.**  A non-real exponent
  is read two ways: `0/0^(−1+i)` is `nan` when built, `(0/0^y)` at `y = −1 +
  i` is 0.  A factor `0^e` under a 0 coefficient is generic (`0·0^y = 0`,
  `0^y − 0^y = 0`); `d/d` is 1 and like terms cancel for a step `d`
  (`H(y)/H(y) = 1`, `1/H(y) − 1/H(y) = 0`); a sum of steps that cancels is
  not seen by the constructors (`0/(H(y) − 1) = 0`, `zoo·(floor(y) + 1) =
  zoo`); a constant that is 0 only after evaluation is absorbed
  (`zoo·stirling2(0, 8)` is `zoo`, it is `nan`).  Only the public `limit`
  splits the cases of a constant `0^y`; series and integrals that take
  limits internally do not.
- **Limits.**  The engines have no expansion of `γ(s, x)` at 0
  (`limit(lowergamma(−1/2, x), x, 0, '+')` is `−∞`, refused);
  `uppergamma(y, 0)` still folds to `Gamma(y)` for a plain `y`; a one-sided
  infinity in a parametric direction keeps its finite part only for a
  product (`(y − 1)·uppergamma(0, x) + x` at `0⁻` is `sign(y − 1)·∞`);
  `limit(x²·E1(0), x, 0, '+')` is 0 although `E1(0)` is infinite (as in
  0.58); `gamma(floor(y) − 3 + x)` at 0 is `Γ(floor(y) − 3)`, a pole for
  some `y`.
- **Sizes.**  Still aborting or not returning at huge counts:
  `pell_solutions`, `symbols_indexed`, `equispaced_grid`,
  `finite_diff_weights`, `GenPoly::monomial`, `MultiPoly::try_var`,
  `Matrix::identity`/`zeros` (allocations), and the sequences `bell`,
  `partition_count`, `stirling2`, `divisor_sigma`, `diff_n`,
  `Distribution::moment`.  Within the new caps some calls are slow
  (`coefficients(16385)` of `sin`: more than 20 s; `Poly::pow(10000)` of `x
  + 1`: more than 30 s).  `ExprTree`'s own `Drop`, `Clone` and `PartialEq`
  are recursive.  `transformed` under `tanh` beyond the atom 354 still
  compares images pairwise (a 600-sided die: more than 50 s).
- **Values.**  `elliptic_pi(1/3, 10^600 + I)` is still refused.  A part
  below the range that the certificate does not reach is still dropped
  where no `E_n`, `Γ(a, z)` or `erfc` off the axis is involved (25 of 699
  hunt cases, as in 0.58: `gamma(pi - I*exp(-3*10^9)) + sqrt(2)`, products
  of two factors with such parts).  `log(-2 + I*exp(-10^10))` is
  `PrecisionExhausted`; `1 + Ei(-10^10 + I)` (it is `1 + πi`) is refused; a
  sum within about `2·prec + 256` bits of the bottom of the range is
  refused as below it.
- **Statistics and integration.**  The lower tail of a gamma law with a
  shape from about `4.5·10⁹` is refused between about 2 and 28 standard
  deviations below the mean (`chi_squared(34000000000).cdf(33999990340.5)`,
  about 0.485); densities with both degrees of freedom huge (`F(3e128,
  3e128)`, `Beta(1e128, 1e128)`) are refused; a windowed sum beyond 65,536
  terms is refused (`Binomial(n, p)` from `n·p·(1 − p)` of about `4·10⁶`);
  `∫ dx/((2−i)^x − 2 + i)` (a pole at `x = 1`) is refused.
- **Slow and right:** `series(atanh(π^x + x^(3/2)), x, 1, 4)` still takes
  1.8 s in a release build (6.7 s in the fuzz build); a change that
  brought it to 0.25 s made another input slower and is not in this
  release.
- **`fuzz_stats` still skips three things**, each a slow path that is
  open: lattices of more than 20,000 atoms are not transformed into tables
  (`MAX_TRANSFORMED_ATOMS`; 1.4 s for 100,000 atoms); a lattice of more
  than 4,096 atoms whose tails the library can only sum mass by mass is
  not checked (`tails_are_long_sums`, `MAX_SUMMED_ATOMS`: a hypergeometric
  law beyond the exact bounds, minutes for a quantile); and without a
  finite variance the first moment is checked only while `|mean| ≤ 10⁸`
  (`integrate_numeric` takes 5 s to refuse the cancellation at `10¹⁵⁰` of
  `LogNormal(0, 8π²/3)`).

### Measured

- `tests/v36/` (0.49–0.59): 83 files.  nextest 15,099 tests (15 skipped),
  doctests 1,373 — run on a 64-core x86-64 machine.  The same suite as CI
  runs it (`cargo nextest run --profile ci`, the UI snapshots apart):
  15,098 passed.
- Rubi harness: 30,768 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,153 / 0 wrong / 64; `--negative-params` 115 real_verified,
  0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.58.0: no semver update required (the six `try_` functions are
  additions).
- Golden-output harness (200,000 random expressions × 31 operations):
  1,251 changed pairs from 0.58, every one classified and checked against
  an independent oracle — 392 from the powers of 0 and the quotients by
  step functions (pointwise values at `y ∈ {±13/10, 0, i, ±1}` in exact
  arithmetic), 859 from the limits (mpmath near the point at two
  precisions; the pole table and the definition of the delta where mpmath
  has no value); none from the size bounds, the evaluation, the statistics
  or the integration changes (6,199,964 pairs compared; 36 timeouts of the
  harness, 41 at 0.58).
- Hunts: quantities that vanish on a region, through construction and 15
  operations (7,712 expressions): 57,004 wrong value claims → 5,697, all in
  the classes listed under *Known issues*; huge counts, lengths and
  degrees (86 public operations × 4 sizes): 68 timeouts, 29 aborts and 11
  panics → 44, 18 and 9; parts below the range dropped from a printed
  value: 16 → 0 and 238 → 25 on two generators; windowed sums 900 cases,
  far gamma tails 400, densities at huge shapes 600, `R(cˣ)` integrals 900:
  0 wrong against mpmath at two precisions; statistics oracle 8,156 cases
  (13 new), 0 unexplained failures.
- Fuzzing (64-core x86-64 machine, all 13 targets, two forks each, 10 s and
  4 GB limits, debug assertions as CI builds them) on the release code:
  `fuzz_numdist` 68,684,568 inputs, `fuzz_refine` 14,281,402,
  `fuzz_lambertw` 2,674,755, `fuzz_parser` 1,183,830, `fuzz_exact_matrix`
  184,750, `fuzz_eigenvects` 173,652, `fuzz_stats` 65,719, `fuzz_evalf`
  61,525, `fuzz_calculus` 42,598, `fuzz_roundtrip` 19,149, `fuzz_poly`
  16,884, `fuzz_simplify` 3,269, `fuzz_integrate` 2,095: 0 crashes, 0
  timeouts, 0 out-of-memory.  Built as CI builds them (AddressSanitizer),
  20 forks for fifteen minutes with a 15 s limit: `fuzz_evalf` 744,526
  inputs, `fuzz_calculus` 257,898, `fuzz_stats` 119,488, none failing.
- The slow inputs of the nightly fuzzing that 0.58 left open, release
  build: the limit `|(x − 1)^tanh(x − 1)|^(x − 1)` at 1 from the left is
  refused in 0.05 s (was 1.2 s); `polylog(−3/2, −1 + 10⁻⁷⁰)` 0.9 s →
  0.07 s; `floor(erfc √2 − 1 + erf √2)` refused after 1.0 s → `0` in
  0.01 s; `sinh(W(−1/e + 3·10⁻³⁰⁰))` 0.42 s → 0.01 s; `zeta(−2 + 10⁻³⁰⁰)`
  0.44 s → 0.005 s.  Still open: `series(atanh(π^x + x^(3/2)), x, 1, 4)`
  (1.8 s), and the three cases the statistics fuzzer skips (*Known
  issues*).

## [0.58.0] - 2026-11-24

Five recurring idioms that kept producing bugs are replaced by types and
functions, each with a ratchet test that keeps the old idiom from coming
back.  Special values (`±∞`, `zoo`, `nan`) are classified by one decider
(`ValueClass`) instead of 263 hand-written comparisons; the series, limit and
Gruntz engines divide only by a proof-carrying `NonzeroExpr`; lengths read
from the input are bounded before they size an allocation (no input aborts
the process any more in a 9,956-case hunt; 119 did); performance assertions
in the tests measure CPU time, not wall-clock time; and the library reads
the value of a constant from the value, never from its printed decimal.
On top of that: values below the exponent range are refused instead of
printed as `0`, `solve` no longer claims roots at an infinite value, limits
and series see hidden zeros inside functions of parameters, `Max`/`Min` of a
non-real argument is `nan`, and the findings of the nightly fuzzing are fixed
(the `gamma` and `F` kernels at the exact argument, three slow refusals).
Limits stop at the poles of the function table, the crate's own root
searches see periodic exponentials, and the `numdist` kernels hold to
`10⁻¹⁴` for every parameter up to `10³⁰⁰`.  Five weeks of nightly fuzzing
of this tree found no wrong answer, only slow inputs; the three slowest are
fixed here: the tails of a hypergeometric law are exact rationals (a
quantile that ran for minutes takes 0.2 s), far tails are read from their
non-cancelling forms, and a table of irrational values evaluates each value
once.  The slow inputs still open are listed under *Measured*.

### Breaking (behaviour)

- `Context::decimal_str` refuses a written exponent beyond `±10000`, as
  `Context::parse` does (`"1e100000000"` did not return).
- Series and limits refuse where a rule would divide by a value not proved
  nonzero: `series(H(log(y, 5))^x)` was `1 + x·ln H + …` (wrong for `y < 1`,
  where `H = 0`); `series(ln(x + J))` with `J = besselj(−1/2, π/2) = 0` was
  `ln J + x/J − …`; `series(elliptic_pi(x, H(y)))` divided by `m`.  Two
  answers that were right for every parameter value are refused with them
  (`limit((x − H(y))^x, x, 0) = 1`).
- `primes_up_to`, `quadratic_residues` and `binomial_coefficients_list`
  return an empty list beyond their documented size caps (they aborted the
  process); `try_primes_up_to`, `try_quadratic_residues`,
  `try_binomial_coefficients_list` report the refusal.
- **`Max`/`Min` of an argument certified non-real is `nan`** (they read
  their arguments as real): `max(1, I)`, `min(x, I)` stayed (16,256 golden
  pairs, checked by a real-only oracle).
- **A value with no finite value is `SymplexError::Infinite`** (new variant;
  the enum is `#[non_exhaustive]`): `eval_decimal` of `expint(1, 0)`,
  `elliptic_k(1)`, `elliptic_pi(n, 1)` was `Unevaluable`.
- Zero-variance errors in the hypothesis tests (t-tests and
  `pairwise_t_tests`, z, correlation and rank tests, effect sizes) and the
  reliability coefficients are `DegenerateData { kind: ZeroVariance }` (were
  `InvalidArgument`).
- `p_value_exact()` is `None` on Fisher's numeric route (more than 2,000
  support points): the p-value was an `f64` written as a rational, and a tail
  within `10⁻⁵¹¹` of 1 came back as the exact 1.
- `MultiPoly::gcd`/`lcm` no longer panic on exponents near `2³¹` (they
  return the content's gcd / zero); `MultiPoly::try_gcd`/`try_lcm` report the
  refusal.

- **Limits by substitution stop at the poles in the function table**
  (`limit::tabulated_pole`): `limit(beta(x, y), x, 0)` was `B(0, y)` (a value at
  a pole of `Γ(x)`; now refused), `limit(x·B(x, 3x), x, 0)` was 0 (it is
  `4/3`), `limit(B(x − 1, 1 + 2x), x, 0)` was `B(−1, 1)` (it is `−3`),
  `uppergamma(−1/2, x¹²)` at 0 was `uppergamma(−1/2, 0)` (it is `∞`); values that
  hold on only part of the parameter space (`Γ(y, 0) = Γ(y)`, `Li_y(1) = ζ(y)`)
  are refused.  About 1,000 golden limit pairs change (35 to a correct value,
  the rest to a refusal), each checked with mpmath.
- **The crate's real-root searches no longer take the principal roots of a
  periodic exponential for all real zeros:** `∫₁³ dx/((−1)^x − 1)` was `−2`
  (a pole at 2), `∫₂⁶ dx/(iˣ − 1)` was `−4`, `singularities(1/((−1)^x − 1), [0,
  10])` was `{0}` (it is `{0, 2, …, 10}`).  `Ex::solve` for a real unknown
  finds the real roots of `a^{αx+β} = c` on every branch: `(−2)^x = 4` gives
  `[2]` (was `[]`).  Hunt (1,844 equations with negative and complex bases):
  0 wrong (base: 119 missing real roots).
- `statistic_exact()`/`p_value_exact()` are `None` for the models'
  likelihood-ratio, Wald and score tests (their `f64` statistic was read as a
  rational); the descriptive statistics in `data` report a constant sample, a
  zero MAD or all pairs tied as `DegenerateData { kind: ZeroVariance }`.
- `0/0^y` (and `0·0^(−y)`, `0/(x·0^y)`) is `Piecewise((0, re(y) < 0 ∨ y = 0),
  (nan, True))`: it was 0, a claim valid on half the parameter space.

### Fixed

- **Process aborts on huge inputs** (a hunt of 9,956 cases through the
  public API: 119 aborts and 9 panics → 0 aborts):
  `inverse_z_transform(z/(z − 1)^N)` for `N ≥ 2³¹`, `fourier_series_on(x, …,
  2³¹ − 1)`, `Poly::all_coeffs(x^(2³¹ − 1) − 1)`, `Σ_{k≥1} 1/k^(2⁵³)` (a
  144 PB Bernoulli table; now `ζ(2⁵³)`), `∏_{k=−10}^{2⁶³−1} k` (now 0),
  `MultiPoly::gcd(x^(2³¹ − 1) − 1, …)`.
- `inverse_z_transform(z/(z − 1)^22)` was `−n⋯(n − 20)/4249290049419214848`
  (21! had wrapped in an `i64`); it is `C(n, 21)`, and `z/(z − 1)^100` was
  `zoo`.
- `∞^zoo` and `(−∞)^zoo` are `nan` (they stayed unevaluated); `(−∞)^n` for
  an odd `n > 2⁶³` was `∞` (the parity was read from a saturated `i64`).
- Inequalities with a non-real expression: `x + i·e⁻⁶⁰ > 0` was
  `(−i·e⁻⁶⁰, ∞)` (an imaginary part below `10⁻²⁰` of the value was taken
  for 0), now `EmptySet`; `x − exp(10⁹) > 0` hung (formed
  `10^434294452`), now refused at once.
- Internal `f64` guides of constants are rounded once (`√2` was
  `1.4142135623730949`).
- **Values below the exponent range are refused, not printed as `0`:**
  `betainc_regularized(1.4·10³⁰, 18, 0, ½).eval_decimal(30)` was `"0"` with
  `is_zero() = Some(true)` (it is about `10^(−4·10²⁹)`), likewise `lowergamma`,
  `Beta(18, 1.4·10³⁰).sf(½)` and `t(10¹⁰⁰).sf(10⁵)`; `eval_f64` gives `0.0` by
  its documented rule and `is_zero()` is `Some(false)`.  Underflow hunt
  (44,140 cases): 330 changed, each proved below `2^(−2³¹)` by an mpmath bound.
- **`solve` no longer claims a root whose value is infinite:** `x −
  elliptic_pi(π, 1) = 0` gave `[elliptic_pi(π, 1)]` (`−∞`), likewise `x·Π − 1`
  and `x² − Π`.
- Closed forms at `zoo` (polynomials of degree `≥ 1`, `Li_s` of integer
  order) are `zoo` or their limit: `legendre(3, zoo)` was `nan` (it is `zoo`),
  `polylog(0, zoo)` is `−1`.
- **Limits with a hidden zero inside a function of a parameter:**
  `limit(tan(π/2 + y·besselj(−1/2, π/2 + x)), x, 0)` was `tan(y·J + π/2)` (a
  pole: `J = 0`), `limit(x/(x + sin(yJ)), x, 0, +)` a wrong `Piecewise`; both
  are refused, and a piece proved 0 is replaced by 0
  (`limit(1/(x + sin(y(asinh 2 − ln(2 + √5)))), x, 0, +) = ∞`).  `f(y·c)` hunt
  (1,240 cases): 234 wrong → 0.
- `limit(H(x + y), x, 0)` is `Piecewise((H(y), y ≠ 0))` (refused since 0.56).
- Slow refusals: Gruntz counts its zero tests against its work budget
  (`limit(E1(ψ(x))^Ei(x), x, 0, −)` ran over 40 s, now 1.5 s);
  `series(x⁵·√(atan(ln x)), x, 0, 8)` 0.7 s → 3 ms; expansions needing more
  than 1,024 terms are refused at once (`series(sin x, x, 0, 2³¹)`);
  `series(5/(3x·ln x·atanh(atanh x)), x, 1, 4)` (CI fuzz) over 40 s → 0.4 s:
  Gruntz formatted expressions for disabled debug lines and multiplied out
  products of `5·10⁵` terms.
- **`numdist::gamma` and `numdist::f` take their tails at the exact argument**
  (`x/θ`, `d₁x/(d₁x + d₂)`), recovering its rounding by fused multiply-adds:
  near the mean of a large shape the rounding alone cost `1.6·10⁻¹²` (gamma,
  `k = 1.7·10⁷`; scipy has the same error) and `3.3·10⁻⁹` (F, shapes near
  `10¹³`).  The incomplete beta kernel is right at a subnormal argument.
  Every kernel is now within `1.4·10⁻¹⁴` for tails `≥ 10⁻¹⁰` (696 cases,
  mpmath at 30 and 50 digits).
- `betainc_regularized(1.21·10¹⁷, 7.388·10¹³, 0, 3025000/3026847)` is
  `0.49999998454291586439` (refused after 64 s); `F(3·10¹²⁸, 1)` at its
  `10⁻³⁰⁰` quantile 5.7 s → 9 ms; `loggamma(1 + 10⁻⁷⁰)` evaluates;
  `ln(beta(10¹², 10¹²)) = −1386294361132.44061726894374662` (refused: `B` is
  below the range, its logarithm is not); `logit` with subnormal regressors
  says why it refuses.
- `transformed` of a finite table no longer compares every image with every
  other (`√X` of a 2000-sided die timed out; 28 ms); `Uniform(0,1).cdf(2+i)`
  was 1 (a printout was searched for `I`).
- `hermite(−m, x)` evaluates (`H₋₁ = (√π/2)e^{x²}erfc x`, DLMF 12.7);
  `elliptic_pi` next to the cut `(1, ∞)` with a non-real `m`
  (`elliptic_pi(1/2 − i/3, 4 + i/10)`); `uppergamma(8, a₁ + … + a₂₅)` no longer
  expands into 160 MB (24 s → 0.1 ms); `∫ dx/(x(x − √2))` (rational functions
  with algebraic coefficients); an integral across a pole of `R(e^{λx})` is
  `Divergent` when the comparison test proves it.

- **`numdist` kernels at extreme shapes:** `f::cdf(1, 3·10¹⁵⁶, 3.5·10¹⁶⁶)` was 0
  (it is ½), binomial and Poisson CDFs beyond `2⁵³` were up to `2·10⁻⁷` off, F
  and gamma tails below the range were NaN (a regression of the previous
  merge, caught by fuzzing), one huge shape next to a small one lost `10⁻¹²`,
  and quantiles where the distribution lies within an ulp of its mean
  returned the wrong float.  The asymptotic routes read their argument
  through its distance from the mean, formed from the caller's inputs.
  14,416 cases up to `10³⁰⁰` against mpmath: 1,234 wrong → 0 (`≤ 1.3·10⁻¹⁴` for
  tails `≥ 10⁻¹⁰`); `fuzz_numdist` draws parameters up to `10³⁰⁰`.
- **Values at `zoo` fold the same when built and after `eval`:**
  `0·polylog(−1, zoo)` was `nan` when built and 0 after `eval`;
  `legendre(3, zoo) − legendre(3, zoo)` was 0 (it is `nan`); `eval` takes no
  value from a closed form at a `zoo` argument the table does not cover.
- **A small part next to a large one keeps its digits; one below the range
  is refused:** `Ei(−1000 + i)` printed `3.14159…i` (it is `−2.7355·10⁻⁴³⁸ +
  3.14159…i`); `Ei(−10¹⁰ + i)` is refused.
- **Definite integrals of `R(cˣ)` and `R(e^{iωx})`:** `∫₋₂⁰ dx/(e^{iπx} + 1)`
  was 2, `∫₋₄⁰ dx/(iˣ + 1)` was 4 (both cross a pole: `Divergent`);
  `∫₀² (1+i)ˣ/((1+i)ˣ − 1 − i) dx` is `Divergent` (refused), `∫₀³ dx/((1+i)ˣ +
  (1+i)^{−x} − 3) = −1.46040728048514706694976666762 −
  0.370428831572808417120953222459i` (refused).
- `elliptic_e(10⁶⁰⁰ + i) = 1.28539816339744830961566084582e-300 − 1e300·i`
  (refused: the error of a non-real argument now moves each part by its own
  share, Cauchy–Riemann).
- **Slow paths:** the CDF of a finite table (a 100,000-sided die under `x³`:
  49 s → 1.5 s in the fuzz build), the Student-t characteristic-function
  check of `fuzz_stats` (10 s → 9 ms), the incomplete beta near its centre at
  shapes `10⁹`–`3·10¹⁷` (`F(10¹⁶, 10¹⁶).cdf(1)` refused after 20 s; now 1.3 ms,
  by Laplace's method with a certified truncation bound), series refusals at a
  simple pole (only the first pole retry is made).
- `formal_series` coefficients beyond `2¹⁴`, the dense views of multivariate
  factorisation beyond `2²⁴` and `param_rational`'s exponent overflow refuse
  instead of allocating or panicking (`factor_multivariate(y·x^(2²⁵) + y)` laid
  out 2 GB).
- `Max`/`Min`'s non-real check is memoised (`FactKey::NonReal`): golden CPU
  −0.6 %.
- The `fuzz_calculus` missing-root check exempts periodic exponentials
  (`(−1)^x`): `solve` returns their principal roots.
- **The tails of a hypergeometric law are exact rationals** for numeric
  parameters: the integer terms `C(m, j)·C(N − m, n − j)` by their
  recurrence over one denominator, the smaller of `C(N, n)` and `C(N, m)`
  (up to `2¹⁶` bits; beyond, the symbolic sum as before).  Every tail was that sum, evaluated term by
  term, and the quantile search probes it some twenty times:
  `Hypergeometric(30000, 9375, 28125)` took 3.7 s for `cdf(8789)` (now 9 ms),
  26 s for `sf(9300)` (14 ms), 7.4 s for the median and 33 s for a quartile
  (0.06 s, 0.11 s), and minutes for the quantile at `10⁻³⁰⁰` (0.2 s; the
  `fuzz_stats` timeout of the nightly run on the release candidate);
  `Hypergeometric(3000, 1200, 1500).isf_f64(1e-300)` took 103 s (0.05 s).
  The values are unchanged (exact oracle: Python `math.comb`).
- **A far tail is asked of its non-cancelling form.**  Whether a point lies
  beyond `2⁻³²` in a tail was read from the classic CDF, whose certified
  `f64` next to 0 or 1 costs a working precision of as many digits as the
  tail is small: `Normal(0, 1).cdf(−91)` took 64 ms (0.1 ms), and the
  quantiles of the mixture `½ N(−73, ½) + ½ N(0, 1)` 1.8 s at `10⁻³⁰` and
  4.1 s at `10⁻³⁰⁰` (0.04 s; `fuzz_stats` timeouts of 12 nightly runs).
  Same values (mpmath at 40 and 80 digits).
- **A table of values that are not rationals evaluates each value once**
  (`√X` of a die): `cdf`, `sf` and the quantiles ordered a point against
  every value's certified `f64`, formed again at each call.  For a
  100,000-sided die: 0.93 s → 0.02 s per tail, 4.0 s → 0.13 s per quantile
  (whose check for a value listed twice was quadratic besides).
- `Ex::sinc` of an argument that is zero — structurally, or proved zero —
  is `1`: it built `sin(0)/0 = nan` (issue #1, pull request #2).  A
  symbolic argument keeps `sin(x)/x`, whose value at 0 is its limit.
- `fuzz_stats`: a characteristic function is required to be real only for
  an even density on a support symmetric about 0 (the run of 2026-11-11
  reported the correct cf of `Uniform(−116, −983/9)`: the density formula,
  a constant, was tested alone); lattices of more than 20,000 atoms are
  not transformed into tables there (one certified evaluation per atom;
  `√X` of a 100,000-sided die timed out in 15 nightly runs), and a lattice
  of more than 4,096 atoms whose tails the library can only sum mass by
  mass is skipped (a hypergeometric law beyond the exact bound:
  `Hypergeometric(2000000, 1875000, 1875000)` timed out in the first CI
  run after the smaller ones were fixed).  Both are open slow paths, listed
  under *Measured*.  Without a finite variance to standardise by, the first
  moment is checked against the mean to an absolute `10⁻⁷` only while the
  mean is at most `10⁸`: for `LogNormal(0, 8π²/3)` the harness asked the
  quadrature for `10¹⁵⁰ − 10¹⁵⁰` to `10⁻⁷`.

### Changed

- Tests: the 97 wall-clock assertions in 80 test files measure the CPU time
  of the test's thread (`tests/perf_assert`, `assert_fast!`, budgets scaled
  by `SYMPLEX_TEST_TIME_SCALE`; CI sets 2).  The full suite passes with 56
  extra busy processes on the host, where the base tree failed one test.
- New ratchets in `tests/unit/`: `test_special_atoms` (raw comparisons with
  `±∞`/`zoo`/`nan`: 263 → 167, the rest in the calculus files and
  identity checks), `test_divisors` (divisions in series/limit/Gruntz: 47 →
  18, each commented), `test_alloc_bounds` (data-sized allocations: 37 → 4),
  `test_timing_asserts` (wall-clock measurements in tests: 526 → 11, the
  `Budget` deadlines), `test_decimal_roundtrip` (decimal printouts parsed
  back: 29 → 1, user text); the review queues emptied: raw special-atom
  comparisons 263 → 81 (limit, Gruntz and definite migrated), allocation
  lengths followed through `let` (16 more bounded, 30 allowlisted with
  reasons), wall-clock asserts in `src/` test modules on CPU time.
- The nightly statistics oracle's seed set: 8,143 cases (17,911 values) from
  the families, hypothesis-test and model hunters, 217 known scipy errors
  allowlisted with their mpmath values.
- Rubi harness: 30,768 verified (+8, rational integrands with algebraic
  coefficients).
- The nightly `Fuzz` workflow uploads a failing input before anything
  replays it, bounds each replay (libFuzzer after 60 s, `timeout` after
  120 s) and the decoding step (12 minutes), and prints every input as
  base64 first: a replay of an input that hangs had no limit, the job was
  cancelled after 30 minutes and the input was lost (twice on 2026-10-16).
  A manual run no longer cancels the nightly one.
- Version labels in comments and rustdoc written during development ("up
  to 0.58", "since 0.59") name the releases they describe (0.57, 0.58).
- Clean under the lints of Rust 1.100 (CI's stable since 2026-11-09):
  seven index loops are iterators (`clippy::needless_range_loop`), `|x|`
  inside the tables of two module docs is escaped
  (`rustdoc::invalid_markdown_table`), two links in `symplex-build` lose a
  redundant target, and `units/si.rs` has the macro arguments one per line
  (rustfmt; the four UI snapshots that quote those lines are regenerated
  on the pinned 1.95.0).

### Measured

- `tests/v36/` (0.49–0.58): 77 files.  nextest 15,033 tests (14 skipped),
  doctests 1,362 — run on a 64-core x86-64 machine; the full suite also passes
  with 56 extra busy processes on the host.
- Rubi harness: 30,768 verified (+8), 115 real_verified, 0 wrong; self-test
  56,153 / 0 wrong / 64; `--negative-params` 115 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.57.0: no semver update required (`SymplexError::Infinite`,
  `MultiPoly::try_gcd`/`try_lcm`, `ntheory::try_*` are additions).
- Golden-output harness (200,000 random expressions × 31 operations):
  21,131 changes from 0.57 (7 in wave 13, 18,643 in wave 14 — 16,256 of them
  `Max`/`Min` of a non-real argument — and 2,481 in wave 15), every class
  checked against mpmath or SymPy; none from the statistics fixes that
  followed (6,199,958 pairs compared).
- Hunts: process aborts 119 → 0 (9,956 huge inputs); underflow 330 values
  proved below the range now refused; `f(y·c)` limits 234 wrong → 0;
  negative/complex-base equations 119 missing roots → 0; `numdist` kernels
  1,234 wrong → 0 (14,416 cases up to `10³⁰⁰`); statistics oracle 8,143 cases,
  0 unexplained failures.
- Fuzzing (64-core x86-64 machine, all 13 targets, two forks each, 10 s and
  4 GB limits, debug assertions as CI builds them) on the release code:
  `fuzz_numdist` 66,501,548 inputs, `fuzz_refine` 13,646,010, `fuzz_lambertw`
  2,411,524, `fuzz_parser` 1,179,713, `fuzz_exact_matrix` 174,920,
  `fuzz_stats` 164,761, `fuzz_eigenvects` 161,943, `fuzz_calculus` 44,521,
  `fuzz_evalf` 27,626, `fuzz_poly` 17,115, `fuzz_roundtrip` 14,834,
  `fuzz_simplify` 3,713, `fuzz_integrate` 2,093: 0 crashes, 0 timeouts, 0
  out-of-memory.  `fuzz_stats` built as CI builds it (AddressSanitizer), 32
  forks for ten minutes with a 15 s limit: 271,902 inputs, none failing.
- The nightly CI runs on the tree before the last fixes failed on every
  night from 2026-10-18 to 2026-11-23 (37 runs; 29 of the 30 whose inputs
  survive in `fuzz_stats`).  Their 12 distinct inputs were replayed: no
  wrong answer.  Fixed: the hypergeometric quantile
  (over 150 s → 1.8 s in the fuzz build), the two mixtures (12 s and 78 s →
  0.8 s and 1.0 s), the tails of the table (11.5 s → 5.5 s; the harness now
  skips such tables), the false report.  **Open, slow and right** (seconds
  in the fuzz build; under CI's sanitizer they can pass the 30 s limit when
  the fuzzer finds them again): `integrate_numeric` takes 5 s to refuse
  `∫ (x − μ) f(x) dx` for `LogNormal(0, 8π²/3)`, a cancellation at `10¹⁵⁰`
  (the harness no longer asks for it); `limit(|(x − 1)^tanh(x − 1)|^(x −
  1), x, 1, −)` refuses after 5.6 s; `series(atanh(π^x + x^(3/2)), x, 1, 4)`
  takes 6.7 s; `polylog(−3/2, −1 + 10⁻⁷⁰)` 5.1 s, `floor(erfc √2 − 1 + erf
  √2)` 7 s, `sinh(W(−1/e + 3·10⁻³⁰⁰))` 3.8 s, `zeta(−2 + 10⁻³⁰⁰)` 2.7 s; a
  finite lattice of 100,000 atoms takes 1.4 s to transform (one certified
  evaluation per atom), and a hypergeometric law whose `C(N, n)` and
  `C(N, m)` both exceed `2¹⁶` bits still sums its masses symbolically
  (minutes for a quantile of `Hypergeometric(2000000, 1875000, 1875000)`).

## [0.57.0] - 2026-10-16

Statistics hardening.  The statistics modules were checked systematically
for the first time: a new fuzz target checks the symbolic distribution layer
by properties decided exactly or from certified digits; every family and
method was compared with scipy.stats and mpmath (77,530 comparisons, extreme
shapes and far tails); the hypothesis tests, intervals and estimators with
scipy/statsmodels and exact arithmetic (27,000 cases); the models
(regression, ANOVA, survival, Cox, multivariate) with statsmodels, exact
rationals and stress inputs (32,500 cases); and a nightly workflow keeps
comparing them.  Wrong answers, hangs and process aborts found that way are
fixed; where scipy or statsmodels is wrong (tails, near-collinear designs,
exact tests with ties) the tests record it.

### Added

- **`fuzz_stats`**, property fuzzing of the symbolic distribution layer (in
  the `fuzz.yml` matrix): the 23 families and finite tables with exact
  parameters (dyadics, powers of ten up to `10^±300`, irrational constants;
  one draw in eight invalid), sometimes affine, truncated, an order
  statistic, a mixture or a monotone transform, checked for parameter
  validation, the density real, `≥ 0` and integrating (summing) to 1, `cdf`/
  `sf` in `[0, 1]`, monotone and complementary, `cdf′ = pdf`, quantiles both
  ways (lattice: `cdf(k) ≥ p > cdf(k − 1)` exactly), moments against
  integrals (divergent moments never finite), `mgf`/`cf` against their
  integrals and `mgf′(0)`, the `numdist` kernels against the symbolic
  `cdf`/`sf`, order statistics against enumeration, `sum_distribution`
  closures and `transformed`.
- **The nightly statistics oracle** (`.github/workflows/stats-oracle.yml`,
  `scripts/stats_oracle/`): 4,133 cases over the 23 families and their
  methods, the `numdist` kernels, hypothesis tests and least-squares fits,
  compared with scipy 1.18.1, statsmodels 0.15.0 and mpmath (40 and 60
  digits as the referee); certified decimals must be right to the 30th
  digit, `f64` routes to their documented tolerance, exact rationals
  exactly; known scipy errors are allowlisted with their mpmath values.
- **`SymplexError::DegenerateData { operation, kind: Degeneracy, reason }`**
  (`Degeneracy`: `Collinear`, `Separation`, `ConstantResponse`,
  `ZeroVariance`, `NoEvents`; `#[non_exhaustive]`), so callers can tell
  degenerate data from non-convergence and invalid input without reading
  messages.
- Exact Mann–Whitney and Wilcoxon tests with ties (`RankMethod::Exact` was an
  error with ties; scipy's `method='exact'` is wrong on such data, e.g.
  41/231 for the exact 40/231).

### Breaking (behaviour)

- Degenerate data in the statistical models (rank-deficient designs,
  separation, constant responses, zero-variance groups, no events) returns
  `DegenerateData` (it was `InvalidArgument` or `ComputationFailed`, with
  the same reason text).  `CoxOpts::tol` must be finite.
- `try_` constructors reject non-finite, non-real and irrational invalid
  parameters: `Normal(∞, 1)`, `Normal(i, 1)`, `Uniform(−∞, 0)`,
  `Bernoulli(√2)`, `Binomial(√2, ½)`, `Geometric(−π/4)` and tables with an
  irrational mass `−√2/2` were accepted.
- Exact Clopper–Pearson intervals with `0 < k < n` are refused beyond `n =
  120` (`estimation::CLOPPER_PEARSON_EXACT_MAX_TRIALS`; they hung at `n =
  435,511`); `k = 0` and `k = n` have closed forms for every `n`.

### Fixed

- **Process aborts:** a density with a huge power (`Weibull(51/8, 9·10¹⁰)`,
  `F(1.5·10¹⁰, 3/5)` mgf; a Weibull of shape `3·10¹⁰` in a mixture) asked
  the series engine or the polynomial layout for 3 GB to 1 TB and aborted;
  dense layouts are capped at `2¹⁶` coefficients and a stored series at
  `2¹⁴` terms.
- **Discrete quantiles decided on exact masses:**
  `Hypergeometric(10²⁰, …, 17).quantile_f64(3/998)` was 17 (truly 4),
  `Binomial(100, 999/1000).quantile_f64(1e-300)` 0 (truly 1; scipy also 0),
  `Binomial(10, 1 − 10⁻¹⁸).quantile_f64(1e-20)` 10 (truly 9);
  `NegativeBinomial(5000, 7/54).quantile_f64(1e-20)` hung (29060 in 0.1 s);
  `Binomial(290000, 1e-9).cdf(0)` ran for minutes.
- `Hypergeometric(1, m, n)` variance 0 (was NaN); the F density at 0 for
  `d₁ < 2` is `+∞` (was NaN); an imaginary part of a characteristic function
  below the digits of the real part is kept.
- **Now answered:** Cauchy far-tail quantiles; characteristic functions with
  huge phases; `B(a, b)` for huge shapes (`B(1347/500, 6.062·10¹⁸) =
  3.858·10⁻⁵¹`, the Student t density at `ν = 10⁹`); entropies with huge
  shapes; the Poisson mass at huge rates (scipy: `poisson(1e18).pmf(1e18) =
  1.0`; it is `3.989·10⁻¹⁰`); binomial CDF/SF beyond the exact sum's budget;
  binomials of huge non-integer arguments (negative-binomial masses);
  incomplete gamma at shapes beyond `10⁸` (`Gamma(10⁸, 1).sf(10⁸ + 2·10⁴)`).
- **Hypothesis tests and estimators:** `g_test` hung or ran out of memory
  for tables with `ν ≥ 12`; the pooled two-sample t-test refused a sample of
  size 1; sample sizes were capped at `2⁴⁰`; `fit_exponential` refused
  zeros; `fit_log_normal` hung on hundreds of observations.
- **Models:** least-squares and Tukey confidence/prediction limits for data
  near the ends of the `f64` range are rooted from the exact variance (they
  were single points near `10⁻¹⁶⁰` and refused near `10¹⁶⁰`).
- **Limits of powers whose exponent tends to 0 at a fractional-power rate**
  (found by the CI fuzz run on 0.56.0, present since at least 0.52):
  `lim_{x→0⁺} x^{e^{√x} − 1}`, `x^{cosh √x}/x`, `x^{e^{∛x} − 1}` were 0 (they
  are 1), `x^{1−e^{−√x}} + x^{2(1−e^{−√x})}` was ∞ (it is 2), and at ∞
  `x·(x^{e^{x^{−3/2}} − 1} − 1)` was −∞ (it is 0).  Gruntz's ramified last
  resort kept the limit variable as a constant next to `u = √ω`, and the
  series engine took `e^{−ln ω}` for a constant.  Class hunt (2,376 cases,
  mpmath at two precisions): 496 wrong and 28 refused → 0 wrong.
  `series(√(atan(ln x)), x, 0, 3)` took 1.2 s to stay unevaluated (now 2 ms).

### Known issues

- `betainc_regularized` values below the exponent range print `0` in a few
  cases instead of being refused (`Beta(18, 1.4·10³⁰).sf(1/2)`); the `f64`
  quantile kernels lose up to `1.7·10⁻¹³` relative at extreme shapes.
- Cox standard errors carry a relative error of about `κ²·10⁻¹⁶` (documented).
- Fisher's exact test on large tables reports a dyadic `f64` p-value through
  `p_value_exact()`.

### Measured

- `tests/v36/` (0.49–0.57): 65 files.  nextest 14,882 tests (14 skipped),
  doctests 1,353 — run on a 64-core x86-64 machine.
- Rubi harness: 30,760 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,153 / 0 wrong / 64; `--negative-params` 115 real_verified,
  0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.56.0: no semver update required (`DegenerateData` extends the `#[non_exhaustive]` `SymplexError`).
- Golden-output harness (200,000 random expressions × 31 operations): no
  changes from 0.56 (the statistics modules are outside it; series
  timeouts 89 → 80).
- Statistics hunts: families 77,530 comparisons (28 wrong fixed, 541
  refusals answered, 7 left, listed above); hypothesis tests 27,000 cases (0
  wrong after; scipy's exact rank tests wrong on 183); models 32,500 cases (0
  wrong after); `fuzz_stats` campaigns on the development hosts.
- Fuzzing (64-core x86-64 machine, all 13 targets, two forks each, 10 s and
  4 GB limits, debug assertions as CI builds them): `fuzz_numdist`
  89,516,582 inputs, `fuzz_refine` 13,444,813, `fuzz_lambertw` 2,411,979,
  `fuzz_parser` 1,645,836, `fuzz_exact_matrix` 181,267, `fuzz_eigenvects`
  155,595, `fuzz_stats` 144,093, `fuzz_calculus` 41,753, `fuzz_evalf` 24,032,
  `fuzz_roundtrip` 17,481, `fuzz_poly` 17,074, `fuzz_simplify` 2,777,
  `fuzz_integrate` 906: 0 crashes, 0 timeouts, 0 out-of-memory.

## [0.56.0] - 2026-10-16

Silent folds at special arguments, finite products for every integer
bound, transformed distributions, special functions off their real ranges,
and the integration and series leftovers.  A fold written for `±∞` no
longer fires at `zoo` (`uppergamma(elliptic_k(besseli(0, 0)), ∞)` was 0
with `is_zero() = Some(true)`); a piecewise parameter (`0^y`, `H(y)`,
`⌊y⌋`) is no longer read as a nonzero constant by series and limits; finite
products follow Karr's convention like sums; `transformed` answers the
monotone maps it refused (`ln X`, `√X`, `atan X`, `sinh(X + 5)³`); and
`elliptic_k`, `elliptic_e`, `elliptic_pi`, `elliptic_f`, the orthogonal
polynomials, rising factorials and `betainc` have values where 0.55
refused.

### Breaking (behaviour)

- **Reversed limits of a finite product follow Karr's convention (D13).**
  `Π_{k=a}^{b} f(k)` with `b < a − 1` is `1/Π_{k=b+1}^{a−1} f(k)` (it was 1):
  `Π_{k=5}^{2} k = 1/12`, as in SymPy, in `product_over`, `eval` and
  `eval_decimal`; `b = a − 1` stays the empty product.  A closed form for a
  symbolic upper limit holds for every integer value the assumptions allow,
  or comes as `Piecewise((form, n ≥ h), (Product, True))`:
  `Π_{k=1}^{n}(2k − 1)` was `(2n)!/(2ⁿn!)`, `nan` at `n = −1` where the
  product is −1; it is `2ⁿΓ(n + 1/2)/√π` (and the factorial form for `n`
  declared non-negative).  Product hunt (3,352 cases × `n = −6…20`): 1,341
  wrong + 1,217 undefined values → 0.
- **`Max`/`Min` read their arguments as real:** `+∞` absorbs a `Max` and
  `±∞ + c` is `±∞` there (`Max(−3, ∞, y) = ∞`, `Min(y + ∞, y) = y`, SymPy:
  `oo`); an argument known not to be real turns these rules off.
  `W(±∞ + c)` and `W(c ± i∞)` take the values of `ln`.
- **Orthogonal polynomials at negative integer degrees** take the values of
  their defining functions (SymPy's conventions): `P_{−m} = P_{m−1}`, `T_{−m} =
  T_m`, `U_{−1} = 0`, `U_{−m} = −U_{m−2}`, `L_{−m}(x) = eˣL_{m−1}(−x)`,
  `P^μ_{−m} = P^μ_{m−1}`; the Jacobi, Gegenbauer and generalised Laguerre
  families are 0 there.  `assoc_legendre(n, m, x) = 0` only for an integer
  `m > n` (`P₀⁻¹(x) = √((1 − x)/(1 + x))` was 0).
- `Ex::gosper_sum` checks Gosper's closed form as `summation` does (a form
  that holds only for `n ≥ h` comes as a `Piecewise`; `Σ_{k=−1}^{n} C(k + 2,
  k)/2ᵏ` was `nan`).

### Fixed

- **Folds at a special argument need a finite other argument:** `Γ(s, ∞) =
  0`, `Γ(s, 0) = Γ(s)`, `γ(s, 0) = 0`, `γ(s, ∞) = Γ(s)`, `E_ν(∞) = 0`, `J_ν(±∞) =
  0` were applied at `zoo` and at unevaluated poles: `uppergamma(elliptic_k(
  besseli(0, 0)), ∞)` was 0 with `is_zero() = Some(true)`.  A `nan` argument
  makes a library function `nan`; a function left unevaluated at `zoo` has
  no value, so `0·Γ(zoo)`, `0·atan(zoo)`, `0·W(zoo)` are `nan` (were 0, as in
  SymPy).
- **A piecewise parameter is not a generic nonzero constant:** `0^y`,
  `δ(1/2, y)`, and as factors `H(y)`, `⌊y⌋`, `⌈y⌉`, `max(y, 0)` vanish on a
  region; series and limits treat them as undecided.  `series(sin(x)/(x +
  0^y), x)` was `x/0^y − …`, `limit(x/min(y, x, 5), x, 0)` was 0,
  `series(acosh(P₂(x))/(x² + H(y)), x, 0)` divided by `H(y)`: refused now.
  A series of `KroneckerDelta(x, y)` (a step in `x`) is refused (the value at
  `x = 0` was substituted).  L'Hôpital's rule and the series route never
  divide by an unproved zero: `limit(1/besselj(−1/2, π/2 + x), x, 0)` was
  `1/besselj(−1/2, π/2)` (`J_{−1/2}(π/2) = 0`).
- `e` and `exp(c)` are related in the exact zero test (an identity in
  `E^k` and `exp(k)` had `is_zero() = None`); `KroneckerDelta(1/2, n) = 0`
  for an integer `n`.
- **Transformed distributions** (`Distribution::transformed`,
  `RandomVariable::transform`): monotone maps that 0.55 refused are
  answered, each inverse proved real and continuous on the whole image:
  `ln X`, `ln(X + 1)`, `√X`, `X^(1/3)`, `atan X`, `asin X`, `asinh X`, `erf X`,
  maps with several real roots (`X² + X` on a positive support), and
  principal odd roots replaced by real roots (`sinh(X + 5)³` for a standard
  normal: `F(−1) = Φ(asinh(−1) − 5) = 2.0344·10⁻⁹`).  Hunt (3,080 seeds,
  quadrature oracles at two precisions): answered 972 → 2,074, timeouts
  271 → 0, 0 wrong.
- **Inequalities with huge sample values hung:** the sign chart of `exp(x³)
  ≥ 0` turned `≈ 10^434294481` into an exact rational; decimals are compared
  on their digits and exponents (transforming `U(0, 1)` by `exp((X −
  1/10)³)` took > 150 s, now 0.1 s).
- **Special functions off their real ranges:** `assoc_laguerre` with a
  negative-integer `α`, `hermite`/`laguerre` of complex arguments,
  `elliptic_f` of a complex `φ` (mpmath's convention), `rising_factorial`/
  `falling_factorial` of complex arguments, `betainc` with a shape `≤ 0`
  where the integral converges, `elliptic_pi` with a real `n > 1` and a
  non-real `m` (`elliptic_pi(E, I) = 0.3345818233 − 1.348376093i`), and
  `elliptic_k`/`elliptic_e` for real `m > 1` by the reciprocal-modulus
  transformation (`elliptic_e(10⁶⁰⁰) = 7.853981634e-301 + 1e300·i`; it was
  refused, and mpmath and SymPy give a wrong real part).  Hunt (1,500 cases,
  mpmath at 50/80 digits): 0 wrong.  Carlson's degree-5 series in every
  `R_F`/`R_D`/`R_J` cut the duplication steps about 3×: golden numeric
  operations −17% CPU.
- **Rational functions of `e^{λx}` (or `cˣ`) with a non-real rate:** the
  spiral antiderivative's joining constant is an exact integer part (it was
  read off an `f64` of the gap, which has no value at a pole and was refused
  beyond 10¹² turns): `∫ polylog(0, Chi(−3/4)ˣ) dx`, `∫ dx/(e^{(10⁻³⁰+i)x} −
  3)`, `∫₀³ e^{(1+i)x}/((e^{(1+i)x} − 2)(e^{(1+i)x} + 2i)) dx =
  −0.4811866230856852581606 − 0.2200400237803276724187i` (mpmath `quad`).
  `∫ e^{ix}/(e^{ix} − 3) dx` is `−i·ln(1 − e^{ix}/3)` (was `−i·ln(e^{ix} − 3)`,
  which jumps at `x = π`).
- **Series of `K(m)`, `E(m)`, `Π(n | m)` at `m → 0`** (DLMF 19.5.1–2): about
  580 golden series and 77 limits answered; series that gave up slowly since
  0.55 answer or refuse at once (`elliptic_e(x)·Ei(elliptic_pi(x, y))` 33 s →
  0.17 s).  Golden series timeouts 98 → 83, golden CPU −10.7%.
- `Σ_{k≥−1} C(k + 2, k)/2ᵏ = 8` (was kept); Gosper sums with a symbolic lower
  limit no longer carry a needless condition (`Σ_{k=m}^{n} k·k! = (n + 1)! −
  m!`); `Σ_{k≥2} k·xᵏ/3ᵏ` prints `3*x*(-x + 3)^(-2) - 1/3*x` again;
  `eval_decimal` of a long reversed formal `Product` gave 1.

### Known issues

- `0/Γ(zoo)` is 0 (undefined where `f` has no limit at `zoo`); `0/0^y` is 0.
- A piecewise leading coefficient of exponent 0 is refused although the
  limit is that coefficient (`limit(H(x + y), x, 0)`).
- `elliptic_pi(1/2 − i/3, 4 + i/10)` and `elliptic_e(10⁶⁰⁰ + i)` stay refused.
- Two series compositions are still slower than in 0.53
  (`gegenbauer(3/2, 0, 2/x)/Shi(elliptic_pi(x, π))`).

### Measured

- `tests/v36/` (0.49–0.56): 58 files.  nextest 14,826 tests (14 skipped),
  doctests 1,352 — run on a 64-core x86-64 machine.
- Rubi harness: 30,760 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,153 / 0 wrong / 64 undecided (56,016 / 201 in 0.55);
  `--negative-params` 115 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.55.0: no semver update required.
- Golden-output harness (200,000 random expressions × 31 operations):
  18,264 changes from 0.55 (12,664 from the folds at special arguments and
  negative-degree polynomials, 4,874 newly evaluable special functions, 651
  series and integrals, 48 series refused by the step and piecewise rules,
  9 interactions), each checked against mpmath or SymPy.
- Hunts: products 1,341 wrong + 1,217 undefined → 0; transformed
  distributions answered 972 → 2,074 (0 wrong); special functions 1,500
  cases 0 wrong; golden series timeouts 98 → 83, golden numeric CPU −17%.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s and
  4 GB limits, debug assertions as CI builds them): `fuzz_numdist`
  90,701,763 inputs, `fuzz_refine` 13,640,738, `fuzz_lambertw` 2,457,700,
  `fuzz_parser` 1,571,209, `fuzz_exact_matrix` 179,336, `fuzz_eigenvects`
  160,676, `fuzz_calculus` 41,605, `fuzz_evalf` 26,451, `fuzz_poly` 17,220,
  `fuzz_roundtrip` 17,314, `fuzz_simplify` 3,361, `fuzz_integrate` 986: 0
  crashes, 0 timeouts, 0 out-of-memory.

## [0.55.0] - 2026-10-15

Finite sums for every integer bound, per-part error bounds for powers and
exponentials, the float-threshold review of the applied domains, and the
leftovers of the solver and the integrator.  A finite sum's closed form now
holds for every integer value of a symbolic bound or comes with its
condition (`Σ_{k=0}^{n} C(n, k) = 2ⁿ` was `1/2` at `n = −1`; Karr hunt:
5,111 wrong values → 0), reversed limits follow Karr's convention as SymPy
does, and a small part of a complex value is no longer lost in the bound of
a large one (parts dropped at 10 digits 765 → 11 in a hunt).

### Breaking (behaviour)

- **Reversed limits of a finite sum follow Karr's convention (D12).**
  `Σ_{k=a}^{b} f(k)` with `b < a − 1` is `−Σ_{k=b+1}^{a−1} f(k)` (it was the
  empty sum 0): `Σ_{k=5}^{2} k = −7`, as in SymPy, in `summation`, `eval` and
  `eval_decimal`; `b = a − 1` stays the empty sum.  Products keep the empty
  product `1` for `hi < lo`.
- **A closed form for a symbolic upper limit holds for every integer value
  the assumptions allow, or comes with its condition (D12).**
  `Σ_{k=0}^{n} C(n, k)` was `2ⁿ` for every `n` (`1/2` at `n = −1`, where the
  sum is empty; SymPy returns `2**n`): now `Piecewise((2ⁿ, n ≥ 0), (Sum,
  True))` for a plain `n` and `2ⁿ` for `n` declared non-negative; likewise
  `Σ k·C(n, k)`, `Σ C(n, k)xᵏ = (1 + x)ⁿ`, `Σ_{k=1}^{n} C(n, k) = 2ⁿ − 1`, and
  Gosper's closed form of a term that vanishes by convention below the lower
  limit.  `eval` of such a formal `Sum` keeps it; `try_summation` refuses
  naming the condition.  Antidifferences (Faulhaber, rational functions,
  telescoping, geometric terms) and Gosper forms checked below the lower
  limit stay unconditional.  Hunt (4,073 sums × `n = −6…20`, exact partial
  sums): 5,111 wrong and 655 wrongly undefined values → 0.
- **Symbols pinned to a value in solving:** a parameter the assumptions pin
  (`n` even and prime, `z` declared zero) is substituted before solving:
  `x·(n − 2) = 0` is every `x` (was `[0]`), `(n − 2)x² + x − 1 = 0` gives `[1]`.
- **A root or constant equation holding an infinity is not claimed:**
  `x + chebyshev_t(2, y·∞) = 0` gave `[−chebyshev_t(2, y·∞)]` and `x + sin ∞ =
  0` gave `[−sin ∞]`; `e^{−y·∞} = 0` was "no solution" (0 for `re y > 0`).
  They are refused unless the expression is known finite.
- `Distribution::transformed` refuses a map whose inverse is not proved real
  and continuous on the whole image (`sinh(X + 5)³` for a normal `X`; it gave
  a complex density).

### Fixed

- **A proved-zero constant factor makes every value a root:** `x·euler_number(5)
  = 0` and `x·bernoulli(3) = 0` were refused (348 golden cases now "every
  value", checked by mpmath and DLMF).
- **Families not linear in `n` in a window are located exactly** (through a
  chain of monotone steps): `[sin(x²) = 1/2, −7 < x < 7]` gives its 32 roots,
  `cosh √x = 1/2` gives `{−π²/9}`, `cos(eˣ) = 1/2` its 349 roots in the window
  (0.54 left them as `ConditionSet`s; 0.53 listed some by extrapolation).
- An ODE initial-value fit needs a proof that the candidate solves the
  problem (`W₀(g·eᵍ) = g` for real `g ≥ −1`, or `check_ode_solution`); an
  undecided candidate is refused.
- `√x = y` with an imaginary `y` printed the condition `0 > 0 | …`:
  conditions are simplified.
- **Each part of a power, an exponential, `sin`, `cos`, `sinh`, `cosh` has
  its own error bound, and the precision search pursues a part that is 0
  within its ball.**  `(1 + 10⁻⁴⁵i)²`, `(1 + 10⁻⁴⁵i)^(1/3)`, `2^(10⁻⁴⁵i)`
  printed `1` at 10 digits; `cos(1 + 10⁻⁵⁰i)` printed `0.5403023059` (it is
  `0.5403023059 − 8.414709848e-51*i`); `exp(i(π/2 + 10⁻⁴⁵))` printed `i`
  (`−10⁻⁴⁵ + i`); `Ci(−69·10³⁰π)` printed `3.141592654*i` (`−2.128149205e-65 +
  3.141592654*i`); `eval_f64` returned the real part of each.  Hunt of 4,000
  constants next to the axes: parts dropped at 10 digits 765 → 11, real
  `f64`s returned for non-real values 592 → 6.
- `ln z` off the positive reals printed wrong digits of a small real part:
  `ln(1 + 10⁻¹⁵i)` gave `5.00000000000000000000000000063e-31` at 30 digits.
- A constant with a certified imaginary part below the digits counted as
  undecided rather than non-real: for a real `x`, `solve_as_set(x − √(2 +
  e⁻⁹⁰i))` returned that root (now `EmptySet`).
- `elliptic_pi(n, m)` is evaluated for `m > 1`, `n > 1` (limits from below,
  as mpmath and SymPy) and for non-real arguments in a half-plane, by
  Carlson's `R_J` over ℂ (657 new `eval_decimal(30)` values in the golden
  corpus, 0 wrong); `elliptic_pi(1/2, 2) = 1.532738349 − 2.104133396i`.
- `besselj(elliptic_k(besseli(0, 0)), ∞)` was built as 0 although `K(1) = ∞`.
- **Float evidence in the applied domains** (127 comparisons in stats,
  optimisation, SOS, robotics, quaternions and the code generators
  classified): `Distribution::transformed` accepted `solve`'s principal
  inverse after a sampled check: `(X − 1/10)³` for `X ~ Uniform(0, 1)` had the
  density `−26.457 − 45.824i` at `y = −1/2000` (truly `52.913`); the inverse
  must now be proved real and continuous on the whole image.  Order
  statistics of a finite parent ordered values by their `f64`s: the minimum
  of two draws from `{1 + 10⁻²⁰: ½, 1: ½}` put `3/4` on `1 + 10⁻²⁰` (truly
  `1/4`).  `Binomial(2⁵³ + 1, p).quantile_f64` was computed for `n = 2⁵³`.
- **Integration:** `∫₀¹ dx/(e^{(1+10⁻²⁰i)x} − 2)` (`−0.6654466341020272668 −
  1.5707963267948966192i`), `∫₀¹ dx/(e^{(1+i)x} − 2)` and other rational
  functions of an exponential with a complex rate were refused: the
  antiderivative is now continuous on the real line (logarithms rewritten on
  each side of `|u| = |r|`, joined by an exact `2πi·m`).  Cut crossings of a
  polynomial argument are located exactly (`∫₋₂¹ ln(x² + (1+i)x − 1) dx`).
  `Heaviside(cos(…))` integrals at `10¹⁰⁰` took 10–21 s and failed; now ≤ 0.6 s.
- `series(elliptic_pi(x, m), x, 0, n)` has a rule (`Π(n | m) = Σ nʲJⱼ(m)`):
  the series that 0.54 made slow (`elliptic_pi(x·y, x + √2)` 6.6 s) answer in
  under 0.7 s.
- `is_convergent` agrees with `summation` for a term whose geometric ratio
  the assumptions bound (`(1/(a + 1))ᵏ` with `a > 0`: `Some(true)`); a ratio
  written as a division (`/2^k`) takes the same route as `(1/2)^k`.

### Known issues

- Products keep the empty product `1` for `hi < lo` while closed forms of
  `Π a^{f(k)}` follow Karr's convention (a decision pending).
- `transformed` refuses `ln x`, `√x`, `x^(1/3)` maps (as in 0.54).
- Some series of functions of `elliptic_pi` take longer before giving up
  (`elliptic_e(x)·Ei(elliptic_pi(x, y))` 0.14 → 33 s).
- `elliptic_e` at a parameter of modulus `~10⁶⁰⁰` still takes about 16 s
  in a debug build (fuzz `fuzz_evalf` slow unit, as in 0.54).

### Measured

- `tests/v36/` (0.49–0.55): 53 files.  nextest 14,788 tests (14 skipped),
  doctests 1,352 — run on a 64-core x86-64 machine.
- Rubi harness: 30,760 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,016 / 0 wrong / 201; `--negative-params` 115 real_verified,
  0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.54.0: no semver update required.
- Golden-output harness (200,000 random expressions × 31 operations): 4,265
  changes from 0.54 (3,044 from per-part bounds and the new `elliptic_pi`
  values, 1,068 in `solve`/`solve_set`, 153 series and limits), each checked
  against mpmath or SymPy.
- Hunts: Karr sum hunt 5,111 wrong values → 0; constants next to the axes:
  dropped parts 765 → 11; transformed distributions: 3 wrong classes → 0;
  definite integrals of spiral exponentials: answered, 0 wrong.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s and
  4 GB limits, debug assertions as CI builds them): `fuzz_numdist`
  91,263,084 inputs, `fuzz_refine` 12,167,669, `fuzz_lambertw` 2,407,207,
  `fuzz_parser` 1,692,637, `fuzz_exact_matrix` 180,476, `fuzz_eigenvects`
  162,032, `fuzz_calculus` 40,270, `fuzz_roundtrip` 19,307, `fuzz_poly`
  16,829, `fuzz_evalf` 15,410, `fuzz_simplify` 3,423, `fuzz_integrate`
  1,947: 0 crashes, 0 out-of-memory, the one slow unit above.

## [0.54.0] - 2026-10-15

The values of special functions at infinity, symbols pinned to one value,
parts of complex values on branch cuts, constants the evaluator could not
decide, and the float-threshold review of the solvers, sets and API layer.
Every function of the table now has its values at `±∞` and `±i∞` (so `0·f`
is `nan` exactly where `f` is infinite); a symbol declared even and prime is
2; `im(expint(1, −160))` is `−π` (it printed `0` at every precision); 7,713
constants that were refused now evaluate (elliptic integrals above 1,
non-integer degrees, half-integer `bessely`); infinite sums with a symbolic
ratio return their closed form under its exact convergence condition; and
periodic solution families far from the origin are listed from exact index
ranges (`solve_as_set(sin(x − 10²⁰)) ∩ [0, 10]` was empty).

### Breaking (behaviour)

- **A symbol whose assumptions pin it to one value is that value.**  An even
  prime is 2, a symbol declared `zero` (or `nonnegative` and not `positive`) is
  0, a positive integer that is neither prime nor composite is 1.  Expressions
  in such symbols have the properties of their value (`(n − 2).is_zero()` is
  `Some(true)`, `sign(n − 2)` is 0) and the zero tests substitute it: for an
  even prime `n`, `(⌈n⌉ − n)/(n − 2)` and `(x + 3)(n² − 4)/((n² − 4)(y + 1))`
  are `nan` (were `0` and `(x + 3)/(y + 1)`; SymPy 1.14 gives the old
  answers); `z/z` is `nan` for `z` declared zero.  New implications:
  `nonnegative ∧ ¬positive → zero`, `nonpositive ∧ ¬negative → zero`, `integer ∧
  positive ∧ ¬prime ∧ ¬composite → odd`.  Zero-test hunter: 82 wrong → 0.
- **Infinite sums with a symbolic ratio return their closed form under its
  exact convergence condition:** `Σ_{k≥1} xᵏ/k²` is `Piecewise((polylog(2, x),
  |x| ≤ 1), (Sum(…), True))`, `Σ xᵏ/k` has `|x| ≤ 1 ∧ x ≠ 1`, `Σ P(k)xᵏ` has
  `|x| < 1`; when the assumptions on `x` decide the condition, the decided
  branch (SymPy keeps the `Piecewise` even then).  They stayed `Sum`.
- `Σ_{k≥0} C(k + c, c)·xᵏ` with an integer `c` of unknown sign is a
  `Piecewise` on `c ≥ 0` (`C(k + c, c) = 0` for a negative `c`; the closed form
  `(1 − x)^(−c−1)` was returned for every `c`: `1/4` at `c = −3`, `x = 1/2`, where
  the sum is 0).
- `compile` refuses a constant that is now known not to be real (629 golden
  cases that returned NaN at run time).

### Fixed

- **Every function of the table has its values at `±∞` and `±i∞` when built**,
  so `0·f` is `nan` where `f` is infinite and stays 0 where it is finite:
  `0·besselj(1, i∞)` was 0 (`J₁(i∞) = i∞`), `solve(x·hermite(1, ∞))` gave `[0]`,
  `x·elliptic_f(0, ∞)` was refused (`F(0 | m) = 0`: every `x`),
  `euler_number(5)/elliptic_pi(−∞, π⁴)` was 0 (`0/0`), and `eval` expanded closed
  forms at `∞` (`legendre(3, ∞)`, `laguerre(2, ∞)` gave `nan`).  Orthogonal
  polynomials by the sign of the leading coefficient and the parity of the
  degree, Bessel functions at `±i∞` (`J_n(±i∞) = (±i)ⁿ∞`), `Γ(±i∞) = 0`,
  `ψ(±i∞) = ∞ ± iπ/2`, `W(−∞) = ∞ + iπ`, `Ci(−∞) = iπ`, `Ei(±i∞) = ±iπ`,
  `Li_s(∞)`, `F(φ | ±∞) = 0`, `Π(n | ±∞) = 0` when the other argument is known
  not to be 1, rising factorials and binomials at infinity, and more (DLMF;
  mpmath at `|x| = 10³, 10⁶`; 1,364 applications audited).  A function with no
  finite value there (`erfinv(∞)`, `ζ(i∞)`, `hermite(n, ∞)` of a symbolic
  degree) makes `0·f` `nan`.  `(i∞).is_finite()` was `None` (now `Some(false)`).
  `∫ besselj(1, x·∞) dx` was 0; it stays unevaluated.
- **Special functions on their branch cuts: each part has its own error
  bound, and an imaginary part is no longer certified 0 where it is not.**  On
  the negative axis the asymptotic expansion of `Γ(a, z)` is a real sum whose
  `∓iπ` sits inside the remainder bound: `im(expint(1, −160))` and
  `im(uppergamma(0, −160))` were `0` at 10, 16 and 30 digits (`−π`),
  `im(expint(2, −530))` `0` (`−530π`), and `eval_f64(expint(1, −160))` returned the
  real part.  `Im E_n(−x) = −πx^(n−1)/(n−1)!`, `Im Γ(−m, −x) = (−1)^(m+1)π/m!`,
  `Chi(−x) = Chi(x) + iπ`, `Ci(−x) = Ci(x) + iπ`, `K_n(−x) = (−1)ⁿK_n(x) −
  iπI_n(x)`, and `erf`/`erfc`/`erfi` of imaginary arguments are computed part by
  part.  `Chi(−200)` printed only its real part, `besselk(0, −200)` only its
  imaginary part, `erfc(10i)` dropped its real part `1`.  Hunts of 8,000
  constants: wrong outputs 121 → 0, parts dropped at 10 digits 667 → 11.
- **Decisions on `f64` thresholds in `evalf`** (63 classified, 13 removed):
  `polygamma(1 + 10⁻²⁰, 2)` was `ψ′(2)` (refused now: the order must be an exact
  integer), `Sum(k^k, (k, 1, 3 − e⁻¹⁰⁰))` was `32` (refused: a bound must be
  proved an integer), `besselj(e⁻¹⁰⁰, 0)` was `1` (now `0`), `besselk(1/2 + 10⁻³⁰,
  60 + 5i)` printed `K_{1/2}`'s value at 40 digits.  `∫₀¹ |x² − 1/4 − i·e⁻¹⁰⁰| dx`
  was integrated as if the argument were real (refused now).
- **Float evidence in the solvers, sets, inequalities, the API layer and
  `nroots`** (66 comparisons, 26 removed): `solve_as_set(sin(x − 10²⁰)) ∩ [0, 10]`
  was `EmptySet` (three members), `sin(x − 10²⁰) > 0` was every real `x`,
  `tan(sin x − 10²⁰) = 1` for a real `x` was "no solution", `cos(x + 10²⁵) ≥ 1/2`
  was `EmptySet`, `solve_as_set(sin(x)/(x − 2·10¹³π))` kept the pole: index
  ranges were `f64` values cast with `as i64`.  `reduce_inequalities([sin(x²) =
  1/2, −7 < x < 7])` listed 24 of 32 roots (families not linear in `n` are left
  as the `ConditionSet` in the window).  `nroots((x − 1)((x − 1)² + 10⁻¹⁴))` was
  `1, 1, 1` (`1`, `1 ± 10⁻⁷i`).  `(x − 1)(x − 1 − e⁻⁷⁰) < 0` was `EmptySet` (now
  refused).  `(x − e⁻³⁰).check_solution(x, 0)` was `Some(true)`, `(2 +
  i·e⁻³⁰).compare_numeric(1)` was `Greater`.  `sin x ≥ 1 + e⁻⁷⁰` is `EmptySet`
  (refused); `solve_as_set((4 − x)·x^(y + i))` is `{4} ∪ (ConditionSet(x, re(y) >
  0) ∩ {0})`.
- **7,713 constants that were refused now evaluate** (from the solver's list
  of undecidable constants, by frequency): `elliptic_k`, `elliptic_e` for `m > 1`
  and non-real `m` (`K(2) = 1.311 − 1.311i`, the limit from below, as mpmath and
  SymPy), `elliptic_f` where it is not real, `bessely` of a non-integer order at
  small arguments (`bessely(1/2, 2)`, so `x·bessely(1/2, 2) = 0` solves to
  `[0]`), the orthogonal polynomials of a non-integer degree by their
  hypergeometric definitions (SymPy 1.14 gets `jacobi(1/2, 1, 2, 1/3)` wrong: 1;
  the value is 0.8174), `factorial2` of a non-integer, `partition_count(n) = 0`
  for negative `n`, `stirling1/2(n, k < 0) = 0`.  Undecidable constants in the
  golden harness's `solve`: 8,394 → 6,603.  Hunts against mpmath: 3,800 values
  and 858 sums, 0 wrong.
- **Numeric integration:** `integrate_numeric(exp(2x^(1/1000) − x^(1/999) −
  10⁵), 0, ∞)` was `0.0` (the exponent peaks at 3.9·10²⁹⁷: now refused), and
  `∫₁^∞ x⁻²e^{x^(1/100)} dx` was `2.7460` (divergent): the quadrature looks as
  far as the integrand's terms cross over, including close powers.
  `integrate_numeric` no longer reads a run whose every node gave 0 as a zero
  integral (`∫₀^{10³⁰⁰} e^{−1000} dx` is `5.0759588975494566e-135`, was 0).
  Moment generating and characteristic functions with a narrow peak evaluate
  to any precision (`Weibull(6·10⁻⁶, 31/2).mgf(50000/3).eval_decimal(30)` =
  `1.10152349390803128596400171594`; the Weibull characteristic function of
  0.53's known issue is `0.9819966581396259 − 0.18656816299727325i`).
  Definite integrals across an exact cut crossing of a linear argument are
  evaluated: `∫₀¹ ln((1 + i)x − 1 − i/2) dx` = `−0.58099697944823198508 −
  0.24614311400238211447i` (refused in 0.53, wrong in 0.52).
- `binomial(n, k)` in the Python printer follows the same convention as
  `compile` (`C(−2, −4) = 0`, `C(−3, 2) = 6`; SciPy's `binom` gives `nan`).
- An elliptic integral whose parameter is infinite only to the working
  precision is retried at a higher precision: `elliptic_k(1/(sin(1 +
  10⁻⁶⁰) − sin 1))` reported "Carlson R_F did not converge" at 16 and 30
  digits (found by fuzzing the merged changes before release).

### Known issues

- `elliptic_pi` off its real range is still refused (a complex Carlson
  `R_J` is needed); `assoc_laguerre` with a negative-integer `α`,
  `hermite`/`laguerre` of complex arguments, `rising_factorial` of complex
  arguments and `betainc` with `a` or `b ≤ 0` stay refused.
- A few `series` calls on these newly evaluable functions take longer before
  refusing (`series(elliptic_pi(x·y, x + √2), x, 0, 4)`: 1.7 s → 6.6 s).
- `elliptic_k`/`elliptic_e` at a parameter of modulus `~10⁶⁰⁰` take about
  0.6 s (the complex duplication; the reciprocal-modulus transformation is
  planned).

### Measured

- `tests/v36/` (0.49–0.54): 48 files.  nextest 14,751 tests (14 skipped),
  doctests 1,352 — run on a 64-core x86-64 machine.
- Rubi harness: 30,760 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,016 / 0 wrong / 201 undecided (56,013 / 204 in 0.53);
  `--negative-params` 115 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.53.0: no semver update required.
- Golden-output harness (200,000 random expressions × 31 operations):
  28,013 changes from 0.53, each traced to a fix above (21,587 from the
  newly evaluable constants, 6,405 from the values at infinity and pinned
  symbols) and checked against mpmath or SymPy.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s
  and 4 GB limits, debug assertions as CI builds them) on the release code:
  `fuzz_numdist` 91,125,583 inputs, `fuzz_refine` 13,775,971,
  `fuzz_lambertw` 2,419,689, `fuzz_parser` 1,509,475, `fuzz_exact_matrix`
  181,809, `fuzz_eigenvects` 160,066, `fuzz_calculus` 42,768,
  `fuzz_roundtrip` 21,928, `fuzz_poly` 17,639, `fuzz_evalf` 15,285,
  `fuzz_simplify` 4,706, `fuzz_integrate` 2,057: 0 crashes, 0
  out-of-memory, one slow unit (above).  The campaign on the merged changes
  found four inputs where an elliptic integral of a parameter infinite only
  to the working precision failed (fixed above).

## [0.53.0] - 2026-10-15

The silent wrong answers left after 0.52, and the open conventions decided
with one rule: an answer is a claim, and a claim must hold for every value it
covers.  A root that holds only for some values of a parameter now comes with
its exact condition (`solve_as_set`) instead of being returned as if it always
held (829 wrong of 16,000 radical equations → 0); undefined values are no
longer folded away (`0·besseli(1, −∞)`, `cancel` of `0/(sin²x + cos²x − 1)`);
a review of the 129 decisions the calculus code made by comparing floats with
thresholds found five wrong definite integrals; an `f64` quadrature over an
infinite range is trusted only where the integrand is proved to decay; and a
non-real value is never printed or returned as its real part.

### Breaking (behaviour)

- **A root that holds only for some values of the parameters is refused by
  `solve` and given with its exact condition by `solve_as_set`.**  `√x = y`
  is `{y²} ∩ ConditionSet(x, re(y) > 0 | re(y) = 0 & im(y) ≥ 0)`, or
  `ConditionSet(x, y ≥ 0) ∩ {y²}` for a real `y` (`{9}` at `y = 3`, `EmptySet`
  at `y = −1`); SymPy 1.14 gives `[y**2]`, wrong at `y = −1`, and 0.51–0.52
  gave the `ConditionSet` of the equation.  A `ConditionSet` whose condition
  does not involve its variable is every value when the condition holds and
  nothing otherwise.  The same applies to the other principal powers and the
  roots of `t = x^(1/L)`, to `ln x = y` (`−π < im y ≤ π`; `[e^y]` was wrong at
  `y = 4i`), to `asin`/`acos`/`atan`/`acosh` with a real parameter, to `W(2x)
  = y` (`y ≥ −1`) and to `x^c = 0` (`re c > 0`).  For a real (positive,
  integer, …) unknown, a root whose membership can fail on a set of positive
  measure is refused: `x² = y` for real `x`, `y` gave `[±√y]`; `solve_as_set`
  gives `{±√y} ∩ ConditionSet(x, y ≥ 0)`.  A root that fails only on a set of
  measure zero is kept (the generic convention of denominators).  Radical
  hunt (16,000 solves): wrong-domain answers 829 → 0.
- **A constant factor of a product must be proved nonzero** before the other
  factors' roots are claimed: `δ(i)·x = 0` gave `[0]`, and so did
  `x·euler_number(5)`, whose factor is 0.  Constants the evaluator cannot
  decide (`x·bessely(1/2, 2)`) are now refused; deciding more of them is
  planned.
- **A quotient whose denominator vanishes identically is `nan` in every
  operation.**  `cancel` treats `sin x` and `cos x` as independent unknowns:
  `cancel(((x + 1)² − x² − 2x − 1)/(sin²x + cos²x − 1))` was `0` (SymPy 1.14
  too), while `ratsimp`, `simplify` and `expand` gave `nan`.  A denominator
  that `cancel` divides out and that holds a function is decided first: zero
  by an identity → `nan`, undecided → the input unchanged.  The constructors
  know `exp(c·ln g) = g^c` and `ln(g^c) = c·ln g` for a positive `g`, so
  `(⌈n⌉ − n)/(e^{ln p} − p + cosh²x − sinh²x − 1)` (was `0`, with `is_zero() =
  Some(true)`) and `T/T` for `T = sin²x + cos²x − 1` (was `1`) are `nan`.
  Zero-test hunts: 373 wrong → 82 (all of them a symbol declared even and
  prime, see below).
- **A non-real value is never printed or returned as its real part.**
  `eval_decimal` and `eval_complex64` drop a part only when its error ball
  contains 0: `Chi(−60).eval_decimal(10)` was `9.68091107e23` (now
  `9.68091107e23 + 3.141592654*i`, as SymPy's `N`), `10^30 + I` was `1e30`.
  `eval_f64` returns `ComputationFailed` for a value with a certified nonzero
  imaginary part (it returned the real part), and `compile`/`to_rust_fn`/
  `to_c_fn` refuse such a constant as they refused `asin(2)`.  Hunt of 3,000
  constants: parts dropped at 10 digits 170 → 41 (the rest have a joint
  error bound, see below), real `f64`s returned for non-real values 73 → 22.
- **`binomial(n, k) = 0` for a negative integer `k`, for every `n`**
  (Graham–Knuth–Patashnik; SymPy 1.14): Pascal's rule then holds for all
  integers, the symmetry `C(n, k) = C(n, n − k)` only for `n ≥ 0`.
  `binomial(−2, −4)` was kept by `eval` and `3` numerically, `binomial(−7, −9)`
  was `28`, and `Σ_{k≥0} C(k − 3, −3)/2ᵏ` was `1/4`; all are 0.
- **`is_finite` is a statement about every point**, the pole detector: for a
  real `x`, `1/x`, `x⁻²`, `tan x`, `ln x`, `1/(x − 1)`, `Γ(x)`, `e^{1/x}` and
  `1/sin x` had `is_finite() = Some(true)` and now give `None` (unless the
  assumptions exclude the pole: `1/p` for a positive `p` stays finite).
  Realness, sign and integrality keep reading the points where the
  expression is defined: `(1/x).is_real()` is `Some(true)` for a real `x`.

### Fixed

- **Values of library functions at `−∞` are folded when built**, so
  `0·f(−∞)` is `nan`: `0·besseli(1, −∞)`, `0·besselk(1, −∞)`,
  `0·expint(1, −∞)`, `0·uppergamma(2, −∞)`, `0·elliptic_e(±∞)` and
  `0·Chi(−∞)` were 0.  The values follow the principal branches `evalf`
  uses: `I_n(−∞) = (−1)ⁿ∞`, `I_{k+1/2}(−∞) = (−1)ᵏ·i∞`, `K_ν(−∞) = −i∞`,
  `E₁(−∞) = −∞ − iπ`, `Γ(n, −∞) = (−1)^{n−1}∞`, `Γ(k + 1/2, −∞) = Γ(k +
  1/2) ∓ i∞` (`uppergamma(1/2, −∞) = √π − i∞` again; unevaluated in 0.52),
  `γ(n, −∞) = (−1)ⁿ∞`, `E(−∞) = ∞`, `Chi(−∞) = ∞ + iπ`, `zoo` where the
  direction is off the axes; also `fresnels(±∞) = fresnelc(±∞) = ±1/2`,
  `lowergamma(s, ∞) = Γ(s)`, `dirichlet_eta(∞) = 1` when built.  `0·f` and
  `0/f` are `nan` for such a function left unevaluated at `±∞`
  (`airyaiprime(−∞)`), and `0·DiracDelta(I)`, `0·Heaviside(1 + I)` are `nan`.
  Hunt of 520 functions at `±∞`: 23 wrong → 0.
- **Definite integrals no longer decided by `f64` thresholds** (the review of
  the 129 float comparisons of the calculus code: 22 removed, every kept one
  commented).  Wrong in 0.52, now refused or right:
  `∫₀^∞ (ln(x+1)/(x²+1) + e⁻⁶⁰·ln(x+1)/(x+2)) dx` was `1.46036…` (it
  diverges: a `ln²` coefficient `e⁻⁶⁰/2` counted as 0);
  `∫₀¹ ln((1+i)x − 1 − i/2) dx` was `−2.1518 − 1.8169i` (true `−0.5810 −
  0.2461i`; the cut crossing at a sample point was skipped; likewise `√` and
  `1/√`); `∫₀² e^{(1+i)x}/(x − 1 + 10⁻¹⁴i) dx` was the value with the pole on
  the other side of the axis; `∫₀² dx/(x − 1 − i·e⁻⁵⁰)` was `Divergent`
  (true `iπ`: a pole with an imaginary part below the printed digits was taken
  as real); `∫ sign((x−1)(x−1−10⁻¹⁵)) dx` missed the interval between the
  roots.  `Ei(u) − ln u` (and `Ci`, `Chi`) does not jump across the cut: 28
  integrals of the D14 sweep that 0.52 refused now evaluate.
- **An `f64` quadrature over an infinite range is trusted only where the
  integrand is known to decay.**  `∫₁^∞ x⁻²e^{x/10⁷⁰⁰} dx` was `1` and
  `∫₀^∞ e^{−x}e^{x²/10¹⁴⁰⁰ − 10¹⁰} dx` was `0`; both diverge.  The integrand's
  constants must lie within the reach of the far-tail samples, and the exact
  limit of `x·f(x)` at the end must be 0 when a sample measured nothing.
  `eval_f64` of `∫₀¹ sin(10⁶x)e^{−10⁸(x−½)²} dx` was `−1.9·10⁻²⁸` (true
  below `10⁻¹⁰⁸⁹`): a quadrature none of whose nodes saw a value that did not
  underflow is refused.
- **The stats refusals since 0.49 are answered again:** the mgf and
  characteristic function of `Weibull(6·10⁻⁶, 31/2)` at `50000/3`
  (`1.1015234939080316`, `0.9953023726429218 + 0.0965116910974865i`), the mgf
  of `Weibull(8·10⁶/7, 15/2)` at `−7/(4·10⁷)` (`0.829187505465502`), and
  `NegativeBinomial(9, 10⁻¹⁸).quantile_f64(0.5)` = `8.668951184370373·10¹⁸`
  (mpmath at 30/60 digits).  `exp` of an argument far below the exponent
  range has an error bound whatever its radius; the bound of
  `betainc_regularized` knows `B(8.7·10¹⁸, 9)` closely.  A quadrature that
  cannot resolve an oscillation refuses at once (a Weibull characteristic
  function hung 11 s, now refused in 1.4 s; `∫₀^∞ cos(5·10⁷x)e^{−x} dx` is
  evaluated from its closed form).
- `cos(3x + 1)² + cos(3x + 1) − 6 = 0` for a real `x`: no solution (refused);
  `f^c = 0` for a symbolic `c`: `[0]` when `re c > 0` is decided; the "no
  solution" reason no longer says "no real solutions" for a complex unknown.
- **Lambert W with the unknown inside and outside:** `C1·e^{W(2/C1)} = 2` →
  `[2/e]`, `C1 − W(e^{C1}) = 3` → `[3 + e³]` (were refused), so initial values
  on Lambert-W ODE families are fitted: `y′ = (3y − x)/(x + y)`, `y(1) = 3` →
  `x + 2e^{W(ex) − 1}` (mpmath `odefun`: `y(2) = 4.909466435122129…`); all 27
  such IVPs of the ODE hunter.
- `(−b)^n` for an exact integer `n` beyond `i32` is `(−1)ⁿ·bⁿ`: it went
  through `exp(n·Log(−b))` and kept a rounding-noise imaginary part as exact.
- `Ex::equals`' sampling and the zero test's sample points are seeded from
  structure (sort keys, symbol names), no longer from internal ids: the
  verdicts no longer depend on the order in which symbols were created.
- `ConditionSet(x, True)` simplifies to the domain of `x`.

### Changed

- Definite integrals over a range in `[0, ∞)` whose antiderivative has
  arguments built from `x^q` and `ln x` are known not to cross a branch cut
  without sampling: `∫₁^∞ x^(−3/4)/(1 + x²) dx` takes 37 ms (206 ms in 0.52;
  the certified sampling of the float-evidence review had made it 338 ms).

### Known issues

- A symbol declared even and prime is not known to be 2: `(⌈n⌉ − n)/(n − 2)` is
  `0`.
- `Chi(−x)`, `Eₙ(−x)`, `Γ(0, −x)` and `besselk(0, −x)` for `|x| ≳ 127` still
  drop their O(1) imaginary part at 10 or 16 digits (a joint error bound of
  both parts); `im(expint(1, −160))` prints `0` (true `−π`).

### Measured

- `tests/v36/` (0.49–0.53): 43 files.  nextest 14,703 tests (14 skipped),
  doctests 1,352 — run on a 64-core x86-64 machine.
- Rubi harness: 30,760 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,013 / 0 wrong / 204 undecided; `--negative-params` 115
  real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.52.0: no semver update required.
- Golden-output harness (200,000 random expressions × 31 operations): 8,626
  changes from 0.52, each traced to a fix above and reviewed against mpmath
  or SymPy (6,737 in `solve`/`solve_set`: conditional roots, constant
  factors, reason texts; 1,459 from values at `−∞` and undefined quotients;
  380 from the binomial convention and printed parts).
- Hunts: radical equations 829 wrong-domain roots → 0; zero tests 373 → 82;
  functions at `±∞` 23 → 0; constants with huge and O(1) parts: dropped
  parts at 10 digits 170 → 41; definite integrals: 5 wrong classes → 0 and
  28 D14 integrals answered; stats refusals of 0.48: answered again.
- Replay of the `fuzz_calculus` corpus (2,664 inputs): 114 s on 0.52 → 78 s.

## [0.52.0] - 2026-10-15

The remaining findings of the 0.51 regression sweeps.  Exact powers with
huge exponents were truncated to 32 bits (`2^4294967297 − 2` was called
zero), `evalf`'s route for complex powers left its own rounding out of the
error bound (real powers of roots of unity were called non-real: 1,505
wrong in a hunt → 0), and the values of library functions at infinity were
folded only by `eval`, so `0/besselj(1, ∞)` was 0.  Limits that 0.50's
stricter zero test had stopped answering are answered again by exact
rewrites, definite integrals with a pole at an irrational root of a
polynomial denominator diverge at once instead of after minutes, and a
formal integral whose quadrature refuses is evaluated from its closed form.
The solvers take the natural domain: the poles of `tan` are not roots, and
an equation `c = 0` for a constant `c` not proved nonzero is refused
instead of answered "no solution".

### Breaking (behaviour)

- **The poles of `tan` are not roots.**  An expression is undefined where a
  part of it is (`tan u` at `cos u = 0`, `tanh u` at `cosh u = 0`, a negative
  power of a vanishing part), even when the evaluator writes the substituted
  whole as a number (`cos(3π/2)/(tan(−π/2) − 2) = 0·(1/zoo) = 0`).
  `solve_as_set(1/tan(x))` was `{nπ + π/2}` (now `EmptySet`, as SymPy 1.14's
  `solveset`), `cos(3x)/(tan(−x) − 2)` listed `π/2 + nπ` (now `{π/6 + nπ} ∪
  {5π/6 + nπ}`), `solve` of it was refused ("cannot decide whether
  2*atan(-1) is a pole") and now gives `[π/6, −π/6]`; `reduce_inequalities`
  excluded the poles since 0.50, so the answers now agree.  `cot x = cos
  x/sin x` keeps its roots; `acot z` and `acoth z` (written `atan(1/z)`,
  `atanh(1/z)`) are defined at `z = 0`.
- **Unions of real intervals are ordered ascending** (by their lower ends):
  `(−∞, −2) ∪ (2, ∞)`, `(0, 1) ∪ [2, 3]`, `(−√3, −√2) ∪ (√2, √3)`.  The
  order was the sort key's (`(2, oo) ∪ (-oo, -2)`) for unions built by the
  constructors, while `simplify` and the solvers built ascending raw unions
  that were not `==` to the canonical union of the same parts (`(0, 1) ∪ [2,
  3]` and its JSON round trip compared unequal).  Every union now goes
  through the canonical constructor; the display of solution sets changes.
- **`c = 0` for a constant `c` is "no solution" only when `c` is proved
  nonzero.**  `solve` refuses and `solve_as_set` returns a `ConditionSet`
  when the zero test of the constant is undecided or the constant has no
  value: `DiracDelta(I) = 0` and `1/max(Γ(1/3)Γ(2/3) − 2π/√3, 0) = 0` were
  "no solution"/`EmptySet`.  In the golden-output harness this changes
  14,413 answers, nearly all constants for which `is_zero()` is `None` too
  (`erfinv(3)`, `chebyshev_t(−1/2, …)` of values outside the domain, `nan`).

### Fixed

- **Exact powers with exponents beyond 32 bits are no longer truncated.**
  The minimal polynomial of `r^n` cast `n` with `as u32`: `2^(2³² + 1)`
  became `2¹`, so `2^4294967297 − 2` had `is_zero() = Some(true)`,
  `2^4294967297 > 2` evaluated to `False`, `3^4294967296 − 1` was zero and
  `3^(2⁴⁰) − 1` not positive (also in 0.48).  Exact powers are formed only
  below 2¹⁶ bits with checked conversions; beyond, the exact test leaves the
  decision to the other deciders (often open).  The same bound removes
  hangs: `1000000007^1000000007 − 2` (`is_positive`) and `(10⁻⁶)^2000000016·(1
  + i)` (`is_real`) did not return within 15 s.
- **Real powers of roots of unity are not called non-real.**  `evalf` forms
  `b^x` as `exp(x·Log b)` and counted that route as exact for an exact base
  and exponent, so the rounding of `8π` in `(−1)^(8 + 2i) = e^(−2π)` became
  a certified imaginary part: `is_real()` was `Some(false)` (also `(−1)^(6 +
  2i)`, `i^(16 + 4i)`, `ln((−1)^(100 + i)) = −π`), and `ln((−1)^(−7 +
  5i/2))` had the wrong sign of `πi`.  The route's rounding is now part of
  its bound.  Hunts of 18,000 such powers: 1,505 wrong → 0.
- **Values of library functions at `±∞` are folded when built.**  Only
  `eval` folded them, and the canonical `0·x = 0` came first:
  `0/besselj(1, ∞)`, `0/airyai(∞)`, `0/elliptic_k(∞)`, `0/expint(2, ∞)` were
  0, and so were `0·airybi(∞)`, `0·Chi(∞)`, `0·erfi(−∞)`, `0·besseli(1, ∞)`
  (all `nan`).  `J_ν`, `Y_ν` at `±∞`, `K_ν`, `E_ν`, `Γ(s, ·)` at `+∞`, `Ai`,
  `K(m)` at `±∞` fold to 0; `Bi`, `Bi′`, `Chi` at `+∞`, `erfi`, `Shi` at
  `±∞` and `I_ν` at `+∞` to `±∞`; `W_k(0) = −∞` for a branch `k ≠ 0`, so
  `x·W₁(x)` at `x = 0` is `nan` (was 0).  `expint(0, −∞)`, `uppergamma(1,
  −∞)` and `uppergamma(2, −∞)` were `nan` (their closed forms evaluated at
  an infinite argument) and stay unevaluated.
- `acos(cos(77π/80))`, `asec(sec(10π/18))` fold again (`77π/80`, `5π/9`;
  since 0.50 `eval` rewrote the argument to `−cos(3π/80)` first and the
  result stayed `acos(−cos(3π/80))`): `acos(−u) = π − acos(u)` when `acos(u)`
  folds.
- **Limits refused since 0.50 are answered again.**  The leading
  coefficients of difference quotients at the cuts of inverse functions
  compare a value with its logarithmic form, zeros the canonical form does
  not show: `limit(x/(acos(−2 + ix) − acos(−2)), x, 0, +) = −√3` needs
  `−i·ln(√3 + 2) − acos(−2) + π = 0`.  Logarithms and radicals of constants
  on an axis are written by their principal values, logarithms of positive
  reals whose product is 1 cancel, `atan z + atan(1/z) = ±π/2` by the sign
  of `Re z`, `√(e^z) = e^{z/2}` for `|Im z| < π`, and a Gruntz coefficient
  `ω·k` is decided by `k`.  39 limits of the cut hunter and 5 others that
  0.48 answered and 0.50–0.51 refused (`limit(asinh(e^i·x + e^i) − x, x,
  −∞) = −i + ∞`, `limit(Γ(x)·tanh(ix + x²/2), x, ∞) = ∞`) are answered.
- `limit(x·besselj(0, acos(π)), x, ∞)` is `∞` again (refused since 0.49):
  `J_n(iy) = iⁿ I_n(y)` decides the realness of Bessel functions of integer
  order at imaginary arguments.
- Series that took 14–20 s before refusing answer or refuse at once:
  `tanh` at a pole of `tanh` is the Laurent series of `coth`
  (`series(tanh(acosh(t − 3it³)), t, 0)` = `−i/t + (3 + i/2)t + …`), `tan`
  at a pole of `tan` that of `−cot`, and `tanh` of an argument tending to
  infinity along the imaginary axis has no expansion
  (`series(tanh(Γ(−1 − 3ix²)), x, 0)`).
- **Definite integrals with a pole at an irrational root of a polynomial
  denominator diverge at once.**  `∫₁² dx/(x⁴ − 3x³ − 2x² + 3x + 2)` (a
  simple pole at 1.1488…) ran for more than a minute on every route
  (`try_integrate_definite`, `integrate_numeric`, `eval_decimal`): the root
  in Ferrari's radicals was compared with another radical form of itself
  through minimal polynomials of degree in the hundreds.  A factor
  `B(x)^(−k)`, `B ∈ ℚ[x]`, whose real root in the range the other factors do
  not cancel (they are enclosed away from 0 on the root's isolating
  interval) now proves divergence from the isolating interval alone.  67
  integrals of a sweep that hung each answer in milliseconds; 8 integrals
  of the D14 hunt that were refused are proved divergent.
- `∫_{−∞}^{∞} −3e^{−3x}/(1 + x + x³) dx` and `∫₁^∞ −e^{x/2}/(1 − x + x³) dx`
  were found divergent after 54 s and 25 s: the comparison test at an
  infinite end runs before the limits of the antiderivative.
- **A formal definite integral whose quadrature refuses is evaluated from
  its closed form.**  `eval_f64`, `eval_decimal` and `integrate_numeric` of
  `∫ |sin(x/3 + 1/2)| dx` over `[10¹⁰⁰ + 7/10, 10¹⁰⁰ + 100]` were refused
  (after 16 s at 0.50) while `try_integrate_definite` answered (now
  `62.832124030775866`); bounds farther out than `2⁴⁸` widths try the
  closed form first, and a closed-form value is raised in precision until
  it certifies the working precision.  Hunt of 1,086 kinked integrals at
  extreme scales: `eval_decimal` 618 → 1,028 answered, `eval_f64` 652 →
  1,034, `integrate_numeric` 648 → 1,031 (0 wrong before and after;
  timeouts 9 → 0).
- `erf(f) = c` / `erfc(f) = c` with a non-real `c` inverted to `erfinv(c)`:
  for a plain `x`, `erf(2x + 1/3) + 2i = 0` gave the single root
  `−erfinv(2i)/2 − 1/6` of infinitely many (mpmath finds 12 near the
  origin); now refused; for a real `x` "no solution".
- A candidate whose residual does not evaluate is no longer returned: `i·x^(3/2)
  − 3x^(−1/3) = 0` gave a third root `−3^(6/11)` (residual `1.228 + 2.128i`);
  the solve is now partial (refused by `solve`).
- `cos(−x)² + 2cos(−x) + 1 = 0` is solved again (`[π]`, as 0.48 and SymPy;
  0.49–0.51 refused it).
- **ODEs: Lambert-W families carry both real branches.**  `y′ = 1/(2x + y +
  2)`, `y(5/2) = 2/3` failed ("could not solve −½·W(−2·C1·e^(−11)) − 49/6
  = 0 for C1"): the initial value lies on the `W₋₁` branch, and the
  general solution had only the principal one.  An explicit family with
  `W(…)` now comes with its `W₋₁` twin (`y = −2x − W₋₁(−49/3·e^(−4x −
  19/3))/2 − 5/2`; mpmath `odefun` agrees at 30 and 60 digits; SymPy 1.14
  fails to fit the initial value).  `check_ode_solution` rewrites `e^{W(z)}
  = z/W(z)`, so `C1·exp(W(2x/C1)) + x` is verified for `y′ = (3y − x)/(x +
  y)` (it was rejected).  `solve` inverts `W_k(f) = c` when `c` is a value of
  that branch (`W₋₁(x) = −2` → `−2e⁻²`; `W₋₁(x) = 1` has no solution) and
  treats `W_k(0) = −∞` as a pole (`x·W₋₁(x) = 0` has no solution).

### Changed

- `Cargo.toml` requires num-bigint 0.4.8 (was 0.4).  The matrix functions
  of 6×6 algebraic matrices seemed 40 % slower than in 0.48 (`matrix_exp`
  6.3 → 8.9 s): the repository's untracked lock file pinned num-bigint
  0.4.6, which allocates for every one-digit number, while fresh builds
  get 0.4.8.  With equal dependencies 0.52 is about 5 % faster than 0.48;
  outputs are unchanged.
- The integer part of a constant is computed once per context:
  `ceiling(Chi(1600))` (692 digits) took 1.15 s on every `eval_f64`,
  `eval_decimal` and `eval_complex64`; now only the first time.
- `eval_f64`/`eval_decimal`/`integrate_numeric` of an integral of `DiracDelta`
  give its value when the definite integrator has it (`∫₋₁¹ δ(x)eˣ dx = 1`;
  refused since 0.43); `∫₀^∞ sin x/x dx` evaluates to `π/2` (was refused).
- `series(tan(π/2 + x·ln x), x, 0, 3, +)` is answered (`−1/(x ln x) + x
  ln(x)/3 + …`, the Laurent series of `−cot`); it was refused.
- `uppergamma(1/2, −∞)` stays unevaluated (it was `√π − i∞`, correct):
  closed forms are no longer evaluated at an infinite argument, where the
  integer-order ones gave `nan`.

### Measured

- `tests/v36/` (0.49–0.52): 33 files.  nextest 14,655 tests (14 skipped),
  doctests 1,350 — run on a 64-core x86-64 machine.
- Rubi harness: 30,760 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,013 / 0 wrong / 204 undecided; `--negative-params` 115
  real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.51.0: no semver update required.
- Golden-output harness (200,000 random expressions × 31 operations):
  20,105 changes from 0.51, each traced to a fix above and reviewed against
  mpmath or SymPy (15,503 in `solve`/`solve_set`, of which 14,413 are
  constants without a proved value now refused; 3,652 from the values at
  infinity; 614 from `W_k(0) = −∞`; 422 from the Lambert-W inversion);
  series timeouts at 5 s: 102 → 93.
- Hunts: huge integer powers 8 wrong + 208 timeouts → 0; complex powers of
  roots of unity 1,505 wrong → 0; the cut-limit hunter 1,149 → 1,188 of
  1,188 answered (13 s instead of 28 s); 67 hanging definite integrals of a
  sweep → 0; the D14 hunt's divergent integrals found 257 → 269 with 4
  hangs → 0.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s
  and 4 GB limits, built with debug assertions as CI builds them) on the
  release code: `fuzz_numdist` 97,634,405 inputs, `fuzz_refine`
  15,562,573, `fuzz_lambertw` 2,629,018, `fuzz_parser` 1,788,252,
  `fuzz_exact_matrix` 199,538, `fuzz_eigenvects` 183,881,
  `fuzz_calculus` 38,548, `fuzz_roundtrip` 35,804, `fuzz_evalf` 28,240,
  `fuzz_poly` 19,416, `fuzz_simplify` 6,121, `fuzz_integrate` 3,576: 0
  crashes, 0 timeouts, 0 out-of-memory.

## [0.51.0] - 2026-10-14

Silent wrong answers found after the 0.50 refactor, by a post-release
review and two regression sweeps that re-ran 62 archived correctness
hunters against 0.50.  Residues whose pole order hinged on a tiny constant
were read from a float (1,612 wrong of 3,866 in a hunt), negative powers of
constants that are 0 without looking like it were called finite and real
(6,465 wrong of 13,227), a real unknown could get non-real roots from a
discriminant that is 0 only by an identity, and inverting a principal power
returned roots outside its range (9,387 wrong roots of 16,000 radical
equations → 833).  A new ratchet counts decisions made by comparing floats
with thresholds, the review queue of the rule that only exact or certified
evidence may justify an answer.

### Breaking (behaviour)

- **Inverting a principal power needs the right-hand side in its range.**
  `f^(p/q) = c` gives `f = c^(q/p)` only when `c` lies in the range of the
  principal `f^(p/q)` (decided exactly from declared signs and the branch,
  no evaluation); otherwise no solution when proved outside, a refusal when
  undecided.  `√(x + ∛x) + (x − y)^(1/5) = 0` solved for `y` gave `x + (x +
  ∛x)^(5/2)`, which is not a root (residual 3.27 + 1.06i at `x = 2`; SymPy
  1.14 gives the same), and `√x + √y = 0` gave `[y]`.  With declared signs
  the answer is decided (`y > 0`: both have no solution, `√x = y` still
  gives `y²`); with a plain parameter the public solvers now refuse: `√x =
  y` gave `[y²]`, which is wrong for `y = −1` (SymPy gives `[y**2]`).
- `DiracDelta` of a non-real argument has no value: `eval_decimal`,
  `eval_f64` and `compile` refuse `δ(i)`, `δ(1 + i)`, `δ(W(−1))` (they gave
  0), and an argument real only to the working precision; `δ(i).is_real()`
  is `None` (SymPy 1.14 rejects `DiracDelta(I)`).

### Fixed

- **Residues at poles whose order depends on a tiny or hidden constant.**
  The order was read from a 20-digit decimal (a coefficient below 10⁻¹⁸
  counted as 0): `residue(1/(z(z + e⁻⁵⁰)), z, 0)` was `0` and
  `residue(eᶻ/(z² + e⁻⁵⁰z), z, 0)` was `1` (both are `e⁵⁰`), `1/(z² + (√2√3 −
  √6 + e⁻⁴⁵)z)` gave `0` (`e⁴⁵`).  Coefficients are decided on exact or
  certified evidence and an undecided one refuses.  A hunt of 3,866
  residues, Laplace transforms and contour integrals with such constants:
  1,612 wrong → 0.
- The Laplace transform of a rational function chose the `E₁` or `Ei` form
  of a pole by `Re ρ ≤ 10⁻⁹|ρ|` in floating point: `L{1/((t − 10⁻¹⁰)² + 1)}`
  at `s = 10⁻¹² − i` was `−0.578 + 0.647i` (true `0.578 + 0.647i`), and a
  real pole at `−10⁻¹³` was refused.  The sign of `Re ρ` is exact or
  certified.
- **A negative power of a constant that is 0 without looking like it is no
  longer called finite or real:** `1/max(−Γ(1/2), 0)`, `1/min(W(π), 0)`,
  `1/⌊W(1/2)⌋`, `1/H(−W(1))` (all `zoo`) had `is_finite`/`is_real`
  `Some(true)`.  A constant base has to be known nonzero, by its structure
  or a certified value.  Hunt of 13,227 such powers: 6,465 wrong → 0.  A
  constant without a value is no longer called real (`fresnels(10) − ∞`,
  `coth(⌊γ⌋)`, `sin(∞)`).
- `min`/`max` have signs (`sign(max(γ, 4)) = 1`, `lim x·∛max(x, 1) = ∞`),
  and `eval` folds `min`/`max` of constants whose order it decides,
  including equal values (`min(atan(1/2) + atan(1/3) − π/4, 0) = 0`).
- **Real unknowns no longer get non-real roots.**  `4^(x+3/4) + 2·2^(x+3/4)
  + 1 = 0` for a real `x` returned two logarithms of negative numbers: the
  discriminant `8√2 − 4·4^(3/4)` of the equation in `2ˣ` is 0, but the
  canonical form keeps `4^(3/4)` beside `2√2`; it is now "no solution" (the
  left side is `(2^(x+3/4) + 1)² > 0`).  Constant discriminants and leading
  coefficients are decided by the exact zero test, a constant root of a real
  unknown whose realness cannot be decided is refused, and `exp(erf x) = 3`
  for a real `x` is "no solution" (it gave `erfinv(ln 3)`).  In a hunt of
  16,000 radical equations: 9,387 wrong roots → 833 (the remaining class,
  roots real only for some parameter values, is listed as open).
- `ln(a·x) + 4i = 0` has no solution (the imaginary part of `ln` lies in
  (−π, π]).

### Changed

- `tests/unit/test_float_evidence.rs`: a ratchet of decisions made by
  comparing a computed float with a small threshold, per file (the review
  queue of the evidence rule); `ode.rs`'s residual check and the
  integrator's `known_zero` decide by proof, not by `|f64| ≤ 10⁻⁹`.

### Measured

- `tests/v36/` (0.49–0.51): 28 files.  nextest 14,616 tests (14 skipped),
  doctests 1,350 — run on a 64-core x86-64 machine.
- Rubi harness: 30,760 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,013 / 0 wrong / 204 undecided; `--negative-params` 115
  real_verified, 0 wrong; CPU unchanged.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
  MSRV 1.93 passes for all four crates.  `cargo semver-checks` against
  0.50.0: no semver update required.
- Golden-output harness (200,000 random expressions × 31 operations): the
  2,293 changes from 0.50 are the fixes above, each reviewed against mpmath
  or SymPy.
- Regression sweeps of 62 archived hunters (calculus and applied areas)
  against 0.50: findings are fixed above or listed for the next release.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s
  and 4 GB limits, built with debug assertions as CI builds them) on the
  release code: `fuzz_numdist` 97,594,493 inputs, `fuzz_refine`
  15,685,464, `fuzz_lambertw` 2,650,344, `fuzz_parser` 1,802,719,
  `fuzz_exact_matrix` 197,035, `fuzz_eigenvects` 180,275,
  `fuzz_calculus` 34,536, `fuzz_roundtrip` 31,019, `fuzz_evalf` 26,947,
  `fuzz_poly` 19,467, `fuzz_simplify` 5,968, `fuzz_integrate` 4,935: 0
  crashes, 0 timeouts, 0 out-of-memory.  The campaign of the first merge
  found a 44% slowdown of `fuzz_roundtrip` (a certified evaluation of
  constant bases on every assumption query, now memoised per context) and
  one slow unit already in 0.50 (`ceiling(Chi(1600))`, 1.15 s per
  evaluation; open).  The Fuzz workflow on the release code was green on
  all 12.

## [0.50.0] - 2026-10-14

The type-architecture refactor completed, its performance dividend, and
the silent wrong answers the new types and four more hunts exposed.  The
solvers now work over the declared domain of the unknown everywhere
(`solve_general` gives complex families; parameters may be complex), the
code generators read one table for what each back end can evaluate (Rust
and C now emit the exponential and trigonometric integrals, `compile`
handles the complete elliptic integrals), library functions are nodes of
their own, and evalf keeps every value with its error bound in one ball.
Definite integrals of periodic kinks at extreme scales (787 wrong in a
hunt), limits of functions of `c − k·x` with non-real `c` (262 wrong) and
matrix sign tests read from floats are fixed; the core is 6.5% faster on
the Rubi suite and dense multivariate gcds are up to 30× faster.

### Breaking (behaviour)

- `Ex::solve_general` solves over the declared domain of the unknown (ℂ
  for a plain symbol), as `solve` and `solve_as_set` do: `eˣ = −1` gives
  `2nπi + iπ` (it said "no real solutions"), `eˣ = 1` gives `2nπi` (it gave
  `[0]` as the general solution), `tanh x = 2` gives `nπi + atanh 2`, `sin x
  = 2` gives `asin 2 + 2nπ` and `π − asin 2 + 2nπ`; complex curves and
  Lambert branches (`|x| = 1`, `x·eˣ = 1`) are refused rather than given
  their real points.  Declare the unknown real for the real solutions.
- The public solvers take plain parameters as possibly complex: for a real
  `x`, `exp(a·x) + 1 = 0` gives `[iπ/a]` (it was "no solution": `a = iπ`,
  `x = 1` solves it) and `|a·x| = 1` gives `±1/√(re(a)² + im(a)²)` (it was
  `±1/a`).  Real parameters are unchanged; `reduce_inequalities` keeps
  parameters real (an inequality compares real values).
- LaTeX of the library functions uses their mathematical notation (as
  SymPy prints it): `T_{n}\left(x\right)`, `U_{n}`, `P_{n}`, `H_{n}`, `L_{n}`,
  `J_{\nu}`/`Y`/`I`/`K`, `F_{n}`, `B_{n}`, `C_{n}`, `E_{n}`, the harmonic
  `H_{n}`, `p\left(n\right)`, `{x}^{\left(n\right)}` (rising) and
  `{\left(x\right)}_{n}` (falling factorial), `n!!`, `!n`, the Stirling
  brackets.  They printed as calls of their names, and TeX read the
  underscore in `rising_factorial`, `chebyshev_t`, `euler_number`,
  `partition_count` as a subscript.
- `DiracDelta(0)` has no value: evalf refuses it (it was a certified `0`,
  also for `DiracDelta(sin²1 + cos²1 − 1)`), so `solve` of an equation
  containing it reports no solution instead of an identity, and `is_real`/
  `is_zero` answer `None` (SymPy 1.14 agrees).  `compile()` refuses a
  symbol-free `DiracDelta(c)` with no value as evalf does
  (`ln(√2 + DiracDelta(0))` compiled to 0.3466).
- **`Context::apply` with a built-in name builds the built-in function.**
  `apply("sin", [x])` is `x.sin()`, `apply("bell", [n])` the Bell number,
  `apply("C", [n, k])` the binomial coefficient (names as the parser reads
  them); a built-in name with an argument count the function does not take
  is `InvalidArgument` (`apply("Shi", [x, 3])` was accepted and failed later
  in evalf).  Up to 0.49 `apply("sin", [x]) − x.sin()` printed `-sin(x) +
  sin(x)` and re-parsed as `0`.  `from_json` refuses an `Apply` headed by a
  reserved internal name and a library function with the wrong argument
  count.
- **The Bernoulli numbers use `B₁ = +1/2`** throughout (`bernoulli(1)`,
  `ntheory::bernoulli(1)`): the value at 1 of the Bernoulli function
  `bernoulli(s) = −s·ζ(1 − s)` that evalf computes off the integers
  (SymPy's convention since 1.12).  `bernoulli(1)` was `−1/2` while
  `bernoulli(1 ± 10⁻³⁰)` evaluated to `+0.5`, and
  `limit(bernoulli(x + 1), x, 0)` was `−1/2`.  The other numbers are
  unchanged.
- `DiracDelta(u)` compiles to its pointwise value in every back end
  (`compile`, `to_rust_fn`, `to_c_fn`, `to_python`, `to_numpy`, `to_julia`):
  0 for `u ≠ 0`, NaN at `u = 0`.  The VM gave 0 at 0 and the source emitters
  wrote `0.0` for any argument; the emitters refuse a constant `DiracDelta`
  without a value as `compile` does (`ln(√2 + DiracDelta(0)).to_rust_fn(..)`
  emitted `(0.5_f64.exp2() + 0.0_f64).ln()`).
- `linsolve`'s neighbours: `Matrix::is_positive_definite`,
  `is_positive_semidefinite` and `cholesky` no longer decide a sign from an
  `f64` value (`[[e^{−10³⁰} − e^{−2·10³⁰}]]`, positive, was "not positive
  definite"; `[[e^{−10⁻⁵⁰⁰⁰} − 1]]`, negative, was positive semidefinite);
  `solve_ode_ivp` no longer accepts an initial condition whose residual is
  merely below 10⁻¹⁰ (`y′ = y`, `y(0) = 0`, `y′(0) = e^{−10⁻⁵⁰⁰⁰} − 1`
  gave `y = 0`); an undecided condition is `ComputationFailed`.
- `integrate_numeric` and `eval_f64` refuse integrands with more than
  10,000 kinks, steps or poles in the range (`floor(10⁵x)` on `[0, 1]` was
  `49999.5`, right only by luck; `sign(sin(10⁵x))` was not).

### Added

- `to_rust_fn` and `to_c_fn` emit `Si`, `Ci`, `Ei`, `li`, `Shi`, `Chi`,
  `erfi` and the Fresnel integrals (until now only `compile()` evaluated
  them): on 114,254 points per function the emitted Rust and the C compiled
  with `cc -O2` return `compile()`'s values bit for bit (with
  `-ffp-contract=fast` on an FMA target within 2 ulps, absolutely ≲ 10⁻¹⁹
  next to the zeros of `Ci`).  Code-generator refusals say where a function
  is available (`Si(x).to_python()` names `scipy.special.sici(x)[0]`).
- `BudgetKind::{LimitSteps, IntegrationSteps, ParametricRational}`; the
  limit engine's work budget fails with `BudgetExhausted { kind: LimitSteps
  }` (same message), `rsolve_linear`'s swell with `ExpressionSwell`.
- `multipoly::Monomial` (`MonoKey` deprecated).
- `compile`, `to_rust_fn` and `to_c_fn` evaluate `elliptic_k(m)` and
  `elliptic_e(m)` (AGM and DLMF series; at most 5 and 6 ulps from mpmath
  on 69,758 points from `m = −1.7·10³⁰⁸` to 1, bit-identical across the
  back ends).
- `polylog` folds its classical values: `Li₃(1/2) = 7ζ(3)/8 − π² ln 2/12 +
  ln³2/6`, `Li₂(±i) = −π²/48 ± iG`, `Li₂(2) = π²/4 − iπ ln 2`, `Li₂(1 ±
  i)`, `Li₂((1 ± i)/2)` and the four golden-ratio values (each checked
  against mpmath at 30 and 50 digits).
- `solve`, `solve_as_set` and `solve_general` solve an equation in `a·x +
  b` whenever they solve it in `a·x`: `sin(2x − 1) + cos(2x − 1) + 1/2 = 0`
  → `[atan(2 − √7) + 1/2, atan(2 + √7) + 1/2]`.  These were refused; in a
  hunt of 6,000 shifted equations next to their unshifted twins, refusals
  2,543 → 445 (every remaining one has a refused twin), 0 wrong roots.
- `factor_zassenhaus::domain`: coefficient domains as values
  (`CoeffDomain`, the former `modpoly::RingOps`, still a name for it), with
  `QQ`, `ZZ`, `GaussQQ` and `FieldOf<C>`; `modpoly::DensePoly` (formerly
  `PolyIn`, still a name for it) gains `resultant`, `squarefree_factors`
  (Yun), `try_div_rem` and `try_gcd`.

### Fixed

- **Definite integrals of periodic kinks at extreme scales.**  The zeros
  of `sin`/`cos`/`tan`, the poles of `Γ` and the steps of `floor` are
  enumerated between the exact bounds from certified integer parts and
  ordered by certified comparisons (points closer than 10⁻¹³ counted as
  equal before): `∫_{10¹⁵}^{10¹⁵+4} |sin x| dx` was 1.4982 (truly 2.4718),
  `∫_1^{1+4·10⁻²⁰} |sin(10²⁰x)| dx` 1.75·10⁻²⁰ (truly 2.25·10⁻²⁰).  In a
  hunt of 1,086 periodic kinks and jumps at scales 10⁰…10³⁰⁰ through the four
  routes (symbolic, `integrate_numeric`, `eval_decimal`, `eval_f64`): 787
  wrong answers → 0.
- `integrate_numeric` with bounds that round to one `f64` (`[10²⁰, 10²⁰ +
  4]`) returned `Ok(0.0)`; it integrates the exact bounds.  `∫₋₂² tan x dx`
  and `∫₋₁¹ x/(x² − 1/4) dx` were `Ok(0.0)` (both diverge: symmetric nodes
  cancelled across the poles), and a Gauss–Kronrod rule whose nodes rounded
  onto each other reported convergence.  Kinks the breakpoint scan cannot
  place (`sign(cos x² − 1/7)`, `floor(x³ − x)`) are located numerically or
  the quadrature is refused: `eval_f64(∫₀³ sign(cos x² − 1/7) dx)` was
  0.5178 (truly 0.5360).  Hunt of 382 such integrands: 89 wrong → 0.
- **Limits at ±∞ of functions of `c − k·x` with a non-real `c` keep their
  direction.**  The Gruntz representative kept non-real constants not
  written with `i` (`(−1)^{2/3}`, `asin 2`, `atanh 2`, `W(−1)`), so
  `limit(uppergamma(2, (−3)^{−1/3} − e·x), x, ∞)` was `−∞`; it is `−e^{i·3^{1/6}/2}·∞`
  (mpmath along the ray).  `floor`, `ceiling`, `δ`, `H`, `min` and `max` of
  non-real values have no limit (`limit(ceiling(ln(x)^(x²)), x, 0)` was
  `2`).  Hunt of 8,547 limits: 262 wrong → 0.
- `acot(c)`, `acoth(c)`, `asech(c)` with `c` evaluating to 0 are `π/2`,
  `iπ/2`, `∞` (`acot(min(W(π), 0))` was `atan(zoo)` and compiled to NaN).
- `expint(1, 0)` (`E₁`'s pole) is refused as divergent like `expint(n, 0)`
  for every `n ≤ 1` (it was "precision exhausted").
- **Products of powers of `e` with rational exponents merge when built:**
  `E·exp(−1)`, `E/E` and `exp(2)·exp(−2)` are `1`, `E·exp(1/2)` is
  `exp(3/2)` (SymPy's rule; `E·exp(x)` stays split).  The hidden ones made
  `binomial(−2E/E, 5)` fail to evaluate, made real solves return non-real
  roots (`e^u + e^{−u} + 2` with `u = x/2 + 3/4`: `2πi − 3/2`), and made
  `solve_as_set(csc(tanh(x/E)))` claim the poles of `tanh` as roots.
- `solve_general` lists each periodic family once (`sinh(x)² + 1` listed
  `3πi/2 + 2nπi` beside `−πi/2 + 2nπi`); `reduce_inequalities` decides which
  members of a family are integers (`e^{ix} + 1 = 0` for an integer `x` was
  `ℤ ∩ {2nπ + π}`, now `∅`).
- `Context::from_tree` of an `Apply` with a reserved internal head builds a
  plain user function (it built the limit engine's internal asymptotic
  helper, limit 0 at ∞): the internal functions are nodes of their own that
  no name builds.
- `eigenvects` of a matrix with a radical of index above 2³¹ beside `√3`
  panicked in debug builds (the common root index wrapped in `u32`);
  `Fp64::inv` returned a non-inverse for a non-unit modulo a composite;
  `PolyIn::gcd` over a ring with non-unit leading coefficients looped.

- `eˣ + e^(x + ix) = 0` for a real `x` was "no solution" (also as a set
  and in `reduce_inequalities`); the solutions are `π + 2nπ`.  `Ex::solve`
  returns `NoSolution` when every solution of a non-polynomial equation lies
  outside the declared domain (`eˣ + e^(ix)`, `2ˣ + 1` for a real `x`; it
  was `Ok([])`).
- `|f| = c` for a real unknown and a non-real `f` is solved (`|x + i| = 2`:
  `±√3`), and `reduce_inequalities([|x + i| − 2 > 0])` is `(−∞, −√3) ∪
  (√3, ∞)` (it was a union of intervals with complex endpoints).
  Absolute-value equations that force a plain unknown to be real are
  solved (`|x − π| + x = 0`, `|x|/x + 3 = 0`: no solution; `|x²| + x = 0`:
  `0, −1`).
- `Σ_{k=1}^{N} sin(kπ)`, `cos(2kπ)`, `floor(k)` give `0`, `N`, `N²/2 + N/2`
  without declaring `k` an integer (the summation index is one).
- `is_convergent` certifies the sign of the growth rate:
  `Σ 2ᵏ·e^{−0.6931471805599453·k}` was "convergent" (`ln 2 − c = 9.4·10⁻¹⁸`
  rounded to `0.0` in `f64`).  A divergent sum of a constant gets a
  direction only from a proved real sign (`Σ (−1 + i·(e^{10⁻³⁰} − 1 −
  10⁻³⁰))` was `−∞`).  The zero test of symbolic linear algebra no longer
  takes three zero samples for proof: an exact grid test decides.
- `Ex::is_zero` and `query` of constants prove zeros with the limit
  engine's exact tests: `Γ(1/3)Γ(2/3) − 2π/√3`, `sin²1 + cos²1 − 1`,
  `δ(a)` for a real `a ≠ 0` are zero, `e^{10⁻¹⁵⁰} − 1` is nonzero (all
  `None` up to 0.49); zero verdicts are remembered per context (limits and
  series that refuse are 12% cheaper).
- `expand()` expands the elements of sets and the endpoints of intervals
  (`{3, (x+1)²}` was unchanged).
- The graded monomial orders summed degrees in `u32`: `x^(2³²−1)·y` ranked
  below `x` in release builds.

### Changed

- **Faster multivariate polynomials.**  `MultiPoly` is keyed by
  `Monomial` (degree stored, exponents inline up to six variables), and
  large products accumulate in a hash map and in `i128`: Fateman's `p·(p +
  1)` with `p = (1 + x + y + z + w)¹⁰` 210 → 44 ms.  Dense multivariate gcds
  with large coefficients use Brown's modular algorithm (after SymPy's
  `modgcd_multivariate`) instead of million-digit heuristic images: 20.8 s →
  0.65 s and 29.6 s → 2.0 s on the two dense cases of the 0.49 survey
  (SymPy 1.14: 19.7 s and 40.3 s).  One integer gcd (Lehmer) for polynomial
  and rational arithmetic.  The parametric Risch gcd bound was raised (7 more
  Rubi integrands verified).
- Arithmetic modulo word primes uses Barrett reduction and a Euclidean
  inverse (it was Fermat's): Brown's modular gcd is about 25% faster on
  sparse inputs and 15% on dense ones.
- **Faster core.**  Every expression node carries structural facts
  computed once when it is created (tree size, height, whether it contains
  an unevaluated form, a symbol or a binder, and a mask of its free symbols
  that follows the binder rules): `has_unevaluated`, `is_constant`,
  `free_symbols` of a constant or one-symbol expression and the size guards
  answer in O(1) (8,000 such queries on a 30,000-node expression: 69.7 s →
  under 0.1 s in a debug build).  Sort keys live in one byte pool per
  context with no allocation per key; key bytes and the digest of truncated
  keys are unchanged (checked on 92 M Rubi and 258 M golden nodes).
  `ExprNode` is 40 bytes (was 48).  Together: Rubi suite CPU −6.5%, node and
  key storage 160 → 132 bytes per node, `fuzz_integrate` corpus replay
  −4.8%.
- The parametric rational integrator checks that the factors of a
  factored denominator are square-free and coprime by modular images
  instead of full gcds in ℤ[x, parameters] (`∫ (A + Bx)(bx + cx²)^{3/2}/(d +
  ex)⁸ dx` 3.3 s → 0.6 s, same answer; Rubi CPU −2%).
- `Arena::sort_key` (reachable through `Context::with_arena_mut`) returns
  the key bytes `&[u8]`.
- **Internal type architecture (refactor wave 5).**  About 60 internal
  deciders return `Truth`/`SignSet` instead of `Option<bool>`, and a new
  ratchet (`test_truth_values`) counts the remaining `== Some(bool)`,
  `unwrap_or(bool)`, internal `Option<bool>` functions and `Option<…>` sign
  encodings per file (559 comparisons → 271).  The internal asymptotic
  helpers are `ExprNode::Internal` nodes; 20 more hand-written function
  lists became predicates over `Func`; the square-root-tower polynomials of
  the linear algebra and `GenPoly`'s gcd, extended gcd, resultant and Yun
  decomposition run on `DensePoly` over a coefficient domain; `ValueSign`
  and `PartSigns` of the inequality and equation solvers are `SignSet`s.
- **Internal type architecture (refactor wave 4).**  Library functions are
  `ExprNode::Lib(LibFn, args)` nodes, identified by the function rather
  than resolved from the text of an `Apply` head (`Apply` is a user
  function); display, LaTeX, MathML, JSON and sort keys are byte-identical.
  Function families (`Func::elementary()`, `Func::is_special()`) replace
  hand-written variant lists.  evalf keeps values and bounds in one map of
  balls, and every node's bound rule is a `Ball` method.  One
  implementation each of ℚ(i) (three before) and ℚ(parameters) for
  `cancel`/`apart` and the integrator (two before).
- **Internal type architecture (refactor wave 3).**  The `Func` table
  gained the `rt` facet (which `f64` back end evaluates which function): the
  VM, Rust, C and Python generators read it, and tests check every claim
  against all four.  evalf passes precision and the constants cache as one
  `Wp`, values with their bounds as `CBall` (elementary bound rules are
  ball methods), signs from the ball (`SignSet`); decimal output is our
  exact conversion (astro-float #33); `BigFloat::is_positive` (true for
  `+0`) is disallowed; one `BigFloat → f64` conversion; `from_f64` exact for
  subnormals.  The remaining work budgets (Gruntz, Risch, integration
  steps) are `Work`; memos are keyed by arena serials.

### Measured

- `tests/v36/` (0.49–0.50): 25 files, one per refactor workstream.
  nextest 14,596 tests (14 skipped), doctests 1,350 — run on a 64-core
  x86-64 machine.
- Rubi harness: 30,760 verified (+7: four-parameter integrands the
  parametric gcd bound used to stop), 115 real_verified, 0 wrong;
  self-test 56,013 / 0 wrong / 204 undecided; `--negative-params` 115
  real_verified, 0 wrong; CPU −6.5% (core) and −2% (coprimality by images)
  against 0.49.
- Byte identity of the LP paths and the s42 Lean certificates: identical
  after every workstream.  MSRV 1.93 passes for all four crates.
  `cargo semver-checks` against 0.49.0: no semver update required.
- Golden-output harness (200,000 random expressions × 31 operations): every
  change from 0.49 is one of the fixes and changes above, reviewed against
  mpmath or SymPy (wave 3: 35,459, of which 34,492 are the new LaTeX
  notation; wave 4: 1,870; wave 5: 5,649).
- Hunts with mpmath at two precisions: periodic kinks in definite
  integrals 787 wrong → 0 (1,086 cases × 4 routes) and 89 → 0 (382
  non-polynomial kinks); limits of `c − k·x` with non-real `c`, reals-only
  functions of non-real values and folded reciprocal zeros 262 → 0 (8,547
  limits); shifted-argument equations 2,543 refusals → 445, 0 wrong roots.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s
  and 4 GB limits, built with debug assertions as CI builds them) on the
  release code: `fuzz_numdist` 93,772,550 inputs, `fuzz_refine`
  14,988,661, `fuzz_lambertw` 2,508,263, `fuzz_parser` 1,785,636,
  `fuzz_exact_matrix` 195,379, `fuzz_eigenvects` 173,104, `fuzz_calculus`
  31,766, `fuzz_roundtrip` 25,139, `fuzz_evalf` 19,038, `fuzz_poly`
  18,081, `fuzz_simplify` 5,082, `fuzz_integrate` 2,860 (it replayed only
  its corpus of 4,525 in 15 minutes at 0.49): 0 crashes, 0 timeouts, 0
  out-of-memory; also clean after waves 3 and 4.  The Fuzz workflow on the
  release code was green on all 12.

## [0.49.0] - 2026-10-13

A type-architecture release.  Most silent wrong answers of the last forty
releases came from five representation problems: a fact about a function
written in several places that disagreed, "undecided" read as "false" and
numeric evidence read as proof, the domain of an unknown left implicit and
"no solution" sharing one empty list with "could not solve", nodes built
around the canonicaliser and ids used as an order, and numeric edge states
kept in side channels.  A survey of the code at 0.48 found about thirty
new wrong answers of these kinds; this release replaces the conventions
with types — three-valued `Truth`, `SignSet` and `Evidence`, one `Func`
identity and fact table for all 101 functions, an explicit solve domain
(`SolveCx`) and outcome (`Solutions`), identifiers without an order, a
derived node shape with one canonical builder, deterministic work budgets,
checked casts and a boundary around astro-float — and fixes every bug
they exposed.  New ratchet tests keep the old patterns out.

### Breaking

- **Expression identifiers have no order.**  `ExprId` (from
  `ExprView::id()`) and the `SymbolId`/`NumId` inside `ExprView::node()`
  no longer implement `PartialOrd`/`Ord`, and their number is no longer a
  public field; they keep `Eq`, `Hash`, `Copy` and `Debug`.  The numbers
  were allocation order, so sorting by them made results depend on the
  context's history (see Fixed).
- **`Context` methods check the context of their arguments.**  `query`,
  `physical_constant`, `interval`, `finite_set`, `compact`,
  `liveness_ratio` and `should_compact` silently used another context's
  expression as an index into their own arena:
  `a.query(&b.int(-7), POSITIVE)` was `Some(true)` (it read `a`'s `7`),
  `a.finite_set(&[t_b])` built a set of an unrelated symbol.  They now
  panic with the cross-context message, like every other method.
- `linsolve`/`linsolve_matrix`: when elimination leaves `0 = c` and `c` is
  neither proved zero nor proved nonzero, the result is
  `Err(ComputationFailed)` ("cannot decide whether c is 0").  Up to 0.48 it
  was `Inconsistent` — also for `x + y = 1, x + y = 1 + k` with
  `k = Γ(1/3)Γ(2/3) − 2π/√3`, which is 0 by the reflection formula.  A
  right-hand side with symbols that is certified nonzero at a sample point
  (`sin a`, `eᵃ + 1`) is not identically zero and keeps the
  generic-solution answer `Inconsistent`, as a lone symbol `a` always did.
- **`solve` reports partial answers as failures.**  `Ex::solve` and
  `solve_general` returned the roots of the branches they could solve as if
  they were all: `sin(x − x⁴)` lacked the four roots of `x⁴ − x + π`, an
  identity such as `sin 4x − 2 sin 2x·cos 2x` (every `x` solves it) gave
  `[π]`, and `|x| = 1` for a complex `x` (the unit circle) gave `[1, −1]`.
  They now fail with `ComputationFailed` naming the roots found;
  `solve_as_set` returns the found roots ∪ a `ConditionSet`.  Real
  unknowns are unchanged.  Ten equations whose `NoSolution` was right only
  because the old absolute-value split took a plain `x` as real (`|x − π| +
  x = 0`) are refused until a complex-aware split exists.
- **`conjugate` moves inside every function whose reflection rule holds**,
  from one table shared with `evalf`: `conjugate(erfi(z))` →
  `erfi(conjugate(z))`, likewise `Shi`, the Fresnel and Airy functions,
  `dirichlet_eta`, `beta`, `binomial`, `x!`, `sign`, Bessel `J`/`I` of
  integer order and the orthogonal polynomials; functions with a branch cut
  (`ln`, the inverse functions, `Ei`, `Chi`, `polylog`, …) only when the
  argument is known to be off the cut (`conjugate(log(2 + i))` →
  `log(2 − i)`).  Up to 0.48 this was a list of 14 functions.
- `Context::apply` refuses the reserved internal function names
  (`__ei_asym`, …) and the parser no longer reads them: `ctx.apply("__ei_asym",
  [x])` built the internal asymptotic helper (limit 0 at ∞).
- **Errors are told apart by variant.**  `SymplexError` gains
  `BudgetExhausted { operation, kind: BudgetKind }`, `ExpressionSwell {
  operation, nodes }` and `NotDiagonalizable { operation, reason }` (same
  messages as before): matrix operations return `ExpressionSwell` where they
  returned `ComputationFailed` with a reason starting "expression swell",
  `diagonalize` returns `NotDiagonalizable`, an exhausted quadrature
  returns `BudgetExhausted`.
- `ExprNode::Interval(a, b, IntervalKind)` replaces the `u8` flag byte
  (reachable through `ExprView::node()`); the JSON `flags`, the sort order
  and every printed form are unchanged.
- `TransferFunction::poles`/`zeros` are empty when the roots are not all
  known (a non-polynomial numerator or denominator, an unsolved factor),
  never a subset: for `1/((s⁵ + a·s + 1)(s − 2))` they returned `[]` while
  `s = 2` is a pole, and for `1/(eˢ + 1)` the single principal root `[iπ]`
  of infinitely many poles.  The new `try_poles`/`try_zeros` say why.

### Fixed

- **Results no longer depend on the order in which symbols were
  created.**  With `y` created before `x`, `factor_all(x³ − y³)` was
  `-(-x + y)*(x^2 + x*y + y^2)` (now `(x − y)*(x^2 + x*y + y^2)`), and
  `∫ 1/((x − a)(x − b)) dx` swapped `a` and `b` in its `Piecewise`; in a
  probe of 96 task × creation-order pairs, 18 differed (now 0).  Factoring,
  heurisch, the Risch tower, parametric rational integration, `solve`,
  inequalities, summation, Gruntz limits, linear algebra and quadrature
  sorted by allocation order; they use the canonical order.
- **Assumption queries of constants no longer depend on earlier work in
  the context.**  After `(ln 2 − 1)·∞` had been built, `(ln 2 −
  1).is_positive()` was `Some(true)` (the value is −0.3069), and after
  `re(Γ(1 + i))·∞`, `Γ(1 + i).is_zero()` and `.is_real()` were
  `Some(true)` (the value is 0.498 − 0.155i): two deciders shared one memo
  of constant facts under colliding hand-picked keys.  Also
  `Distribution::try_exponential(ln 2 − 1)` and `is_positive_definite` of
  `[[ln 2 − 1]]` were accepted in such a context.
- **Limits no longer take "zero to the working precision" for zero, or an
  imaginary part that is zero only to the working precision for proof of
  realness.**  With `c = e^{−10⁻¹⁵⁰} − 1` (= −10⁻¹⁵⁰): `lim c·x` was `0`
  (now −∞), `lim (c·x² − 1)` was −1 (−∞), `lim e^{c·x}` was 1 (0),
  `lim x²(c + 1/x)` and `lim (c·x + ln x)` were ∞ (−∞).  With
  `d = e^{10⁻¹⁵⁰} − 1 − 10⁻¹⁵⁰`, limits of `(Γ(2 + i·d) − 1)·x` and twelve
  similar ones were 0, ∞ or 1; they are refused (the imaginary part is
  2.1·10⁻³⁰¹, not 0).  SymPy 1.14 also gets the first family wrong.
- `eval_decimal`/evalf no longer treats two different library functions at
  conjugate arguments as complex conjugates of each other: every library
  function node had the same signature, so `Shi(1 − b·i) + erfi(1 + b·i)`
  (imaginary parts equal to 45 digits) was taken as exactly real and
  `log(−(…))` came out `+ 3.14159…·i` instead of `− 3.14159…·i` (mpmath).
- `solve`: `erf(x) = c`/`erfc(x) = c` outside the function's real range is
  refused for a complex unknown (it was `NoSolution`; `erf(z) = 2` has the
  root z ≈ 0.869417565 + 1.340594819i, `erfc(z) = 0` the root
  −1.354810128 + 1.991466843i, mpmath `findroot`), and no longer returns
  the meaningless `erfinv(2)`.  An inversion with one branch proved empty
  and another refused is refused: `|x + i|² = 4` for real `x` was
  `NoSolution` (roots ±√3) and `solve_as_set(|x|² − 4)` was `EmptySet`.
- `integrate_definite` over a family of jumps or poles with a huge slope:
  `∫₋₁¹ floor(10¹⁹x)/10¹⁹ dx` was `0` (true −10⁻¹⁹), and
  `floor(9·10¹⁸x)/10¹⁹`, `ceiling(…)`, `Γ(9·10¹⁸x)` and `1/Γ(9·10¹⁸x)`
  never returned while memory grew.  The breakpoint scan's `f64 → i64`
  casts saturated and the `± 1` and the length check that followed
  wrapped.  They are left unevaluated (more than 10,000 breakpoints).
- Found by the refactor's fuzz campaigns: evalf added the scales of
  terms far below the exponent range without overflow checks
  (`sin(1/sinh(3554090000043952550))` panicked with debug assertions);
  `Γ(x)` above the exponent range overflowed its working precision for
  `x > 2.5·10³⁰⁵` (`x·ln x` overflowed `f64`); and an intermediate version
  of the limit engine spent 66 s on `lim_{x→−1/3} (√tanh x − √tanh(−1/3))/(x
  + 1/3)` (0.05 s in 0.48; now 0.02 s, `−0.790649435247292392·i`).
- **Substitution rebuilds sets canonically:** `{x, y}` with `x, y ↦ 1` was
  `{1, 1}` (and not `==` to `{1}`), `[x, y]` with `x ↦ 3, y ↦ 2` was
  `[3, 2]` (now `EmptySet`).
- **JSON input is canonical and checked:** a tree `{1, 1}` reads as `{1}`;
  a number with denominator 0 panicked inside `from_json` and a malformed
  numerator was read as 0 — both are now errors; an interval with `flags`
  bits beyond the two documented ones built a node that printed `[0, 1]`
  but was not `==` to `ctx.interval(0, 1, Closed)`.
- **Limits and series prove the zeros they rely on.**  A constant that is
  0 to the working precision is 0 only when an exact test confirms it
  (identities used: the inverse functions as logarithms, `ln 16 = 4 ln 2`,
  `Γ(p)Γ(1 − p) = π/sin πp`, Bessel recurrences, `√((a + 1)²) = a + 1` for
  `a > 0`, …); an undecided leading coefficient ends the expansion.  Up to
  0.48 the series of `coth(x + 1385)` was the constant `coth 1385` (it
  dropped `−csch² 1385 ≈ −4.0·10⁻¹²⁰³`), `(25 − y/5)/besselj(−1/2,
  elliptic_e(x))` at 0 was finite although `J_{−1/2}(π/2) = 0`, and
  `1/(c(a) + x)` with a parametric constant `c(a)` that vanished at two
  sample points had the series `1/x`.
- `Ex::equals` answered `Some(false)` from two `f64` values 1e−9 apart; it
  now needs a certified nonzero digit of the difference.  Linear algebra no
  longer takes zero values at random sample points (Schwartz–Zippel) as a
  proof of zero, and definite integrals decide `Piecewise` conditions
  exactly or by certified signs (an `Eq` was `|f64| ≤ 10⁻¹²`).
- **Budgets no longer depend on the context's history.**  The series
  engine's last resort and `integrate` limited the *growth* of the arena,
  which a context that had seen the nodes before never reached:
  `series(sign(asin(asin(x))), x, 1, 3)` repeated in one context took
  0.79, 2.10, 4.46, 7.81, 10.61 s (now 0.9 s every time).  Both count
  interns attempted.
- **`simplify` no longer leaks nodes:** each call built its rules on fresh
  wild symbols from a process-global counter, 2,346 permanent nodes per
  identical call.  Wilds are numbered per rule and per arena.
- **Numerical quadrature no longer depends on machine speed:** the 20 s
  wall-clock limit is gone (30,000 integrand evaluations is the limit), and
  its memo of failures is keyed by an arena serial instead of an address
  that a later arena on the same thread could reuse.
- The library functions are known real on their real domains (`erfi(x)`,
  `Shi(x)`, the Fresnel and Airy functions for real `x`; `Chi`, `bessely`,
  `besselk`, `expint`, incomplete Γ for positive arguments; `besselj(n, x)`
  for integer `n`; `W(x)` for `x ≥ 0`; `beta(x, y)`), which decides more
  limits, derivatives and integrals (all 50 answered `is_real() == None`).
- `conjugate(polygamma(x, z))` for a real non-integer order no longer
  reflects across the cut `z ≤ 0` (`polygamma(1/2, −3/2) = −3.2325 −
  1.0747i`, SymPy); evalf pairs conjugate `polylog`/`sign`/`dirichlet_eta`
  terms (`log(−(polylog(2, 3+i) + polylog(2, 3−i)))` was refused).
- The linear-ODE eigen route searched the printed text for `re(` (any
  function name ending in "re" matched); it tests for `re`/`im` nodes.

### Added

- `Context::from_json_any` → `AnyExpr { Num, Bool, Set }` (in the
  prelude): a serialized tree read with the sort of its root.
- `TransferFunction::try_poles`/`try_zeros`.
- `Quantity::try_is_zero`/`try_equals` (`Option<bool>`; the `bool`
  versions mean "proved").
- `SymplexError` is `Clone`; `BudgetKind` names what a deterministic work
  budget counts.
- `symplex::base::truth`: `Truth` (three-valued Kleene logic with no
  implicit reading of "unknown" as true or false), `SignSet` (the set of
  signs {< 0, 0, > 0, non-real} a finite value can have, with sign
  arithmetic checked exhaustively against sampled complex numbers),
  `Evidence` and `Verdict<T>` (how a decision was established: exact,
  certified, approximate or probabilistic; only the first two justify a
  claim).  The foundation of the type-architecture refactor of 0.49: the
  crate's internal decisions move to these types from `Option<bool>` and
  five sign encodings.
- `probes/golden/`: a golden-output harness (200,000 deterministic random
  expressions × 31 operations, each case in a fresh context and thread)
  and a diff tool, used to show that a refactor changes no outputs.

### Changed

- **Internal type architecture (refactor wave 1).**
  - One identity for every function: `base/func.rs` generates, from one
    list, the public `LibFn` (unchanged) and an internal `Func` for all 101
    functions (43 dedicated nodes, 50 library functions, 8 internal
    asymptotic helpers) with a `FuncSpec` table (name, parser names,
    argument count, sort sub-rank, LaTeX layout) in which every facet is
    mandatory; tests over every function check sort keys, display, parsing
    and LaTeX against the table.
  - The domain of the unknown in `solve` is an explicit `SolveCx`
    (`Domain::{Complex, Real, Integer}`) threaded through the solver,
    instead of three thread-local flags and a period argument that
    doubled as a domain switch; `reduce_inequalities` asks for real roots
    explicitly.  Every inversion asks one gate whether a range restriction
    may be used.
  - The memo of constant facts is keyed by a typed `FactKey` and stores
    `SignSet`s; eval's sign classes are `SignSet`s; certified evaluation
    exposes its strength of evidence (`Verdict`).
  - `Arena::canonical_cmp` (the canonical order of two expressions) and
    `ArenaOrder` (allocation order, for set identity only); a ratchet test
    rejects ordering by identifier numbers.
  - `base::cast` (`f64_to_i64`, `integer_span`): checked float-to-integer
    conversion; a ratchet freezes the remaining 90 rounded casts and 44
    guard-bit casts so they can only decrease.
  - `base::bigfloat`: the boundary to astro-float.  `BigFloat::pow` and
    `BigFloat::log` never return when the exact result is representable
    (`4^(1/2)`, `log(8, 2)`; upstream #31) and are disallowed by
    `clippy.toml` together with `convert_to_radix`; a CI canary checks the
    lint still fires.  A property test of astro-float 0.9.6 against exact
    rational arithmetic (11.2 M cases) and mpmath (1.05 M) found its
    arithmetic correctly rounded, its `Up`/`Down`/`ToZero`/`FromZero` modes
    directed (the documentation says "round half"), and `from_f64` halving
    subnormals (no symplex result affected; documented in the facade).
- **Internal type architecture (refactor wave 2).**
  - `#[derive(NodeShape)]` (doc-hidden, symplex-macros) generates the
    shape methods of `ExprNode` (children, rebuilding, compaction remapping,
    the binder tables) from its declaration — about 1,150 hand-written
    lines replaced, checked against the 0.48 code over every variant.
    `Arena::make` builds every rebuilt node through its variant's canonical
    constructor; a ratchet forbids raw construction of those variants.
  - The solvers return a `Solutions` outcome (`Complete`, `Partial`,
    `Refused`, with `Empty`/`All`/`Points`/`Families` root sets) merged by
    one `union`; the period-conflict thread-local and the collapsing
    `into_solutions` are gone.
  - Zero tests in limits and series return `Verdict<Truth>`; six
    hand-written Kleene logics became `Truth`.
  - The `Func` table gained the facets conjugation, real-on domain, parity,
    poles and constant folding, read by `conjugate`, evalf and the
    assumption system (one handler replaces three).
  - `Work`/`WorkScope` deterministic budgets carried by the arena;
    per-arena serials for memos; structured error variants instead of
    message matching.
- symplex-macros 0.3.5: the doc-hidden `#[derive(NodeShape)]`; `syn`'s
  `clone-impls` feature is now requested explicitly.

### Measured

- `tests/v36/` (0.49): 10 files, one per refactor workstream.  nextest
  14,454 tests (14 skipped), doctests 1,344 — run on a 64-core x86-64
  machine.
- Rubi harness: 30,753 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,013 / 0 wrong / 204 undecided; `--negative-params` 115
  real_verified, 0 wrong; CPU time unchanged within noise.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical after every workstream.  MSRV 1.93: `cargo check --all-targets`
  passes for all four crates.  `cargo semver-checks` against 0.48.0 (its
  202 checks of the public API): no semver update required — the breaking
  changes listed above are in behaviour and in items reached through
  `ExprView`.
- Golden-output harness (200,000 random expressions × 31 operations, each
  case in a fresh context): every change from 0.48 is one of the fixes
  above — wave 1 changed 252 outputs (240 `solve` answers that were a wrong
  `NoSolution` or an incomplete list, 12 limits at ∞), wave 2 4,861
  (refused partial `solve` answers, `conjugate` moved inside functions,
  newly decided realness, limits, derivatives and integrals of library
  functions), each reviewed against mpmath or SymPy.
- astro-float property test: 11.2 M exactly checked arithmetic cases and
  1.05 M transcendental cases against mpmath, 0 wrong.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s
  and 4 GB limits, built with debug assertions as CI builds them) on the
  release code: `fuzz_numdist` 96,348,990 inputs, `fuzz_refine`
  13,697,193, `fuzz_lambertw` 2,566,596, `fuzz_parser` 1,741,845,
  `fuzz_exact_matrix` 191,060, `fuzz_eigenvects` 164,880,
  `fuzz_calculus` 29,565, `fuzz_evalf` 27,772, `fuzz_poly` 17,447,
  `fuzz_roundtrip` 8,485, `fuzz_simplify` 4,477, `fuzz_integrate` its
  corpus of 4,525 inputs: 0 timeouts, 0 out-of-memory, and one overflow
  panic in `fuzz_parser`, fixed (`Γ` above the exponent range, below).
  The campaigns of the refactor found two more (an `i64` scale overflow in
  evalf's sums, a 66 s limit), both fixed below; the Fuzz workflow on the
  code after those fixes was green on all 12.  Replaying the
  `fuzz_integrate` and `fuzz_simplify` corpora takes the same CPU time as
  0.48 (654 s vs 665 s, 482 s vs 482 s).

- astro-float 0.9.5 → 0.9.6.  On 32-bit targets (wasm32) 0.9.5 used the
  64-bit word size in its decimal conversion, which silently corrupted
  float round trips (upstream #40/#47: `0.5` read back as `8`); 0.9.6 also
  fixes `BigFloat::cmp` against a zero right operand (#44) and adds
  overflow guards.  Results on 64-bit targets are unchanged (byte identity
  and the golden-output harness identical).

## [0.48.0] - 2026-10-13

Five gaps against SymPy closed, each with an independent oracle and 0
wrong answers in its hunt: `solve` returns the complex roots of an
unknown with no assumptions (`eˣ + 1 = 0` → `[iπ]`; it said "no real
solutions"), formal power series of `√x·eˣ`-type functions (they were all
`nan`), infinite sums that are polylogarithms (`Σ (1/2)^k/k² = π²/12 −
ln²2/2`; 6,119 refusals in the hunt → 0), the reciprocal and hyperbolic
forms of the Pythagorean identities in `simplify` (`sec²x − tan²x`,
`tanh²x + sech²x`), and `compile()` of `Si`, `Ci`, `Ei`, `li`, `Shi`,
`Chi`, `erfi` and the Fresnel integrals.

### Breaking (behaviour)

- `solve`: a symbol without assumptions is complex, so the range
  restrictions of transcendental inversions no longer claim "no solution"
  for it.  `eˣ + 1 = 0` gives the principal root `[iπ]`, `eˣ = −2` gives
  `[ln 2 + iπ]`, `cosh x = 0` gives `[±iπ/2]`, `sin x = 2` gives `[asin 2,
  π − asin 2]`, `2ˣ + 3ˣ = 0` gives `[iπ/(ln 2 − ln 3)]`, and substitutions
  keep complex preimages (`sinh x + tanh x` → `[0, iπ]`, `(2x + 8)(8 + eˣ)`
  → `[−4, ln 8 + iπ]`), as SymPy's `solve` and symplex's own
  `solve_as_set`.  Up to 0.47 these were `NoSolution("no real solutions
  …")` or lacked the complex roots.  For a symbol declared real nothing
  changes; `|x| = −1`, `√x = −1` and `eˣ = 0` stay `NoSolution`; the
  internal callers that need real roots (integration, limits, ODEs,
  inequalities) are unchanged.  Hunt (4,000 equations): false
  `NoSolution` 241 → 0, wrong roots 0.
- `simplify` returns shorter multiple-angle forms: `sin⁴x − cos⁴x` is
  `−cos 2x` (was `2·sin²x − 1`).

### Fixed

- `solve`: `tan x = ±i` has no solution; up to 0.47 it returned `[I*oo]`,
  and `solve_as_set` the image set `nπ + I*oo`.
- **Formal power series never `nan`**: up to 0.47 every function without
  a Laurent expansion gave `FormalPowerSeries(nan)` (`√x·eˣ`, `x^(1/3)·sin
  x`, `x^a·eˣ`, `exp(√x)`; in a hunt of 2,500 functions 1,916 were
  `nan`).  Now Puiseux series and symbolic powers expand (below), and a
  function with no such expansion (`ln x`, `exp(1/x)`, `|x|` at 0) is
  refused: `is_refused()`, a formal `Series` node from `truncate`, `Err`
  from the new `try_coefficient`/`try_truncate`.  Hunt: 584 → 2,255
  right, `nan` 1,916 → 0, wrong 0 (SymPy 1.14: 999 right, 37 wrong).
- **Series arithmetic on Laurent series** ignored the negative powers:
  `fps(eˣ/x).inverse()` was `1 − x/2 + x²/12` (it is `x·e⁻ˣ`), `fps(1/x)·
  fps(x)` was `0`, `d/dx fps(1/x)` was `0`.  A residue integrates to an
  exact `r·ln(x − a)` term.
- `simplify` proves the Pythagorean identities in their reciprocal
  guises: `sec²x − tan²x`, `1/cos²x − tan²x`, `sec²(x + 1) − tan²(x + 1)` →
  `1`, `tan²x + 1` → `cos(x)^(-2)`.  Up to 0.47 they stayed while `csc²x −
  cot²x` gave `1`: Fu wrote `tan` as `sin/cos` (TR2) only when its
  measure preferred it, which it never does; now always, as SymPy.

### Added

- **Hyperbolic identities in `simplify`** by Osborne's rule (SymPy's
  `hyper_as_trig`): `tanh²x + sech²x`, `coth²x − csch²x` → `1`, `cosh 2x −
  cosh²x − sinh²x` → `0`, `cosh⁴x − sinh⁴x` → `cosh 2x`, `4·cosh³x − 3·cosh
  x` → `cosh 3x`; next to exponentials in exponential form: `eˣ·cosh x −
  (e²ˣ + 1)/2` → `0` (SymPy 1.14 leaves it), `sinh x + cosh x` → `exp(x)`.
  Multiple angles from powers: `4·cos³x − 3·cos x` → `cos 3x`, `3·sin x −
  4·sin³x` → `sin 3x`.  Hunt (identity plus a random rational part, 2,000
  cases): reduced to the simple part 859 → 1,913, 0 wrong (SymPy 1.14:
  1,096 by its own measure).
- **Puiseux series and symbolic powers in `fps`**: `√x·eˣ = x^(1/2)·Σ
  xᵏ/k!`, `x^(1/3)·sin x`, `x^a·eˣ = x^a·Σ xᵏ/k!`, `exp(√x) = Σ
  x^(k/2)/k!`, `√(1 + √x)` (SymPy 1.14 refuses it), `cos √x = Σ
  (−1)ᵏxᵏ/(2k)!`; new accessors `offset()`, `ramification()`,
  `exponent(k)`.
- **Polylogarithm sums**: `Σ_{k≥lo} R(k)·Y^k` for a rational `R` whose poles
  are integers or half-integers closes by partial fractions into `Li_m(Y)`
  (`(Li_m(√Y) − Li_m(−√Y))/2` for half-integer poles): `Σ (1/2)^k/k² =
  π²/12 − ln²2/2`, `Σ (1/2)^k/k³ = Li₃(1/2)`, `Σ (1/2)^k/(k + 1)² = π²/6 −
  ln²2 − 1`, `Σ (1/(a + 1))^k/k² = Li₂(1/(a + 1))` for a positive `a`;
  ratios on the unit circle when `deg R < 0` (`Σ i^k/k = −ln(1 − i)`, `Σ
  e^(iπk/3)/k = iπ/3`, which SymPy 1.14 leaves unevaluated); rational sums
  with poles at integers and half-integers both (`Σ_{k≥1} 1/((2k − 1)k(k +
  3)) = 4/7·ln 2 − 11/126`; SymPy 1.14 gives `nan`).  Up to 0.47 all
  stayed unevaluated.  Hunt (8,000 sums): right 1,072 → 7,191, refused
  convergent 6,119 → 0, wrong 0 (SymPy 1.14: 85 wrong).  An unassumed
  symbolic ratio still leaves the sum formal, as `Σ x^k` does.
- **`compile()` of the exponential and trigonometric integrals**: `Si`,
  `Ci`, `Ei`, `li`, `Shi`, `Chi`, `erfi` and the Fresnel integrals compile to
  `f64` routines from DLMF series, continued fractions and asymptotic
  expansions: at most 9 ulps (2.1·10⁻¹⁵ relative) against mpmath over
  ~395,000 points, relative accuracy kept at the zeros of `Ei`, `li`,
  `Chi` and the first zero of `Ci`; NaN where the value is not real, −∞ at
  `Ei(0)`, `li(1)`, `Ci(0)`, `Chi(0)`.  Up to 0.47 they failed with
  `NotImplemented`.  (SymPy 1.14's `lambdify` cannot call `li`, `Shi`,
  `Chi`, returns nan for `erfi(30)` and `Ei(10⁵)`.)  Rust/C code
  generation of these functions is not available yet.

### Changed (performance)

- Fu builds its pattern rules once per call and caches TR0 and its
  measure: `simplify` takes 5% less CPU on the `fuzz_simplify` corpus and
  half the wall time on the simplify/trig tests, despite the new
  strategies.

### Measured

- `tests/v35/` (0.39–0.48): 57 files, 541 tests.  nextest 14,335 tests
  (14 skipped), doctests 1,333 — run on a 64-core x86-64 machine.
- Rubi harness: 30,753 verified, 115 real_verified, 0 wrong (unchanged);
  self-test 56,013 / 0 wrong / 204 undecided; `--negative-params` 115
  real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.  MSRV 1.93: `cargo check --all-targets` passes.
  `cargo semver-checks` against 0.47.0: no semver update required.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s
  and 4 GB limits) on the release code: `fuzz_numdist` 93,069,745 inputs,
  `fuzz_refine` 15,376,777, `fuzz_lambertw` 3,342,701, `fuzz_parser`
  2,286,758, `fuzz_exact_matrix` 221,618, `fuzz_eigenvects` 208,498,
  `fuzz_evalf` 73,646, `fuzz_calculus` 41,492, `fuzz_poly` 27,837,
  `fuzz_roundtrip` 24,769, `fuzz_simplify` 15,307, `fuzz_integrate` 5,862:
  0 crashes, 0 timeouts, 0 out-of-memory.  The Fuzz workflow on the
  release code (12 targets × 600 s on CI) was green on all 12.

## [0.47.0] - 2026-10-13

SymPy's own test suites as a yardstick: their integrals, equations,
inequalities, limits, series, sums and special values were run through
symplex, every answer checked independently (differentiation, quadrature,
substitution, mpmath), and the gaps and errors fixed — the integration
corpus 646 → 754 right of 1,052 (SymPy took 857 s of CPU, symplex 3 s),
the solver corpus 952 → 1,030 of 1,602, the limit/series/sum corpus
1,036 → 1,115 of 1,517.  Silent wrong answers removed: numbers for
divergent integrals (`∫_{−∞}^{∞} |x|/((x² + 1)π) dx` was 225.93),
`1e-05` parsed as `1·e − 5`, `erfc` on the imaginary axis with the wrong
sign, nested periodic equations missing periods, `∫₀^π sin²(kx)` as 0 for
integer `k`, a wrong antiderivative times `i` (`∫ i·√x·|√x| dx`).  The
nightly fuzzing no longer runs out of memory (the sanitizer's own
bookkeeping, not symplex); the runs that then completed, and the local
campaigns, found that antiderivative, an overflow, a hang and a
timeout, all fixed.  Every SymPy claim in the tests and docs was re-checked
against SymPy 1.14 (22 corrected; SymPy is the one that is wrong in
several).  Rubi: 30,753 verified (0.46: 29,529), 0 wrong.

### Breaking (behaviour)

- **Decimal exponents in literals**: `1e-05`, `2.5E3`, `3e+2` parse as the
  exact numbers they denote.  Up to 0.46 the parser had no exponents and
  read `1e-05` silently as `1·e − 5` (Euler's number) and `2e3` as `2·e3`
  (a symbol); `2e` and `2e+x` keep meaning `2·e`.
- `eval`: constant arguments give up their sign (`sin(−1)` → `−sin(1)`,
  `cos(−√2/2)` → `cos(√2/2)`), `sin`/`cos`/`tan` of `qπ` are reduced to the
  first quadrant, `exp(i·q·π)` to `q ∈ (−1, 1]`, `tan(i·x)` = `i·tanh x`,
  `floor`/`ceiling` of real constants fold, `log(b^k, b) = k`, `beta` of
  rationals through `Γ` (`beta(1, 5/2) = 2/5`), `exp(k·ln x) = x^k` for
  every `x` (as `exp(ln x) = x`; SymPy folds it too), `Eq(nan, a)` is
  `False` (as Boolean `simplify` said).
- Limits whose leading coefficient is a parameter of unknown sign answer
  `sign(a)·∞` (SymPy `oo*sign(a)`); they were refused.  `(−x)^x` and
  `(1 − x/2)^{3x}` at ∞ are refused (they were `∞`; SymPy `zoo`).
- Solution sets over ℝ keep `∩ ℝ` around members not known to be real
  (`x² + a`: `ℝ ∩ {±√(−a)}`); `|x² − 1|`-type integrands integrate to
  continuous piecewise antiderivatives (they were unevaluated).

### Fixed

- **Divergent improper integrals were numbers**: `eval_f64`,
  `eval_decimal` and `integrate_numeric` of `∫_{−∞}^{∞} |x|/((x² + 1)π) dx`
  gave 225.93 (the `f64` integrand is 0 once `x²` overflows), and `∫ (x +
  4)/(x² + 5)` over ℝ its principal value 5.62.  An `f64` value over an
  infinite range is served only when certified evaluations out to `2²⁰⁴⁸`
  show its tail is seen; a refused integral is `Divergent` when a
  comparison test proves it.  Hunt (400 improper integrals, 202 divergent
  by construction): numbers for divergent integrals 21 → 0, 174 proven
  divergent; SymPy returns a number for all 202.
- `erfc` on the positive imaginary axis had the wrong sign (`erfc(14i)`,
  and through it `uppergamma(−7/2, −401/2)`), wrong since 0.45.
- **Integration**: `∫ sin(kx)·sin(mx)` for integer `k`, `m` missed the case
  `m = ±k` (`∫₀^π` was 0, it is π/2): degenerate parameter values come
  from the factored denominator and integer parameters are sampled by the
  self-check; `∫₀^{2π} dt/(e^{it} − 2)` was 0 (it is −π: the logarithms of
  `u = e^{it}` jumped); an antiderivative with dilogarithms that jumped by
  π²/2 where the integrand is finite is refused (SymPy is wrong there too).
- **Limits**: constants vanishing identically in their parameters (`1 −
  sin²a − cos²a`) were taken as nonzero, hidden rational exponent ratios
  (`ln 3/ln 27`) as irrational, a turning phase `(−x)^x` as `∞`; Gruntz's
  representative of the most rapidly varying class depended on hash order
  (now SymPy's simplest member), exponentials of the class of ω were split
  (`exp(ψ(x)) − x` at ∞ was `∞`; it is −1/2); infinite constants inside an
  expression (`x − oo`, `(1 + x)^oo`); `Σ_{x=0}^{b−1} (x − b)⁻²` was `zoo`;
  series of order 0 returned 0; limits of unevaluated sums were 0.  SymPy
  limit/series/sum corpus (1,517 cases): right 1,036 → 1,115, refused 251 →
  183.
- **Solve, sets, inequalities**: nested periodic functions shared one
  parameter (`sin(cos x) = 1/2` lost all periods but one); periodic
  equations in a substituted unknown kept one member (`cot(eˣ) = 2`; 151
  hunter cases); poles inside a factor were roots; equal roots in
  different forms were listed twice; complex-valued inequalities (`{1, 2}`,
  was ∅); poles of both sides of an inequality kept (`x + 1/x > −2 + 1/x`);
  parametric Lambert sets take both real branches; `solve_as_set` decides
  exact zeros; rational Ferrari resolvent roots beyond 10⁶ are found (roots
  in ℚ(√2) instead of cube roots, as in 0.43).  SymPy solver corpus (1,602
  calls): right 952 → 1,030, wrong 20 → 3 (two `polysys` edge cases and
  one SymPy shares), refusals 314 → 255.
- **Tests and fixtures audited** against SymPy 1.14 and mpmath: 22 wrong
  SymPy claims in comments corrected (SymPy's Laplace transforms of `1/(t
  + 1)`, `sin t/(t + 1)` and Fourier transform of `1/(t² + 1)` at `ω < 0`
  are wrong, not equal to symplex's); two fixture values that were
  SymPy's errors corrected (`Mellin(1/(1 + x)²)` at `s = 1`, `Σ 1/√k`);
  the fixture generator keeps the corrections.
- **A wrong antiderivative times a non-real constant**: `∫ √3·i·√x·|√x|
  dx` was `√3·i·x²·sign(√x)/2`; at `x = −5/7` the integrand is the real
  `−1.2372` and the answer's derivative `+1.2372`.  `∫ √x·|√x| dx =
  x²·sign(√x)/2` differs from its integrand only where that is complex
  (`x < 0`), which the real-variable convention allows, but multiplied
  by `i` the integrand is real exactly there.  A constant factor that is
  not real, split off an integrand whose antiderivative is not analytic
  (`|·|`, `sign`, …), now has the product checked by differentiation
  (found by the CI Fuzz workflow; 0.46 gave the same wrong answer).
- `evalf` of `J_ν`, `Si`/`Ci` and `Ei` at arguments beyond `1.3·10¹⁹`
  whose power series is reached (`besselj(10²⁰, 10²⁰)`): the guard-bit
  count overflowed, a panic in builds with overflow checks (the CI Fuzz
  workflow's `fuzz_roundtrip` met it in canon's zero test); refused now,
  as release builds refused them.

### Added

- **Integration** (SymPy integration corpus, 1,052 problems: right 646 →
  754, wrong 5 → 0, refused-while-SymPy-answers 162 → 65; symplex 3 s of
  CPU, SymPy 857 s): by parts with `Ei`, `Si`, `Ci`, `li`, `Shi`, `Chi`,
  `Eₙ`, inverse hyperbolic functions as `u` (`∫ x·eˣ·ln x = (x − 1)eˣ ln x −
  eˣ + Ei(x)`); products of exponentials and sines/cosines over rational
  functions through `Ei` at complex points (`∫ eˣ cos x/x`, `∫ e^{−x} sin
  x/(x² + 1)`); `√(ax² + bx + c)` with numeric or symbolic coefficients;
  symbolic powers of linear terms; `u = xᵏ` and arguments of library
  functions as substitutions (`∫ x·J₁(x²) = −J₀(x²)/2`); `b^g` through
  `exp`; incomplete gamma; orthogonal polynomials of symbolic degree;
  Bessel power rules; Lambert W; `δ` with several roots; `|g|`, `sign`,
  `H`, `min`/`max` with several roots split continuously.  Definite
  integrals: the integration variable in the bounds, exponential decay at
  ∞ (moments of the normal distribution with symbolic μ, σ), `∫₀^∞ ln(x +
  1)/(x² + 1) = π ln 2/4 + G`, kink-aware quadrature guard.
- **Periodic inequalities over every period**: `sin x > 1/2` is the image
  set `⋃ₙ (π/6 + 2nπ, 5π/6 + 2nπ)` (refused; SymPy's `solveset` gives one
  period); exponentials of different bases, several `|·|`, `erf`/`erfc` and
  their inverses, `LambertW`, `atan2`, `x^c`, `binomial(x, k)`, three or
  four square roots, trigonometric multiples with a common factor.
- **Limits and series**: `Si`/`Ci` along horizontal lines, Fresnel and
  Bessel functions at infinity, points `d·∞`, symbolic exponents,
  `binomial` and `fibonacci`/`lucas` at infinity; Gruntz depth 15 → 30
  (the limits 8.2–8.18 of Gruntz's thesis); series at ±∞ of `uppergamma`,
  `besselk`, `besseli`, `erfc` products; `limit(1/(acosh(2i + ix) −
  acosh(2i)), x, 0, −)` 14 s → 24 ms.
- **evalf**: `sin`/`cos`/`tan` of huge inexact arguments (`sin(E·10¹⁰⁰)`),
  `erf(x) − 1` for 84 < x < 38000 (`−6.406·10⁻⁴³⁴⁶` at 100; SymPy
  `0.e-125`).  SymPy special-value corpus: exact folds 569 → 674 of 854,
  0 wrong.

### Changed (performance)

- Realness of Ferrari radicands by the cyclotomic test first (`solve` of
  a septic 33 → 7 ms, as in 0.43); the directions of `re(g)·∞` and
  `im(g)·∞` from one memoised value (parser benchmark 205 → 125 ms).
- `∫ N(x)/D(x) dx` with `D` over ℚ and a numerator whose coefficients are
  constants, not all rational (`(t⁸ + t⁷/e)/(t¹² + 1/2)`): one rational
  integration per distinct constant, where the search went through
  nested by parts for the same answer (6.4 s → 0.012 s; `∫ (√x + 1/e)/(x³
  + √2·i/2) dx`, whose substitution leads there, 3.6 s in 0.46 → 0.041 s;
  `∫ (e·x³ + π)/(x² + 1)³ dx` gets a 94-character answer, was 234).
- Gruntz's last-resort series expansion stops adding terms after 20,000
  new expression nodes (those that find a leading term take tens):
  `series(sign(asin(asin(x))), x, 1, 3)` built coefficients like
  `π⁸⁹·(1 − π²/4)^(−179/2)` for 22 s before refusing (since 0.43; a CI
  Fuzz timeout), now 0.7 s, the same answer.

### Measured

- `tests/v35/` (0.39–0.47): 52 files, 498 tests.  nextest 14,290 tests
  (14 skipped), doctests 1,330 — run on a 64-core x86-64 machine.
- Rubi harness: 30,753 verified (0.46: 29,529), 115 real_verified (was
  91), 0 wrong; self-test 56,013 / 0 wrong / 204 undecided;
  `--negative-params` 115 real_verified, 0 wrong (it caught 4 wrong
  answers of the development code, fixed before the release: the
  logarithmic substitution with a non-real exponent).
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.  MSRV 1.93: `cargo check --all-targets` passes.
  `cargo semver-checks` against 0.46.0: no semver update required.
- Fuzzing (64-core x86-64 machine, all 12 targets, two forks each, 10 s
  and 4 GB limits): the campaigns on the development code found a
  `fuzz_simplify` timeout (`acosh(((x^(−3/4))^(−3/2))^(−3/2))`, 60 s:
  the realness test ran an exact radical walk before looking at the
  certified value), a slow `fuzz_integrate` unit (`∫ (√x + e⁻¹)/(x³ +
  √2·i/2) dx`, 10 s; see *Changed*) and a `fuzz_evalf` timeout
  (`floor(Shi(12!))`: the new integer-part fold raised 10 to the power
  208,027,742 before it looked at the size); all fixed.  The campaign on
  the release code: `fuzz_numdist` 93,370,830 inputs, `fuzz_refine`
  17,386,008, `fuzz_lambertw` 3,279,462, `fuzz_parser` 2,197,639,
  `fuzz_exact_matrix` 219,559, `fuzz_eigenvects` 208,435, `fuzz_evalf`
  78,510, `fuzz_calculus` 42,496, `fuzz_poly` 27,847, `fuzz_roundtrip`
  26,211, `fuzz_simplify` 14,337, `fuzz_integrate` 5,384: 0 crashes, 0
  timeouts, 0 out-of-memory.
- The CI Fuzz workflow ran `fuzz_integrate` out of memory while it
  replayed its corpus (4,098 MB of 4,096 at about 4,400 inputs;
  `fuzz_calculus` reached 3,994 MB).  Not symplex: the same replay
  without AddressSanitizer stays at 76 MB, and no input needs more than
  68 MB alone; the sanitizer keeps the stack of every distinct
  allocation site (30 frames each, never freed), which grows with the
  number of code paths.  The workflow now keeps 5 frames and a 64 MB
  quarantine.  Its next runs found the `besselj` overflow, the series
  timeout and the wrong antiderivative above; the run on the release
  code was green on all 12 targets, peak memory 196–600 MB per target
  (`fuzz_integrate` 416 MB; it was 4,098 MB).

## [0.46.0] - 2026-10-12

Decisions that agree with each other, statistics without silent errors,
integrals and transforms by residues.  `eval`, `equals`, the `is_*`
queries, `sign` and `solve` now give the same answer about the same
constant (a hunter over 7,800 constants: 513 wrong decisions and 8,916
contradictory ones → 0; sums of arctangents decided exactly).
Statistics: mixtures with overlapping supports counted the overlap twice,
odd powers of variables with negative values took complex roots, and
divergent expectations came out finite — all wrong without a warning,
now right.  Improper integrals of rational functions times `cos`, `sin`
or `ln` are found by residues and keyhole contours, and Fourier, Mellin,
Laplace and z-transforms of rational functions are closed forms (2,375 of
4,000 hunter cases, up from 1,326; 0 wrong).  ODEs gain the Green's
function method (`y″ + y = eˣ/x`, which SymPy 1.14 answers only with
Meijer G-functions) and recurrences trigonometric forcing (refused by
SymPy 1.14's `rsolve`).  Plots no longer join curves across undefined
gaps.  Rubi: 29,529 verified, 0 wrong.

### Breaking (behaviour)

- The assumption queries of constants decide what `eval` decides:
  `cos(π/16).is_positive()` and `(cos(π/7) − 9/10).is_positive()` are
  `Some(true)` (`None` in 0.45; SymPy `True`), `(cos(π/16) − √(2 + √(2 +
  √2))/2).is_zero()` is `Some(true)`, by a certified value or, for a value
  0 to its precision, by the exact zero tests (memoised per context; the
  structural assumption cache is untouched).  `Ex::equals` asks `eval`'s
  decision of `Eq` for constants (`(cos(π/16)² − (2 + √(2 + √2))/4)
  .equals(0)`: `None` → `Some(true)`).
- `W_k(y·e^y) = y` for every real `y = r·ln m` (`r`, `m` rational) and
  `c·e^c` (real constant `c`), on the branch the sign of `y + 1` decides:
  `lambertw(√2·ln(2)/2)` → `ln(2)/2`, `lambertw(−2·ln(5/2)/5)` →
  `−ln(5/2)`, `W₋₁(−3√2·ln(2)/8)` → `−3·ln(2)/2` (they stayed, as in
  SymPy).
- `solve_general` refuses a constant member that is 0 to every precision
  without being decided, as `solve` does, and both decide exact zeros:
  `x − atan(1/2) − atan(1/3) + π/4` for a positive `x` has no root
  (`solve_general` returned the member 0, `solve` refused; SymPy returns
  the root 0, which is not positive).
- Statistics: `Mixture::support()` merges overlapping pieces; densities
  at a finite end of the support are the one-sided limit (log-normal and
  F at 0 were `NaN`, Gamma/Beta/Weibull with shape below 1 `zoo`).
  Exports: JSON writes `null` for NaN/∞, TSV escapes `\t`, `\n`, `\\`.
  `ConstDim` arithmetic saturates (it panicked in debug builds and wrapped
  in release); new `checked_mul`/`checked_div`/`checked_pow`.
- `re`/`im` of `acosh(i·v)` for a real `v ≠ 0` are `asinh|v|` and
  `sgn(v)·π/2` (opaque before; mpmath to 30 digits).

### Added

- **Sums of arctangents of rationals decided exactly** (the argument of
  `∏(qᵢ + i·pᵢ)^{nᵢ}` in ℤ[i]): `Eq(atan(1/2) + atan(1/3), π/4)`, Machin's
  formula, `atan(2) + atan(3) ≥ 3π/4`, also beside trigonometric radicals
  (SymPy `equals`: `None`).
- **Improper integrals by residues**: `∫_{−∞}^{∞} R(x)·cos kx dx` and
  `R(x)·sin kx` for a rational `R` over ℚ and a real `k` of known sign
  (Jordan's lemma; poles in radicals or `RootOf`, placed by certified root
  balls, principal parts exact in ℚ(ρ)), half of it for an even or odd
  integrand on `[0, ∞)`, a simple pole at 0 next to `sin` by its half
  residue; `∫₀^∞ R(x)·ln x dx` by the keyhole contour and `∫_c^∞` by `x =
  1/u`: `∫ cos 2x/(x² + 2) = πe^{−2√2}/√2`, `∫ cos x/(x² + 1)² = π/e`,
  `∫₀^∞ sin x/(x(x² + 1)) = π(1 − e⁻¹)/2`, `∫₀^∞ ln x/((x + 1)(x + 2)) =
  ln²2/2` (refused in 0.45).  Limits of `Si`, `Ci`, `Ei` at ±∞ along
  horizontal lines and of `Ei` along complex rays.
- **Transforms of rational functions**: Fourier (`1/(t² + 1)` →
  `πe^{−|ω|}`; principal value at simple real poles), Mellin (with its
  strip), Laplace (`L{1/(t + 1)} = eˢ·E₁(s)`, continued analytically for
  poles with a positive real part; also `R(t)·cos bt`, `R(t)·sin bt`),
  Mellin of `e^{−αx}·cos/sin βx`; z-transform of `a^{cn+d}`, `e^{cn+d}`,
  `sinh n`, `C(n + 2, 2)`, `1/(n + k)` ("cannot transform 2^(−n)" before).
  Hunter (4,000 integrals and transforms, mpmath at 30 digits and round
  trips): closed forms 1,326 → 2,375, refused 1,456 → 491, wrong 0; all
  261 divergent integrals reported divergent.
- **ODEs by the Green's function**: linear constant-coefficient equations
  of order ≤ 6 whose forcing is outside undetermined coefficients:
  `y″ + y = eˣ/x` → `Ei((1 ∓ i)x)` terms, `y‴ − y′ = 1/x`, `y″ + y = sin
  x/x` → `Si(2x)` (refused; SymPy 1.14 answers the first with Meijer
  G-functions).  Undetermined coefficients with irrational rates,
  hyperbolic and power forcing (`e^{√2x}`, `x·e^{√2x}` with exact
  resonance, `cos(√2·x)`, `sinh x`, `2ˣ`; all refused).  Biquadratic
  characteristic polynomials in radicals instead of `RootOf`; Cauchy–Euler
  forcing `√x` (SymPy: `NotImplementedError`).
- **`rsolve` with trigonometric forcing** `poly(n)·bⁿ·cos(θn)`,
  `sin(θn)` (`cos(nπ/2)`, `2ⁿ·cos(nπ/3)`, `sin n`, resonance included;
  SymPy 1.14 refuses them) and products of exponential bases (`(−√2)ⁿ`).
  ODE/recurrence hunter (1,600 cases): refusals 115 → 3, hangs 10 → 0,
  wrong 0.
- Statistics: the Pareto characteristic function in closed form (with
  the incomplete gamma at complex arguments); `E[e^L]`, `E[cos L]`,
  `E[sin L]` of linear forms in independent variables from the marginal
  generating functions (`E[cos(X + Y)]` of two Poissons hung).

### Fixed

- **Statistics, silent wrong values**: mixtures whose components'
  supports overlap counted the overlap twice (`E[cos X]`, the entropy
  and `E[X | X > ½]` of ½U(0, 2) + ½U(1, 3) were 0.0862, ln 4 and 71/28;
  now 0.0522, 1.0397, 47/28; the variance of ⅓Gamma(2, 2) + ⅔Tri(2, 6,
  2) was 14.03, it is 272/81); `X³` and other odd powers of a variable
  with negative values took the complex cube root (the CDF of `X³` for
  t(3) at 3 was −0.1225, it is 0.8775; Cauchy CDFs came out complex);
  divergent expectations of non-polynomial functions were finite (`E|X −
  1|` of a Cauchy was 225.93; now ∞).  Negative-binomial CDFs beyond 64
  atoms by `1 − I_{1−p}(k + 1, r)` (`cdf(1000)` took over 10 s; a quantile
  past 10⁴ atoms was refused).  Hunter: compositions wrong 50 → 0, hangs
  35 → 0; families wrong 11 → 0.
- **Plotting**: curves were joined across undefined gaps (`ln(x² − 1)`
  across (−1, 1)); the sampling grid was unbounded (`sin(1000x)` on [0,
  10⁶] asked for 3·10⁹ points; [−10³⁰⁰, 10³⁰⁰] panicked); TikZ printed
  values below 5·10⁻⁷ as 0 and `inf` inside `\addplot`; SVG had NaN
  coordinates near ±10³⁰⁸; JSON exports were invalid (bare NaN);
  Markdown, LaTeX, TSV and CSV did not escape their special characters.
  Hunter: wrong 401 → 6 (narrow spikes the sampling misses), hangs 12 →
  0.
- **Decisions that disagreed with each other** (hunter: 7,800 constants;
  `eval` of `Eq`/`Ne`/orders, Boolean `simplify`, `equals`, `is_*`,
  `sign`, `solve`; mpmath at 60 and 90 digits): wrong 513 → 0, undecided
  59,104 → 3,255, partly decided questions 8,916 → 25.  The cyclotomic
  zero test no longer depends on which side of a relation is written
  first (`a < b` was decided where `a > b` stayed); `sign` uses the same
  zero tests as `Eq`; `W₀`, `W₋₁` are real on their real ranges.
- A definite integral whose antiderivative is complex at the endpoints
  was refused (the test for a negligible imaginary part looked for `I` in
  a value printed with `i`): `∫₀¹ x·sin 2x/(2(x² − x − 1)) dx`.  Complex
  endpoint values are accepted, refused where a branch argument meets its
  cut from off the axis; a non-real value of a real integral is refused;
  the cuts of `polylog`, `Chi`, `Eₙ`, `Y_ν`, `K_ν` and the incomplete
  gamma functions are checked along the path.
- **Initial-value problems that hung**: 4×4 systems with irreducible
  quartic characteristic polynomials (now `e^{At}·x₀`), recurrences whose
  data lie in a number field (`a(n+4) − 2a(n) = 2 sin(nπ/6)`), Cauchy–Euler
  equations with `RootOf` exponents (5 s → 0.25 s, debug).
- `lowergamma(n, z)` at a small complex or negative `z` stays for `evalf`'s
  series instead of a closed form losing up to 1,200 bits
  (`lowergamma(30, (−13/100 + 99i/100)/10¹¹)` was `PrecisionExhausted` at
  43 digits).
- The limit of `1/(acosh(2i + ix) − acosh(2i))` at `0⁺` is `∞` in 23 ms
  (12.6 s in 0.45, unevaluated in 0.43).

### Changed (performance)

- The Risch tower reads only the verdict of its Rothstein–Trager step
  (the search for rational roots of a resultant of degree ≥ 2 never
  decided it): `∫ (x + 1)/((x + √x)·ln x) dx` 39 → 11 ms, `∫ (x − 3)/((−x −
  1)(√x − ln x)) dx` 67 → 14 ms (same answers, release CPU).
- `solve` over number fields places each algebraic number in `ℚ(α)`
  without an exact zero test when `α` is a sum of them of full degree, and
  tests other candidate roots numerically first: `(x − ∛2)·(x − 1 + i)²`
  expanded 0.22 s → 7 ms.
- A product with `zoo` no longer evaluates `Γ`, `z!`, `eᶻ` or `bᶻ` to learn
  whether it vanishes: the parser fuzz corpus 51 → 29 s of CPU (0.43: 40
  s).
- `integrate_definite` evaluates a closed form once for its realness and
  quadrature checks (definite-integral hunter 48.7 s → 35.5 s).

### Measured

- `tests/v35/` (0.39–0.46): 47 files, 426 tests.  nextest 14,218 tests
  (14 skipped), doctests 1,330.
- Rubi harness: 29,529 verified, 91 real_verified, 0 wrong; self-test
  56,013 / 0 wrong / 204 undecided; `--negative-params` 91 / 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical (on aarch64 and on x86-64).
- `cargo semver-checks` against 0.45.0: no semver update required.
- MSRV 1.93 (`cargo check --all-targets`, all crates): passes after a
  fix (an `if let` match guard in `laplace.rs`).
- Fuzzing: the Fuzz workflow on the release code (12 targets × 600 s on
  CI) was green on all 12.  The local campaign moved to a 64-core x86-64 machine:
  all 12 targets together, two forks each, a 10-second and a 4 GB limit
  (`fuzz_simplify` and `fuzz_integrate` 15 minutes, the others 10):
  `fuzz_numdist` 96,975,130 inputs, `fuzz_refine` 18,317,147,
  `fuzz_lambertw` 3,508,447, `fuzz_parser` 1,855,814, `fuzz_exact_matrix`
  232,626, `fuzz_eigenvects` 218,247, `fuzz_evalf` 78,309,
  `fuzz_calculus` 45,012, `fuzz_roundtrip` 37,317, `fuzz_poly` 31,231,
  `fuzz_simplify` 14,539, `fuzz_integrate` 8,453: 0 crashes, 0 timeouts,
  0 out-of-memory.

## [0.45.0] - 2026-10-12

Special functions at complex arguments, number fields in solving and
integration, exact trigonometric decisions.  `evalf` evaluates the
exponential integrals, incomplete gamma, Bessel, Airy and Fresnel
functions at complex arguments with proven error bounds (hunter: 1,896
refusals → 0, no wrong digit) and `ζ` far up the critical strip
(Riemann–Siegel).  Equations and partial fractions work over number
fields (`sin 4x = √3·sin x`, `apart` with parameters and radicals);
antiderivatives use `Ei`, `Si`, `Ci` at irrational and complex points
(`∫ eˣ/(x² + 1)`, `∫ e^{2x}/(x² − 2)`); `eval` decides equalities of
trigonometric values in radicals exactly (`cos(π/16) = √(2 + √(2 +
√2))/2`); symbolic 4×4 eigenvalues come by Ferrari's formulas.  Wrong
answers removed: roots on the boundary of a declared domain (a root
equal to 0 for a positive unknown), non-real members of real solution
sets, an argument error dropped from the bounds of the ζ family.  Two
limits that hung in 0.44 (a regression found by comparing 0.43 and 0.44
on every fuzz corpus) answer in 0.3 s.  Rubi: 29,529 verified, 0 wrong.

### Breaking (behaviour)

- `exp(k·ln z) = z^k` also for a symbolic `z` known to be nonzero
  (`exp(2·ln p)` → `p²`, `exp(ln p + ln x)` → `p·x` for a positive `p` and
  a nonzero `x`; SymPy folds it for every `z`).  In 0.44 only constants
  folded (the Gruntz rewrite mishandled the fold before 0.44).
- `Ex::solve` refuses a constant root that is 0 to every precision but not
  decided (it was returned); real solution sets of non-linear families
  print as `(-oo, oo) ∩ ImageSet(…)`; polynomials over number fields with
  an irreducible factor of degree ≥ 5 return `RootOf`s instead of an
  error.
- `sign` of a constant that is exactly zero without being written 0 is
  `0` (`sign(cos(π/16) − √(2 + √(2 + √2))/2)` stayed).

### Added

- **`evalf` of the exponential integrals, incomplete gamma, Bessel, Airy
  and Fresnel functions and `binomial` at complex arguments** (refused
  before: `Ei(1 + i)`, "Ei of complex argument not yet supported in
  evalf"), and at negative real arguments where the value is complex
  (`expint(1, −1) = −Ei(1) − iπ`, `li(−2)`, `besselk(0, −2)`), on the
  principal branch from above as mpmath and SymPy.  Series with proven
  tails; asymptotic expansions with proven remainders (Olver's for `K_ν`,
  a ray-integral bound for `Γ(a, z)`).  Sums of conjugate pairs are
  exactly real (`Ei(1 + i) + Ei(1 − i)`).  Hunter (2,400 results, 15–50
  digits, mpmath at two precisions): evaluated 498 → 2,394, refused 1,896
  → 0, wrong 0; a second hunter of hard cases (inexact parts, near cuts
  and zeros, orders −80…120, `|z|` from 10⁻⁴⁰ to 3·10³) 2,960 evaluated,
  0 wrong.
- **`ζ(s)` far up the critical strip** by the Riemann–Siegel formula with
  Arias de Reyna's error bounds (mpmath's `rs_zeta`): `ζ(1/2 + 10⁶i)`
  refused → 30 ms, `ζ(1/2 + 4·10⁵i)` 1 s → 54 ms, up to `|t| ≈ 6·10¹⁰`.
  `erf`, `erfc`, `erfi` of large complex arguments by the asymptotic
  expansion of `erfc` (`erf(30 + 31i)` exhausted the precision);
  `erfinv(1 − 10⁻¹⁰⁰⁰)` from the exact complement (exhausted the
  precision).
- **Special-function antiderivatives at algebraic points**: `∫ R(x)·f(a·x +
  b) dx` for `f` = `exp`, `sin`, `cos`, `sinh`, `cosh` and a rational `R`
  whose denominator has a factor irreducible over ℚ of degree ≥ 2:
  partial fractions over ℚ, poles of higher order lowered as Hermite's
  reduction does, then each simple fraction summed over the roots of its
  factor (residues `A·g′⁻¹ mod g`, Bronstein's full partial fractions), in
  radicals or as a `RootSum`: `∫ e^{2x}/(x² − 2) = √2/4·(e^{2√2}·Ei(2x −
  2√2) − e^{−2√2}·Ei(2x + 2√2))`, `∫ eˣ/(x² + 1)` (`Ei` at `x ± i`, now
  that those evaluate), `∫ sin x/(x² − 2)`, `∫ eˣ/((x + 1)(x³ − 3x² +
  1))`, `∫ exp(tan t) dt`.  `∫ ln(a·x + b)·R(x) dx` by Hermite's reduction
  and `∫ ln u/(u − c) = ln u·ln(1 − u/c) + Li₂(u/c)`: `∫ ln x/(x² + 1)`,
  `∫ ln(2x + 1)/(x − 3)`, `∫ ln x/(x⁵ − x + 1)`.  All unevaluated in
  0.44 (SymPy 1.14 leaves the `exp`/`sin` examples too).  Hunter (800
  integrands, mpmath: derivative, quadrature, complex points): closed
  forms 19 → 328 before `Ei` at complex points evaluated, wrong 0, jumps 0.
- **`partial_fractions` with parameters and radicals together**, over
  `ℚ(y)(α)`: `a/((x − √2)(x + 1))` → `(a√2 − a)/(x − √2) + (a −
  a√2)/(x + 1)` (returned unchanged before, as by SymPy's default
  `apart`).
- **Equations with algebraic coefficients are solved over their number
  field**: a substituted polynomial in `tan(x/2)`, `eˣ` or `cos x` is
  factored over ℚ(√3, ∛2, …) (Trager) and solved by the quadratic formula,
  Cardano (trigonometric form for three real roots), `t²`-factors or the
  norm, every root verified.  `sin 4x = √3·sin x` gave `[π]` in 0.43 and
  was refused in 0.44; its real principal solutions are now `−π/6`, `0`,
  `π/6`, `π` (with four complex `2·atan(…)` for an unassumed `x`; SymPy
  `[0, pi]`).  `(x − ∛2)(x − i)²`
  and `x⁵ + √2·x + 1` (`RootOf`s of the norm) are solved.
- **Lambert forms with a power in the exponent**: `x·e^{x²} = c` →
  `c·exp(−W(2c²)/2)` (SymPy's form), `x·e^{−x²} = 1/4` (both real
  branches), `x²·e^{√x/2} = 2`, `(x² + 1)·e^{x²} = 3`, `x·ln²x = c`, `x⁴ =
  2^{x²}`; refused before.  Hunter (5,000 equations; substitution,
  SymPy `solveset`, a real-root scan): refused 1,642 → 318, wrong 4 → 0.
- **Exact decisions between trigonometric values and radicals**: `eval`
  and Boolean `simplify` decide `Eq`/`Ne`/orders between constants built
  from `sin`, `cos`, `tan` at any rational multiple of π, `i`, `(−1)^q`,
  nested radicals and Cardano roots, exactly in the cyclotomic field
  ℚ(ζ_N) with the radicals adjoined (zero test by norms, certified values
  choosing the vanishing conjugate): `Eq(cos(π/16), √(2 + √(2 + √2))/2)`,
  `cos(π/7)·cos(2π/7)·cos(4π/7) = −1/8`, `cos(π/14) = √((1 + cos(π/7))/2)`,
  Gauss's `cos(2π/17)` and `2cos(2π/7)` against Cardano's formula stayed
  relations (SymPy `simplify`: `True`).  Hunter (6,000 relations, SymPy
  `evalf` at 100 digits): decided 1,789 → 2,937, undecided equalities 897
  → 13, 0 wrong.
- **General symbolic quartic eigenvalues** (SymPy's `roots_quartic`):
  Ferrari's formulas, or Descartes–Euler when the resolvent has a root
  rational in the symbols, checked at sample points of the symbols;
  eigenvectors, `diagonalize`, `StateSpace`/`TransferFunction` `poles`
  follow (refused in 0.44).  Hunter (1,157 matrices and transfer
  functions, numpy as oracle): correct 516 → 943, refusals 641 → 214, 0
  wrong.

### Fixed

- **Wrong solutions on the boundary of the domain**: `W_k(y·e^y) = y` is
  recognised exactly, so `2·2ˣ + 4x − 2 = 0` for a positive `x` no longer
  returns `1/2 − W(√2·ln(2)/2)/ln 2` (which is 0); a root that is 0 to
  every precision is refused rather than returned.  `solve_as_set(sin(x²)
  − 1/2)` for a real `x` contained `i·√(11π/6)` (non-linear families were
  taken for arithmetic progressions, `ℝ ∩` was dropped around image sets,
  and intervals never excluded a non-real number; SymPy has the same
  wrong set).  `x·e^{x²} − c > 0`: a far sample point no longer costs
  seconds.
- **The error bound of `ζ`, `η`, `ψ⁽ᵐ⁾`, `Γ`, `B` and complex-order
  `polylog` at an inexact argument** dropped the argument's error once its
  radius fell below 2⁻¹⁰⁷⁴ (`ζ(√2/2 + 200000i)` was printed without a
  bound on `ζ′`, after 20 s; now 22 ms).
- `matrix_sqrt`/`matrix_log` of a real (non-Hermitian) matrix with a
  negative eigenvalue in Cardano form (`[[3, 1 + √2, 2], [3, −2, √2/2],
  [√2/2, −2, √3]]`) returned entries that did not evaluate
  (`PrecisionExhausted`): the eigenvalue is proved real (its conjugate is
  an eigenvalue and no other lies near it).  Hunter: refusals 55 → 3
  (singular).
- **Limits that hung or were refused after seconds** (0.43 and 0.44
  compared on the fuzz corpora, the Rubi suite and the limit hunters):
  `x/(acosh(c + i·x) − acosh(c))` at `0±` for `c` = `±2i`, `i/2`, `acosh
  0` hung (16 hunter cases; 0.43 answered them in 0.3 s, 0.44 took more
  than 45 s each in a debug build; now 0.3 s): of a product whose factors
  tend to `0` and `∞` the limit of the infinite factor was completed by
  its imaginary part, which vanishes identically here (`acosh(iy) = asinh
  y + iπ/2`), and the Gruntz algorithm expanded it at growing precision.
  A product uses only the directions of its infinite factors, which are
  now taken without that search (`Γ(−2 + ix)·ix` at `0`: 0.14 s → 2 ms).
  `lim_{x→π} (atanh(xˣ) − atanh(π^π))/(cos(xˣ) − cos(π^π))` was refused
  after 4 s ("maximum recursion depth exceeded"); it is `1/((π^{2π} −
  1)·sin(π^π))` (mpmath; SymPy 1.14 returns `oo*sign(c)` with `c` exactly
  0 — no value), found in 0.4 s: an
  argument real near the point (`xˣ` at `π`) stays on the cut of `atanh`,
  where the principal values are continuous (realness was asked for
  every real `x`); `ln π + 1` has a known sign (`1/(cos xˣ − cos π^π)`
  at `π⁺` was refused; it is `∞`); and the Gruntz test for an expression
  vanishing to a positive order tries a short expansion before ten terms.

### Changed (performance)

- Rational functions over ℚ are no longer integrated by parts: the
  algebraic remainder of `∫ dx/(x⁵ + x + 2)` went 8 levels deep through by
  parts and sum distribution before giving up (same answers): 0.59 → 0.20
  s; `∫ ln(x + x⁻³ − 1)` 0.49 → 0.18 s, `∫ x³/(x⁴ − x³ + 1)` 0.50 → 0.18
  s (release CPU).
- An integrand free of the variable gets no degenerate parameter cases:
  `∫ (cosh⁴(a + bx) − sinh⁴(a + bx))/(cosh⁴(a + bx) + sinh⁴(a + bx)) dx`
  wrapped its `b = 0` branch in 8 nested cases `a ≠ −ln(RootOf(…))` where
  the integrand is undefined (Rubi 6.7.1 #1052: 6 ms in 0.43, 0.2 s in
  0.44).

### Measured

- `tests/v35/` (0.39–0.45): 41 files, 372 tests.  nextest 14,152 tests
  (14 skipped), doctests 1,327.
- Rubi harness: 29,529 verified (0.44: 29,525), 91 real_verified, 0
  wrong.  Self-test: 56,013 verified (was 55,624), 0 wrong, 204
  undecided (was 593).  `--negative-params`: 91 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- Speed against 0.43 (every fuzz corpus unit replayed in both releases):
  total CPU within ±20 % per target (`fuzz_parser` +19 %, `fuzz_poly`
  +19 %, `fuzz_roundtrip` −11 %); Rubi CPU 619 s → 612 s with 6 jobs.
- `cargo semver-checks` against 0.44.0: no semver update required.
- Fuzzing: the Fuzz workflow on the release code (12 targets × 600 s on
  CI) was green on all 12.  Locally all 12 targets ran together with a
  10-second and a 2.5 GB limit (`fuzz_simplify` and `fuzz_integrate` 15
  minutes, the others 10): `fuzz_numdist` 17,284,662 inputs,
  `fuzz_refine` 11,767,508, `fuzz_lambertw` 2,802,388, `fuzz_parser`
  920,646, `fuzz_eigenvects` 268,599, `fuzz_exact_matrix` 230,678,
  `fuzz_evalf` 93,624, `fuzz_roundtrip` 60,451, `fuzz_calculus` 45,499,
  `fuzz_poly` 28,573, `fuzz_integrate` 24,666 (6,230 in 0.44: its corpus
  replays faster), `fuzz_simplify` 18,615: 0 crashes, 0 timeouts, 0
  out-of-memory.

## [0.44.0] - 2026-10-12

Thirteen areas hunted by five agents at a time.  Silent wrong answers
removed: summation case splits the parameters cannot reach and products
of roots wrong in sign; `xˣ = c` missing its integer roots; limits like
`x·exp(ln Γ(x) − ln Γ(x+1))` at ∞ (was ∞, it is 1); `integrate_numeric` returning 1.99999999 for
`∫₀¹ dx/√(1 − x)` with a tiny error estimate (179 values beyond their
tolerance, 467 understated estimates → 0); series and limits on the
wrong side of branch cuts (`ln(−1 − i·x⁶)`, `li(x)` at `0⁻`); `asech` at
the infinities; `ζ` next to its trivial zeros.  Needless refusals
removed: eigenvalues of symbolic 3×3 matrices (Cardano), ODEs with
irreducible characteristic polynomials and Riccati equations, Poisson
and negative-binomial entropies, infinite products, `bernoulli(n)` up to
30,000, limits whose leading terms cancel, Lambert-form equations
(`x² = 2ˣ`), special-function antiderivatives (`∫ e^{12x}/x = Ei(12x)`,
`∫ ln(1 − x)/x = −Li₂(x)`, Fresnel, `erf`), `evalf` of `ζ` and its
relatives at complex arguments and of slowly converging sums.  A limit
that took 111 s (found by the Fuzz workflow) takes 0.1 s.  Rubi: 28,807
→ 29,525 verified, still 0 wrong.

### Breaking (behaviour)

- Canonical forms: `(−1)^q` and `i^q` reduce their exponent when built
  (`(−1)^(59/3)` → `−(−1)^(2/3)`, `i^(7/3)` → `−i^(1/3)`, SymPy's
  rules); `(−r)^(p/q)` of a negative constant splits off `(−1)^(p/q)`
  (`√(−π)` → `i·√π`).  `sign`, `Heaviside`, `Min`/`Max` of real constants
  fold.  `arena.sign_of_real_constant` gives a sign only for a constant
  known real by the assumptions.

### Added

- **Eigenvalues of symbolic 3×3 and 4×4 matrices in radicals** (SymPy's
  `roots_cubic`): an irreducible symbolic cubic characteristic polynomial
  is solved by Cardano's formulas (`[[2, k+1, k−1], [2, −k−3, k+1], [−k−3,
  k−1, 2]]` with `k > 0` was refused), and so are the quartics that need
  only square roots and the cubic; eigenvectors are columns of `adj(λI −
  A)`; `diagonalize`, `jordan_form`, `matrix_exp`, `matrix_pow_symbolic`,
  `singular_values`, `condition_number` and `StateSpace`/`TransferFunction`
  `poles` follow.  The general symbolic quartic stays refused (its
  Ferrari radicals would not evaluate where the roots are complex).
  Hunter (1,400 matrices, 56,053 operations): refusals 1,922 → 952, hangs
  30 → 0, wrong 0.
- **ODEs refuse far less** (3,200 equations, residuals verified
  numerically, SymPy as oracle): refusals 544 → 220, hangs 2 → 0.
  Characteristic polynomials with irreducible factors of degree ≥ 3 get
  Cardano's radicals or a real `RootOf` system (`y‴ + y″ + 2y = 0` was
  refused), with exact initial-value fits; implicit solutions are solved
  for `y` (`y′ = y² − 1`, `y′·y″ = 1`); new methods: `y′ = F(ax + by + c)`
  (`y′ = (y − x)²` was refused), linear coefficients, reduction of order ≥
  3, solving for the highest derivative, Riccati equations with rational
  particular solutions (SymPy's `1st_rational_riccati`, after Vo), formal
  integrals for linear equations; real bases for declared-positive
  parameters (`y″ + a·y = 0`).
- **`evalf` of sums, products and the zeta/Bernoulli family**: infinite
  sums of a hypergeometric or exponential term times factors of
  polynomial growth are summed against a dominating series with a proven
  bound (`Poisson(7/2).entropy()` = 2.015172522512972; it was refused, as
  were negative-binomial entropies); infinite products of rational
  factors and of `1 + a(k)` evaluate (every infinite product was
  refused); sums of non-integer powers of a linear term are Hurwitz zeta
  values; `euler_number(s)` off the integers (`euler(1/2)` =
  0.550359…); `ntheory::bernoulli` and `euler_number` up to `n = 30000` by
  the zeta method (mpmath's `bernfrac`; `B₄₀₉₆` 44 s → 0.14 s).  Hunter:
  refusals 1,672 → 234, wrong digits 3 → 0.
- **Limits**: leading terms that are fractional-power series in Gruntz's
  comparison variable (`k·(e^{k^{−1/3}} − 1) → ∞`, `k·(π/2 − atan k) → 1`,
  `(W(x − 1/e) + 1)/√x → √(2e)`; SymPy gives `∞` for the last); complex
  leading coefficients give directed infinities (`x + i·x → (1 + i)·∞`,
  `e^{x−i} − eˣ → (e^{−i} − 1)·∞`); one-sided values at poles and cuts
  (`ln Γ(x)` at `0⁻` → `∞ − iπ`, `li(1 + x)` at `0⁻` → `−∞`); `series`
  expands `ln Γ` at its poles and `E₁` at 0.  Hunter (5,000 limits):
  wrong 59 → 0, refusals 1,633 → 69.
- **Exact values** of the inverse trigonometric and hyperbolic functions
  at 0, ±1, ±i and the infinities (`acosh(0) = iπ/2`, `asinh(1) = ln(1 +
  √2)`, `asech(i∞) = −iπ/2`); `exp(k·ln z) = z^k` for constant `z`
  (`exp(2·ln 10) = 100`); `ln(e^w)` moved into the principal strip; `ln`
  of negative real constants (`ln(−e) = 1 + iπ`); non-negative factors
  leave radicals (`√(4b²) = 2|b|` for real `b`); `subs` into the quotient
  forms of `cot`/`coth`/`acot`/`asech`/… at infinite or zero points
  (`coth(x)` at `x = ∞` was `nan`).

### Fixed

- **Wrong values** found by these hunts: `li(x)` at `0⁻` was `0` (it is
  `iπ`; SymPy gives 0 too) and `E₁(x)` at 0 was the pole value
  `expint(1, 0)`; `asech` at the infinities took the wrong side of the cut
  of `acosh` (23 hunter cases); `zeta(s)` next to a trivial zero at an
  exactly representable argument was wrong from about the 33rd of 40
  digits (`zeta(−2 − 2⁻¹⁵⁰)`); `y′ = 1 + sin y` returned the non-solutions
  `y = ±π`; odd-root Bernoulli equations missed their negative real
  family; a cubic factor of a 4×4 characteristic polynomial dropped its
  roots from `eigenvals`.
- `eval`'s realness test for constants accepted a value whose imaginary
  part lay below the relative precision of the whole (it read a certified
  value with a zero imaginary part as real): with `ln` of negative
  constants folding, `ln(−1 − i·(e^{10⁻³⁰} − 1 − 10⁻³⁰))` came out
  `ln(…) + iπ`, the wrong side of the cut (it is `−iπ + …`).  The
  imaginary part is now evaluated on its own and must be a certified 0.
- `simplify` proves `Eq(cos(5π/8), 2cos²(5π/16) − 1)` again and gives
  `sin(π/24)` for `tan(π/24)·cos(π/24)` (0.43 regressions: the radical
  forms of `eval` lost the size comparison).
- **Summation and products respect declared assumptions and principal
  branches** (9,000 sums and products against exact partial sums and
  mpmath `nsum`/`nprod` at 40 digits): wrong 90 → 0, unreachable branches
  232 → 0, hangs 13 → 0, refusals 2,987 → 672.  Case splits the
  parameters cannot reach are dropped (`Σ_{k=0}^{n} k(−a)ᵏ` for a positive
  `a` had a `−a = 1` branch; `Σ C(n, k)(−1)ᵏ` for a positive `n` had `n =
  0`); `Π √(k − 3)` was `√(rising_factorial(−2, n))`, wrong in sign at `n
  = 2` (a non-integer power is pulled out of a product only over positive
  factors; `Π √(−k) = iⁿ√(n!)`; SymPy has the same flaw); `is_convergent`
  called `Σ sin((1 + i)k)/k²` and `Σ sin(xk)/k²` (complex `x`) convergent
  and `Σ xᵏ·k!` divergent (it converges at `x = 0`).  New closed forms:
  alternating rational series, geometric series whose ratio is bounded
  by assumptions or complex, shifted log series, `Σ C(2k, k)xᵏ`,
  alternating binomial sums by cases, `Σ 1/(n + k) = H(2n) − H(n)`,
  `Σ_{k≥m} 1/k² = ψ′(m)`, `Π b^{f(k)}`; convergence by the alternating
  series test with logarithms and by limit comparison.  `Σ k^m·xᵏ` with a
  symbolic ratio is fast (`k²⁰·xᵏ` took over 60 s).
- **`integrate_numeric` and `integrate_numeric_with` no longer understate
  their error** (1,600 integrals against mpmath at 40 digits: beyond the
  tolerance 179 → 0, estimate below the true error 467 → 0, refusals 346
  → 15).  Next to a singularity at a nonzero end the smoothing retry cut
  the integrand off at `1 − x ≈ 2⁻⁵³` without seeing it: `∫₀¹ dx/√(1 −
  x)` was 1.9999999898808887 with an estimate of `3·10⁻¹⁰`, `∫₀¹
  ln²(1 − x)/√(1 − x) dx` was 15.99998.  Smoothing is used only where
  `f64` nodes can approach the end, the far piece of an infinite range
  uses QUADPACK's map, and an estimate beyond the tolerance is answered
  by the arbitrary-precision quadrature (17 certified digits);
  `integrate_numeric` returns a value only within its documented
  tolerance (it accepted 1000×).  Narrow peaks (Lorentzian, Gaussian,
  `sech`) and kinks are split off (a narrow Gaussian integrated to 0);
  the rounding floor follows QUADPACK (`∫|f|`).  `integrate_definite` no
  longer refuses correct closed forms against a cut-off quadrature
  `∫₀¹ (1 − x)^(−9/10) dx = 10`).  Slower on singular integrands (median
  150–570 ms in a debug build); smooth ones unchanged.
- **A limit hang found by the Fuzz workflow**: `limit((acos(xˣ) −
  acos(π^π))/(sin(xˣ) − sin(π^π)), x, π)` took 111 s (release; CI's
  limit is 30 s), `limit(acos(acos(acos x))/x², x, 0)` 2 s: an argument on
  a branch cut whose realness holds only near the point was undecided
  until the widest precision round took it as real anyway (realness is
  now shown locally), and Gruntz's expansions kept escalating precision
  after the leading coefficient was a certified nonzero constant.  Now
  0.1 s and 0.03 s, same answers.  `series_dir(−π/(2x³) + atan(∛(−x⁻³))/x³,
  x, 0, 4, Right)` did not return.
- **Wrong limit**: `x·exp(ln Γ(x) − ln Γ(x + 1))` at ∞ was `∞` (it is 1):
  Gruntz took `e^c` for the leading coefficient of `e^g` when `c` grows
  like `k·ln ω`, a power of `ω` in disguise; it also passed an expression
  for `ln ω` the series engine could not recognise.
- **Transcendental equations** (6,000 cases against a real-root scan):
  refusals 3,508 → 286, wrong 18 → 1 (an older undecided case).  Lambert
  W for a power times an exponential (`x² = 2ˣ` → `[2, 4, −2W(ln 2/2)/ln
  2]`, `x²·eˣ = 3`, `(x + 1)·eˣ = 2`), shifted exponentials, logarithmic
  forms (`x²·ln x = 1`, `ln(4x − 2) = 2x − 2`), every real branch (`W₀`,
  `W₋₁`); equations over a polynomial denominator (`ln(x)/x = 1/4`);
  `tan 2x = tan x` (→ `{nπ}`, poles excluded; SymPy's `solve` misses `π`);
  combinations of hyperbolic functions.  Wrong: `xˣ = c` missed its
  integer roots (`−1` for `c = −1`, `0` for `c = 1`, `−2` for `c = 1/4`);
  `sin 4x = √3·sin x` gave `[π]` (some roots of a substituted polynomial
  with radical coefficients; now refused).
- **Antiderivatives with special functions** (6,000 integrands, derivative
  and continuity against mpmath): refusals 5,089 → 163, wrong 0, jumps 0.
  `∫ f(ax + b)·R(x)` with `f` = exp, sin, cos, sinh, cosh gives `Ei`,
  `Si`/`Ci`, `Shi`/`Chi` (`∫ e^{12x}/x = Ei(12x)` was refused, and with it
  52 Riccati equations); `∫ 1/ln(ax + b)ⁿ` (`li`); polynomials times
  `e^q`, `sin q`, `cos q` for a quadratic `q` (`erf`/`erfi`, Fresnel);
  `∫ x·erf x`; dilogarithms; the substitutions `x = eᵗ` and `u = eˣ`
  (`∫ dy/√(2eʸ + 3)`, `∫ exp(eˣ) = Ei(eˣ)`); common factors of sums
  (`∫ dv/(v·ln v − v)`).  Rubi +504 verified (3.1.4 logarithms 0 → 132).
- **`evalf` at complex arguments**: `zeta`, `dirichlet_eta`, `polygamma`,
  `digamma`, `harmonic`, `gamma`, `factorial`, `beta`, `erf`, `erfc`,
  `erfi`, and `polylog` of a complex order at `|z| ≥ 3/4` (`zeta(1/2 + 14i)`
  was refused); slowly converging sums of smooth terms (`Σ ln k/k²`, `Σ
  H_k/k³`, `Σ (−1)ᵏ ln(k + 1)/(k + 1)`) from an expansion at infinity with
  a proven truncation error (Euler–Maclaurin, Euler–Boole); the error
  bound of long products over-counted by 2× per factor in [1, 2).
  `Γ` of a complex argument whose value lies beyond the exponent range
  (`|ln Γ| > 1.49·10⁹`) is refused at once: `fuzz_parser` found a text
  holding `((5288046 + 9926/70^i)!)!` whose parse ran for minutes.
  Hunter: refusals 1,834 → 136, wrong 0.
- **Exact evaluation**: Boolean `simplify` decides every relation `eval`
  decides (`Eq(cos(π/8), √(2 + √2)/2)` → `True`); `as_real_imag` splits
  radicals of known sign (`∛(28/27 − √87/9)` is real); real algebraic
  constants written with complex radicals are decided real by their
  minimal polynomial (`√λ`, `ln λ` of a negative Cardano eigenvalue were
  refused).  Hunter: refusals 403 → 0.  Each such proof is made once per
  context and stops its zero search at the evaluation's cap: before the
  release, the Fuzz workflow found `solve` of quartics and `∫ 1/(x⁵ + x +
  2) dx` 4–10× slower than in 0.43 (every `eval` pass over Ferrari's
  radicals proved their signs again); now within 20 % of 0.43, same
  answers.
- **Series of complex-valued functions** (3,500 cases against mpmath
  residuals): wrong 34 → 0, refusals 880 → 678, hangs 2 → 0.  Powers with
  a non-numeric exponent next to their cut took the value from above on
  both sides (`(−2 − 3i·x)^i` for `x → 0⁺` lacked the factor `e^{2π}`); an
  imaginary part beyond the working precision did not decide the side
  of a cut (`ln(−1 − i·x⁶) = −iπ + …` was `iπ`; 18 special-function cases
  through the Puiseux route); a real parameter that may lie on a cut was
  taken as off it (`asin(a − x + i·x²)` for `a > 0`; now refused);
  `cos(i·ln x + x)` claimed a false remainder.  New expansions: `ln` of a
  complex leading term, `Ei`/`Ci`/`ln Γ`/`ψ` of complex or negative
  arguments, inverse trigonometric and hyperbolic functions at `±∞`,
  Puiseux series at infinity, `W` at `−1/e`, one-sided expansions of
  special functions beside their cuts.

### Measured

- `tests/v35/` (0.39–0.44): 35 files, 318 tests.  nextest 14,096 tests
  (14 skipped), doctests 1,327.
- Rubi harness: 29,525 verified (0.43: 28,807), 91 real_verified (was
  73), 0 wrong, 0 undecided, 0 timeouts.  Self-test: 55,624 verified (was
  55,488), 0 wrong, 593 undecided (was 729).  `--negative-params`: 91
  real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.43.0: no semver update required.
- Hunters (before → after): sums and products (9,000) wrong 90 → 0,
  unreachable branches 232 → 0, hangs 13 → 0, refusals 2,987 → 672;
  numerical integration API (1,600) beyond tolerance 179 → 0,
  understated estimates 467 → 0; series (3,500) wrong 34 → 0; limits
  (5,000) wrong 59 → 0, refusals 1,633 → 69; exact values (13 families ×
  4,000 seeds) wrong 23 → 0; ODEs (3,200) refusals 544 → 220; linear
  algebra (56,053 operations) refusals 1,922 → 952, hangs 30 → 0; evalf of
  sums (3,000) refusals 1,672 → 234, wrong digits 3 → 0; transcendental
  equations (6,000) refusals 3,508 → 286, wrong 18 → 1; antiderivatives
  (6,000) refusals 5,089 → 163; exact evaluation (4,000) refusals 403 →
  0; complex evalf (2,400) refusals 1,834 → 136.  No hunter or oracle
  reached its memory cap.
- Fuzzing: on the code before the last fixes (`b702313`), a local
  campaign found the `fuzz_parser` timeout above (`Γ` beyond the exponent
  range), and the Fuzz workflow timeouts in `fuzz_roundtrip` and
  `fuzz_integrate` and a `fuzz_poly` job cancelled at the 30-minute limit
  (its corpus replayed 4× slower), all from the repeated realness
  proofs above.  On the release code the Fuzz workflow (12 targets × 600
  s on CI) was green on all 12.  Locally all 12 targets ran together with a
  10-second and a 2.5 GB limit (`fuzz_simplify` and `fuzz_integrate` 15
  minutes, the others 10): `fuzz_numdist` 18,273,833 inputs,
  `fuzz_refine` 12,427,913, `fuzz_lambertw` 2,945,935, `fuzz_parser`
  1,046,802, `fuzz_eigenvects` 283,918, `fuzz_exact_matrix` 236,891,
  `fuzz_evalf` 92,510, `fuzz_calculus` 49,922, `fuzz_poly` 31,103,
  `fuzz_roundtrip` 25,976, `fuzz_simplify` 20,681, `fuzz_integrate` 6,230:
  0 crashes, 0 timeouts, 0 out-of-memory.

## [0.43.0] - 2026-10-11

Solvers now answer over the declared domain of the unknown: for a
positive `x`, `x² − 4 = 0` gave `[2, −2]` and `x = 0` gave `[0]`; for an
integer `m`, `2m − 3 = 0` gave `[3/2]` (a hunter over 6,000 problems
found 3,428 such answers, none now).  Definite integrals evaluate to any
number of digits by tanh-sinh quadrature, and `eval_f64` of an integral
with an endpoint singularity no longer claims digits it does not have
(`∫₀¹ dx/√(1 − x)` was 1.9999999898808887).  Trigonometric values at
SymPy's rational multiples of π are radicals (`cos(π/5) = (1 + √5)/4`),
and `cancel`, `partial_fractions` and `factor` work with symbolic
parameters, sums of fractions and algebraic numbers.  Rubi stays at
28,807 verified, 0 wrong.

### Breaking (behaviour)

- **Solvers answer over the declared domain of the unknown** (SymPy's
  `check_assumptions` in `solve`): `solve`, `solve_general`,
  `solve_as_set`, `solve_system_ex`, the inequality solvers,
  `reduce_inequalities`, `solve_numeric` and `solve_numeric_system` drop
  candidates that certainly violate an assumption of the unknown.  For a
  positive `x`: `x = 0` gave `[0]`, `x² − 4 = 0` gave `[2, −2]`, `x + 3 = 0`
  gave `[−3]`, `(x² − 4).solve_as_set(&x)` was `{−2, 2}`; for an integer
  `m`, `2m − 3 = 0` gave `[3/2]`.  Membership is decided by the
  assumption system, certified evaluation and minimal polynomials;
  undecided candidates are kept.  Periodic families are cut to the
  domain (rays in a nonnegative parameter `k` appended to
  `GeneralSolution.parameters`; `{nπ} ∩ (0, ∞)` as a set), inequalities
  are intersected with it, and `solve` refuses (pointing to
  `solve_general`) when every principal solution of a periodic equation
  lies outside the domain but other members do not (`x < 0`: `sin x =
  1/2`; SymPy answers `[]`, wrongly).  Integration drops degenerate-
  parameter branches the parameters cannot reach: `∫ dx/(x² + a)` with `a`
  positive is `atan(x/√a)/√a` (it carried an `a = 0` case).  `linsolve`
  and `ctx.solve_system` stay pure linear algebra, as SymPy's `linsolve`.
- **Trigonometric values at rational multiples of π in radicals**, at
  SymPy's denominators: `sin`/`cos`/`sec`/`csc` at `n ∈ {5, 8, 10, 12, 15,
  20, 24, 30, 40, 60, 120}`, `tan`/`cot` also at `{16, 48, 80, 240}`, and
  the hyperbolic functions at `i·kπ/n` (`cos(π/5) = 1/4 + √5/4`, `tan(π/8)
  = √2 − 1`, `cot(π/8) = 1 + √2`; `cos(π/7)` stays).  Square roots of
  differences are written over a positive radicand (`sin(π/5) =
  √5/(4·√(√5/8 + 5/8))`; SymPy `√(5/8 − √5/8)`) so that they are known
  real.  `asin(sin x)`, `acos(cos x)`, `atan(tan x)` fold at rational
  multiples of π.  `r·sign(r) = |r|` for a real `r`; `sign`, `|·|` and
  `arg` of directions and exponentials fold (`sign(e^i·∞) = e^i`, `|e^i·∞|
  = ∞`, `arg(e^{4i}) = 4 − 2π`).
- `factor`, `factor_list` and `factor_all` follow SymPy's default domains
  for constant coefficients: ℚ(i) when `i` is the only constant
  (`I·(x² + 9)` keeps `x² + 9`), other constants as generators; the
  content of `factor_list` can be irrational (`2·I`).  `cancel` and
  `partial_fractions` of a sum return it combined when nothing more can
  be done.  `eval_f64` of an integral with an endpoint singularity is
  slower (20–400 ms) and now correct; integrals equal to 0 print `0`;
  integrands containing `DiracDelta` are refused by the numerical
  evaluation (they gave 0).

### Added

- **Arbitrary-precision definite integrals**: `eval_decimal(d)` of an
  unevaluated `Integral(f, x, a, b)` uses tanh-sinh quadrature over
  `BigFloat` (after mpmath's `quad`), evaluating `f` with `evalf`'s error
  bounds: any number of digits (beyond 16 they were refused), algebraic
  and logarithmic endpoint singularities at full precision (`∫₀¹ x^(−9/10)
  dx = 10`; mpmath at 50 digits gets 6 of them), infinite ranges, interior
  breakpoints, Gauss–Legendre and bisection for oscillation.  Digits are
  served when two successive levels agree to `2^−(p−48)·∫|f|` with the
  truncated tail and every rounding accounted, otherwise refused.  New
  `Ex::integrate_numeric_decimal(var, points, digits, QuadRule)`.
- **Rational functions over parameters and number fields**: `cancel` and
  `partial_fractions` combine sums of fractions (`1/(x − 1) + 1/((x −
  1)(x + 1))` → `−1/(2(x + 1)) + 3/(2(x − 1))`), work over ℚ(parameters)
  (`(x² − a²)/(x − a)` → `a + x`; `(a − 9)/((3x + 4)(2x − 3)²)`
  decomposed) and over number fields (`(x² − 2)/(x − √2)` → `x + √2`;
  `√2/(x² − 2)` split).  New `Ex::factor_extension(var, &[ext])`
  (Trager's norm method; `x² − 2√2x + 2` → `(x − √2)²`, `x⁸ − 2` over
  ℚ(2^(1/8)) into 5 factors).  `factor_all` handles more than four symbols
  by Hensel lifting within a budget (`(a + b)(c + d + f)` was refused).

### Fixed

- **`eval_f64` of an integral with an endpoint singularity claimed digits
  it did not have**: `∫₀¹ dx/√(1 − x)` was 1.9999999898808887 (bound
  2·10⁻⁹), the Beta(5, ½) moment 1.0952385480 against 1.0952385618 (the
  `f64` endpoint smoothing cannot place nodes closer than an ulp to the
  end, and its error estimate cannot see the cut-off).  `∫ x^(−9/10)` on
  `[0, 1]` was refused as divergent; an integral equal to 0 was refused;
  `∫₋₁¹ δ(x) dx` evaluated to 0 (also in `integrate_numeric`).  Hunter
  (6,000 integrals at 10–60 digits against mpmath): `f64` wrong 7 → 0,
  refused 5,694 → 29.
- Rational functions and factoring hunted (5,996 cases against SymPy):
  refusals 4,725 → 0, wrong 0 before and after.

### Measured

- `tests/v35/` (0.39–0.43): 22 files, 192 tests.  nextest 13,964 tests
  (14 skipped), doctests 1,327.
- Rubi harness: 28,807 verified, 73 real_verified, 0 wrong, 0 undecided, 0
  timeouts (unchanged).  Self-test: 55,488 verified, 0 wrong, 729
  undecided.  `--negative-params`: 73 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.42.0: no semver update required.
- Hunters (before → after): solutions and assumptions (6,000) 3,428 wrong
  → 0 confirmed; special trigonometric values (8,000) refused 1,872 → 57,
  wrong 144 → 0; rational functions and factoring (5,996) refused 4,725 →
  0; definite integrals at 10–60 digits (6,000) refused 5,694 → 29, `f64`
  wrong 7 → 0.  No hunter or oracle reached its memory cap.
- Fuzzing: the Fuzz workflow on the release code (12 targets × 600 s on
  CI) was green on all 12.  Locally all 12 targets ran together with a
  10-second and a 2.5 GB limit (`fuzz_simplify` and `fuzz_integrate` 15
  minutes, the others 10): `fuzz_numdist` 19,183,467 inputs,
  `fuzz_refine` 12,815,446, `fuzz_lambertw` 2,982,381, `fuzz_parser`
  1,539,698, `fuzz_eigenvects` 286,221, `fuzz_exact_matrix` 234,980,
  `fuzz_evalf` 108,202, `fuzz_calculus` 51,521, `fuzz_poly` 40,346,
  `fuzz_roundtrip` 24,193, `fuzz_simplify` 23,651, `fuzz_integrate` 4,837:
  0 crashes, 0 timeouts, 0 out-of-memory.

- **Solutions and assumptions hunted** (6,000 equations, inequalities,
  systems and parametric integrals with assumed unknowns and parameters;
  every answer substituted back and checked against the declarations;
  SymPy as a second opinion): 3,428 wrong → 0 confirmed.  Also: a
  `ConditionSet` member ignored the variable's domain (`−7 ∈ {x | x² − 30
  > 0}` for a prime `x` was true).
- **Special trigonometric values and leftovers hunted** (8,000 cases
  against mpmath at 60 digits and SymPy): refusals 1,872 → 57, wrong 144
  → 0 (`ratsimp` of `0/(|m| − m·sign(m))` with `m` real was `0`; it is
  `nan`).  Equalities between the new radicals are decided by a certified
  non-zero value or an exact zero test in a tower of square roots
  (`Eq(sin(π/12), (√6 − √2)/4)` is `True`).
- A union, intersection or complement nested in another is bracketed in
  the display, LaTeX and MathML: `([−5, −1] ∪ [1, 5]) ∩ S` printed as
  `[-5, -1] ∪ [1, 5] ∩ S`, which reads as if `−5` were in the set.

## [0.42.0] - 2026-10-11

Two classes of silent wrong answers removed.  Limits of complex-valued
functions dropped finite imaginary parts and claimed real directions,
and took the wrong side of a branch cut at infinity: `limit(atanh(x +
i), x, oo)` was `−iπ/2` (it is `+iπ/2`), `limit(ln(−x), x, oo)` was `oo`
(it is `oo + iπ`) — a hunter over 3,000 such limits found 545 wrong
answers, none now.  And expressions that are `0/0` came out `0` when
the zero in the denominator followed from assumptions (`sin(πn)` for an
integer `n`) or an identity: functions and powers whose value follows
from the assumptions on their symbols now fold when built, as in SymPy
(5,423 wrong → 141 across five hunters, none of the rest in this
class).  Rubi: 28,713 → 28,807 verified, still 0 wrong.

### Breaking (behaviour)

- **Limits of complex-valued functions keep finite imaginary parts and
  directions**, written as `subs` writes values at infinities (`oo + I·b`,
  `I·oo + a`, `c·oo`): `limit(x − I, x, oo)` is `oo − I` (was `oo`),
  `ln(−x) → oo + iπ`, `e^{x+2i} → e^{2i}·oo`, `I·x → I·oo` (was refused);
  `limit(x + a, x, oo)` with an unassumed `a` is `a + oo`.  An infinite
  limit whose imaginary part cannot be determined is refused (`Γ(x − z)`
  for a complex `z` was `oo`).
- **Functions and powers whose value follows from the assumptions on
  their symbols fold when built** (SymPy's `eval` rules): `sin(πn) = 0`
  and `cos(πn) = (−1)ⁿ` for an integer `n`, `cos(πm/2) = 0` and `(−1)ᵐ =
  −1` for an odd `m`, `exp(2πin) = 1`, shifts by periods (`sin(x + 2πn) =
  sin x`), `|p| = p`, `sign(p) = 1`, `√(p²) = p`, `√(r²) = |r|`, `|r|² = r²`,
  `Max(p, 0) = p` (dominated arguments dropped), `⌊n⌋ = n`, `Heaviside(p)
  = 1`, `ln(eʳ) = r` (real `r`), `(√2)^(1/2) = 2^(1/4)`.  Unassumed symbols
  are untouched.  Orders between non-real values stay unevaluated (`i·π >
  ln(−1)` was `False`; SymPy raises).  `reduce_inequalities`/`solve_as_set`
  of an equation true everywhere give its domain (`Eq((x + 1)², x² + 2x +
  1)` was `EmptySet`; `Eq((x² − 1)/(x − 1), x + 1)` is `ℝ \ {1}`).

### Fixed

- **Complex limits hunted** (3,000 functions with complex offsets at `±∞`
  and one-sided points; mpmath along the path at 60+ digits, SymPy as a
  second opinion): 545 wrong → 0, refusals 671 → 317.  Gruntz took `ln c
  = ln|c| + iπ` for a negative leading coefficient whatever the side of
  the cut: `atanh(x + i)` was `−iπ/2`, `ln(−x − i) − ln x` was `iπ` (it is
  `−iπ`), `acosh(x + 1 − i) − ln x` at `−∞` was `ln 2` (it is `ln 2 −
  2πi`); real directions were claimed for complex growth:
  `sign(cosh(ln x + i))` was 1 (it is `e^i`), `exp(x² + iπ)` was `oo` (it
  is `−oo`), `tanh(sinh(x − 3i) + 1 − i)` was 1 (it is `−1`); the sum rule
  dropped constant offsets; a reciprocal of a disguised zero was taken as
  finite.
- **0/0 that came out 0, and decisions on constants** (21,000 `0/0`
  candidates, 15,000 constant relations, 12,000 solver identities, 2,000
  products with infinities): `ratsimp`/`simplify`/`expand` of `((x + 1)² −
  x² − 2x − 1)/sin(πn)` was `0` (it is `nan`; 1,076 wrong → 0);
  `0/(sin²x + cos²x − 1)` was `0`; a product of 0 and a function not known
  finite at an infinite argument was `0` (`Max(0, 2/oo)·cosh((1 + i)·oo −
  3/2)`; 734 → 0); `Eq`/`Ne` of constants compared only Gaussian rationals
  — they are decided by the difference now, a rational or an algebraic
  number through its certified minimal polynomial (`√(3 + 2√2) = 1 + √2`;
  constant relations 1,440 wrong → 0 against mpmath at 400 digits);
  identities solved as "no solution" (494 → 0).
- `LambertW` next to the branch point at high precision: `W(−1/e +
  13/400000000)` evaluated to 16 and 30 digits but not to 60 ("Halley
  iteration did not converge": the iteration asked for steps below the
  working precision including the bits spent on the ill-conditioning
  near `−1/e`, which rounding never allows).  Found by the Fuzz workflow
  on the release candidate.

### Measured

- `tests/v35/` (0.39–0.42): 18 files, 142 tests.  nextest 13,902 tests (14
  skipped), doctests 1,324.
- Rubi harness: 28,807 verified (0.41: 28,713; tangent chapters 4.3.1.2,
  4.3.2.1, 4.3.3.1 and 4.3.7 gained 94), 73 real_verified, 0 wrong, 0
  undecided, 0 timeouts.  Self-test: 55,488 verified (was 55,475), 0
  wrong, 729 undecided (was 742).  `--negative-params`: 73 real_verified,
  0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.41.0: no semver update required.
- Hunters (before → after): complex limits (3,000) wrong 545 → 0,
  refused 671 → 317; the session-9 limit, branch-cut, series and
  log-series hunters identical; `0/0` candidates (21,000) 1,076 → 0,
  wider families (21,000) 1,679 → 133 (all `|m| − m·sign m`, an identity
  not proved zero, as in SymPy); constant relations (15,000) 1,440 → 0;
  solver identities (12,000) 494 → 0; products with infinities (2,000)
  734 → 0.  No hunter or oracle reached its memory cap.
- Fuzzing: the Fuzz workflow on `5adf35c` found the `LambertW` failure
  above in `fuzz_evalf` (the other 11 targets green); after the fix the
  workflow ran again on the release code (12 targets × 600 s): green on
  all 12.
  Locally all 12 targets ran together with a 10-second and a 2.5 GB limit
  (`fuzz_simplify` and `fuzz_integrate` 15 minutes, the others 10):
  `fuzz_numdist` 18,286,947 inputs, `fuzz_refine` 12,361,816,
  `fuzz_lambertw` 2,827,451, `fuzz_parser` 1,584,753, `fuzz_eigenvects`
  271,752, `fuzz_exact_matrix` 227,405, `fuzz_evalf` 99,008,
  `fuzz_calculus` 45,740, `fuzz_poly` 38,416, `fuzz_roundtrip` 22,956,
  `fuzz_simplify` 21,247, `fuzz_integrate` 8,050: 0 crashes, 0 timeouts, 0
  out-of-memory; `fuzz_evalf` again alone for 10 minutes after the fix:
  119,968 inputs, 0 crashes, 0 timeouts.

## [0.41.0] - 2026-10-10

Six more areas hunted, the first four never before: control systems,
quaternions, vector calculus and multibody dynamics (the Lagrangian
functions differentiated velocities given as `Derivative(q, t)` as `0`;
quaternions came out of reflection matrices), root finding and fitting
(`brent_root` returned a pole of `tan` as a root), the assumption system
(129 wrong claims about expressions that may be infinite → 0), exact
special values (`li(exp(4i))` was `Ei(4i)`), infinities (`oo + I` was
`oo`, so `im(oo + I)` was 0) and decision procedures (`a > a` was true
when the difference evaluated to `+0`).  `Ex::diff` with respect to
something other than a symbol no longer returns `0`.  Rubi stays at
28,713 verified, 0 wrong.

### Breaking (behaviour)

- **`Ex::diff` with a variable that is not a symbol** no longer returns
  `0`.  As in SymPy, an application of an undefined function `f(x)` or a
  formal derivative of one is differentiated with respect to as an
  independent variable (`d/df(x) (f(x)³ + x·f(x)) = 3f(x)² + x`; velocities
  are independent of their coordinates: `d/df (f·f′ + x·f″) = f′`);
  anything else (`2x`, `x + 1`, `sin x`, a number) gives the formal
  `Derivative(self, var)`, which `try_diff` reports as an error (SymPy:
  "Can't calculate derivative wrt 2*x").  `(x²).diff(&(2x))` was `0`.
- `TransferFunction::poles`/`zeros` list repeated roots with their
  multiplicity (`1/(s + 1)²` → `[−1, −1]`, as SymPy).
  `Quaternion::from_rotation_matrix` refuses a matrix of determinant `−1`
  (a reflection; it returned a non-unit quaternion).
- `brent_root` and `bisect` refuse a sign change through a pole (`tan` on
  `[1, 2]` returned `π/2`, as SciPy's `brentq` does); `trapezoid` refuses
  unsorted or NaN abscissae (`xs = ys = [0, 2, 1]` gave `0.5`; numpy
  computes the same signed sum).
- `li(exp(x))` folds to `Ei(x)` only when `Im x ∈ (−π, π]` is known (a real
  `x`, or a constant in the strip): `li(exp(4i))` was `Ei(4i)` (−0.141 +
  3.329i; it is 0.352 − 3.287i), and `li(exp(x))` for an unassumed `x`
  stays unevaluated.  Orders between real expressions whose difference is
  a rational number are decided by `eval` (`x + 1 > x` is `True` for a real
  `x`; `Piecewise((π, tanh 1 < tanh 1), (0, True))` gave `π`).
- The assumption system makes fewer claims about expressions that may be
  infinite (see Fixed); every changed answer went from a decision to
  `None`.
- **`±oo` absorbs only the real finite terms of a sum** (SymPy's
  `Add.flatten`): `oo + I`, `oo + x` (unassumed `x`), `x·oo + 1`, `1 + I·oo`
  and `π/2 + I·oo` stay sums (they were `oo`, `oo`, `x·oo`, `I·oo`, `I·oo`);
  `zoo` still absorbs every finite term; `1/(oo + I) = 0`.  Values at
  infinities keep their finite parts, which SymPy drops: `ln(I·oo) = oo +
  iπ/2`, `asinh(I·oo) = oo + iπ/2`, `asin(oo) = π/2 − I·oo`, `ln(−oo) = oo
  + iπ`, `erfc(I·oo) = 1 − I·oo` (mpmath at `10²⁰`, `10⁴⁰`, `10⁸⁰`).
  `Min`/`Max` of numbers fold when built (`Min(0, 10) = 0`; `Min(nan, 1)`
  is `nan`).
- `is_tautology`, `is_contradiction` and `satisfiable` decide formulas in
  symbols declared real, signed, nonzero or integer (with parity or
  primality) on their domain (refusals 5,225 → 2,314 of 33,000 checks);
  `Eq(nan, nan)` is `False`; some `Piecewise` evaluations that were
  refused return a value (conditions with `±∞`, conditions at their
  threshold).

### Fixed

- **Control, quaternions, vector calculus and dynamics hunted** (never
  before; against SymPy's `physics.control`, `Quaternion`, `sympy.vector`
  and `LagrangesMethod`, scipy.signal and scipy's `Rotation`):
  `TransferFunction` `dc_gain` was `nan` at a pole-zero cancellation at
  the origin (`s/(s² + s)`: now `1`); `series`/`parallel`/`feedback_with`
  kept the other transfer function's Laplace variable as a constant
  (`1/s · 1/(p + 2)` was `1/(s(p + 2))`); `discretize_zoh` panicked above
  order 20 (an `i64` factorial); `StateSpace::is_stable` and
  `is_routh_stable` decide symbolic cases by Routh–Hurwitz and the sign
  condition; `Quaternion::pow` of a real quaternion (`0²` was `nan`),
  `to_euler` at gimbal lock (`PrecisionExhausted`), `slerp(q, q, t)`
  (`nan`); line integrals substituted the curve one component at a time
  (a parameter named like a coordinate gave `24π` instead of `64π³/3 +
  8π`) and left `Subs(Integral…)` (247 of 400 refused → 9);
  `is_conservative`/`is_irrotational`/`is_solenoidal` refute a field at a
  point where its curl is a certified nonzero (193 of 200 rotational
  fields gave `None`); `scalar_potential` failed on `Piecewise`
  antiderivatives; every `dynamics` function silently differentiated
  velocities given as `Derivative(q, t)` as `0` (the pendulum equation
  lost its `ml²q̈` term; 1,095 wrong of 3,410 → 0).  Hunters: control 301
  wrong and 104 panics → 0, quaternions 354 wrong → 0, dynamics 1,095 → 0.
- **Root finding, fitting, lattice normal forms and units hunted**:
  `brent_root`/`bisect` returned `±∞` for brackets reaching `±f64::MAX`
  (an overflowing midpoint), gave up on multiple roots and with `xtol =
  rtol = 0` (they end at two adjacent floats now); `poly_fit`/`linear_fit`
  fit on abscissae mapped to `[−1, 1]` and expand back exactly (a
  timestamp slope was off by 9·10⁻¹⁰ relative; offset cubics were refused
  as "fewer distinct abscissae"); unit calculus with respect to a
  converted variable was `0` (`d(τ²)/d(Time::minutes(τ))`; now `τ/30`);
  `infer_dimension` handles `arg`, products, series, residues and Laplace
  transforms.  All 64 conversion factors and constants agree with
  `scipy.constants`.  Hunters: brent 41 wrong → 7, bisect 49 → 5 (the
  rest: a pole closer to the bracket end than `xtol`, documented),
  trapezoid 239 → 0.
- **Assumption system hunted** (40,000 random expressions with random
  assumption sets; every claimed property checked at admissible points
  with certified evaluation, SymPy's `ask` as a second opinion): 129
  wrong claims → 0.  Rules that hold only for finite operands fired for
  infinite ones: `|oo·x|`, and `|y|`, `re y` for an extended-real or
  infinite `y`, were real; `sinh`, `cosh`, `tanh` and the inverse trig and
  hyperbolic functions were finite whatever their argument; `b^r` for `b >
  0` was positive for an infinite `b` (`oo^(2x)` is 0 at `x = −1`), `u^oo`
  was real, `ln p` and `ln Γ(p)` were real at `p = +oo`.  `polygamma(n, x)`
  was real for any order (`polygamma(i, 2) = 1.0747 + 1.9380i`); `Γ(n)`,
  `ψ(n)` at a non-positive integer `n` and `ln z`, `1/z` for `z` declared
  zero (a pole for every allowed value) were real and finite.  An
  unassumed symbol is still a finite complex number.  Querying or
  building an expression a few thousand levels deep overflowed the stack
  (`exp(exp(…))` 10⁴ deep aborted the process); the assumption cache is
  filled without recursion now.
- **Exact special values hunted** (91,300 applications at special
  arguments against mpmath at 50 digits and SymPy 1.14): 119 wrong → 26
  (12 checked mpmath artifacts at poles and cuts, 15 representation
  issues outside `eval`, listed in the hand-off): `li(e^y)` (above);
  `bessely(−n − 1/2, 0)` was `zoo` (it is 0, `Y` at a negative half-integer
  order being `±J`; SymPy has the same mistake); `airyaiprime(−∞)` and
  `airybiprime(−∞)` were 0 (they oscillate with growing amplitude);
  `KroneckerDelta(nan, nan)` was 1 and `polygamma` with a `nan` argument
  stayed unevaluated (both `nan` now); `|−e^π|`, `polylog(1, e^{iπ/3})`,
  `elliptic_f(−π/2, m)`, `expint(0, x)` needed a second `eval`.
- **Infinities hunted** (3,000 expressions combining `oo`, `−oo`, `zoo`,
  `I·oo`, `nan` with finite constants through every operation and
  function, against mpmath limits along paths and SymPy): 100 wrong → 6
  (one real, listed in the hand-off; five oracle artifacts or SymPy
  conventions).  `im(oo + I)` was 0, `atanh(oo + I)` was `−iπ/2` (it is
  `+iπ/2`), `cos(π/2 + I·oo)` was `oo` (it is `−I·oo`), `re(oo·x)` and
  `re(I·oo)` were `nan` (`0·∞` in the complex splitting); the reciprocal
  functions were built from their reciprocals before their special
  points: `acot(0)` was `atan(zoo)` (it is `π/2`), `coth(±oo)` and
  `cot(−I·oo)` were `nan` (`±1`, `I`), `asech(0)` was `zoo` (`oo`).
- **Decision procedures hunted** (relations between constants equal by
  identities or nearly equal, `Piecewise`, Boolean formulas, zero tests;
  mpmath at 400 digits, truth tables, SymPy): `evalf` decided `a > a`
  true (astro-float's `is_positive` accepts `+0`):
  `Piecewise((1, besselj(1, 2) > besselj(1, 2)), (0, True))` was `1`; zero
  tests sampled symbols outside their declarations (an even prime at 3,
  5, 7, 11, a composite at 2, 3, 5): `simplify` of `0/((−1)ⁿ − 1 + …)` with
  `n` an even prime was `0` (it is `nan`); `Eq(nan, nan)` simplified to
  `True`; polynomial identities as equations (`Eq((x + 1)², x² + 2x + 1)`)
  were contradictions for `is_tautology` and `satisfiable`.  Constant
  relations: 140 wrong → 0; identities 4 → 0.

### Changed (performance)

- The Hermite and Smith normal forms without transforms,
  `integer_nullspace` and `lattice_determinant` work modulo a multiple of
  the determinant (Cohen, Algorithm 2.4.8, as SymPy's
  `_hermite_normal_form_modulo_D`): a 40×40 HNF took over 300 s and now
  takes 0.1 s, a 40×40 Smith form 32 s → 0.11 s; results unchanged.

### Measured

- `tests/v35/` (0.39–0.41): 16 files, 128 tests.  nextest 13,889 tests (14
  skipped), doctests 1,324.
- Rubi harness: 28,713 verified, 73 real_verified, 0 wrong, 0 undecided, 0
  timeouts (unchanged).  Self-test: 55,475 verified, 0 wrong, 742
  undecided.  `--negative-params`: 73 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.40.0: no semver update required.
- Hunters (before → after): control 301 wrong and 104 panics → 0;
  quaternions 354 wrong → 0; dynamics 1,095 wrong → 0; vector line
  integrals 247 refused → 9; root finding (6,000 seeds) brent 41 wrong →
  7, bisect 49 → 5, trapezoid 239 → 0; assumptions (40,000 expressions)
  129 wrong claims → 0; special values (91,300 applications) 119 wrong →
  26 (checked artifacts or outside `eval`); infinities (3,000) 100 wrong →
  6; decisions: constant relations (39,000 checks) 140 wrong → 0,
  identities 4 → 0, Boolean refusals 5,225 → 2,314.  No hunter or oracle
  reached its memory cap.
- Fuzzing: the Fuzz workflow on the release code (12 targets × 600 s on
  CI) was green on all 12.  Locally all 12 targets ran together with a
  10-second and a 2.5 GB limit (`fuzz_simplify` and `fuzz_integrate` 15
  minutes, the others 10): `fuzz_numdist` 18,914,168 inputs,
  `fuzz_refine` 13,041,101, `fuzz_lambertw` 2,871,826, `fuzz_parser`
  1,693,662, `fuzz_eigenvects` 271,614, `fuzz_exact_matrix` 236,194,
  `fuzz_evalf` 114,381, `fuzz_calculus` 51,846, `fuzz_poly` 38,581,
  `fuzz_roundtrip` 31,778, `fuzz_simplify` 23,162, `fuzz_integrate` 7,369:
  0 crashes, 0 timeouts, 0 out-of-memory.

## [0.40.0] - 2026-10-10

Six areas hunted with independent oracles, every wrong class fixed at
the root: integral transforms and definite integrals (38 wrong definite
integrals at real and complex parameters → 0; a Laplace transform that
was not analytic in `s`), number theory and combinatorial numbers (50
hangs and a process abort → 0), statistics (moment generating functions
beyond their domain and moments beyond a heavy tail's order were finite
wrong numbers: `Exponential(1).mgf(2)` was `−1`), polynomial algebra
(`solve_system_ex` answered "no solution" for solvable systems;
multivariate factorizations left products whole), and solution sets:
`solve_as_set` now returns the whole solution set, with periodic
families as image sets (`sin x = 0` was `{0, π}`, now `{nπ : n ∈ ℤ}`).
Rubi stays at 28,713 verified, 0 wrong.

### Breaking (behaviour; the public `ExprTree` enum gained a variant)

- **Definite integrals whose table value needs a real parameter refuse
  it when the parameter is not declared real** (an unassumed parameter
  may be complex, decision D4): `∫₀^∞ sin(bx)/x dx` was `(π/2)·sign b`,
  `∫₀^∞ sin²(bx)/x² dx` was `π|b|/2`, `∫₀^∞ e^{−ax} sin(bx) dx` was
  `b/(a² + b²)` — all diverge for `b = 1 + i`.  Declare `b` real for the
  classical values.
- **`integrate_definite` refuses a `floor`/`ceiling` whose steps it cannot
  locate** (a non-linear argument, or an infinite interval) instead of
  resolving the whole interval at its midpoint: `∫₀² a·floor(x²) dx` was
  `2a` (it is `(5 − √2 − √3)·a`), `∫₀^∞ floor(x)·e^{−x} dx` was `1` (it is
  `1/(e − 1)`).  Linear arguments on finite intervals still integrate.
- **Statistics: moments and generating functions are the true values.**
  A moment generating function beyond its abscissa of convergence is
  `+∞` (`Exponential(1).mgf(2)` was `−1`, `Gamma(2, 1).mgf(2)` was `1`,
  `Laplace(0, 1).mgf(2)` was `−1/3`, `Geometric(1/2).mgf(1)` was `−3.78`;
  SymPy 1.14 gives the same wrong values), `NaN` for a complex `t` outside
  the strip, a `Piecewise` for a symbolic `t`; a moment beyond a heavy
  tail's order is `±∞` or undefined (`NaN`), with a `Piecewise` of the
  cases for symbolic parameters (the variance of `StudentT(ν)` at `ν =
  2/5` was `−1/4`, the mean of `Pareto(1, 1/2)` was `−1`).  This holds for
  `mean`, `variance`, `std`, `moment`, `central_moment`, `skewness`,
  `kurtosis` and polynomial expectations, through `aX + b`, truncation,
  mixtures and order statistics.  New `Family::tail_orders`,
  `Family::mgf_domain`, `Family::characteristic_function` and
  `stats::TailOrders`.
- **Number theory refuses instead of hanging or aborting** (each bound is
  documented on the function): `sqrt_mod_all` and `polynomial_congruence`
  return an empty list beyond `2²²` roots (and `polynomial_congruence`
  beyond `2¹⁴` recursion nodes) — the new `try_sqrt_mod_all` and
  `try_polynomial_congruence` report that as an `Err`; `sqrt_mod` and
  `nthroot_mod` return `None` in the documented work-bound cases;
  `discrete_log`'s baby-step table is `2²¹` entries (was `5·10⁷`);
  `continued_fraction_periodic`, `pell` and `pell_negative` return `None`
  for a period of more than `2²¹` terms; `bernoulli` and `euler_number`
  return `None` for an even `n > 4096` (`bernoulli(1000)` took 9 s, now
  0.05 s); `harmonic` returns `None` for `n > 2¹⁸`; `multinomial` for `n`
  beyond `u64` or a result of more than `2³²` bits; `factorint_bounded`
  leaves a remainder over 2,048 bits in the cofactor without a primality
  test; `divisor_count` saturates at `usize::MAX`; `frobenius_number`
  returns `None` beyond `i128` (it wrapped to a negative number).
- **`solve_as_set` returns the whole solution set over the variable's
  domain** (ℂ for a plain symbol), with periodic families as image sets
  (new `ExprNode::ImageSet`, `ExprTree::ImageSet`, `Ex::image_set`; SymPy's
  `ImageSet(Lambda(_n, f), Integers)`, merged into the coarsest lattice,
  poles removed): `sin x` was `{0, π}` and is `{nπ}`; `sin(x)/x` was `{π}`
  and is `{nπ} \ {0}`; `exp(x) − 1` was `{0}` and is `{2nπi}`; `sin(x) − 2`
  was `EmptySet` and is `{asin 2 + 2nπ} ∪ {π − asin 2 + 2nπ}`; `|x| − 1`
  and `x·eˣ − 1` are `ConditionSet`s for a complex `x` (a circle; one
  value per branch of `W`).  A variable declared real keeps the real
  sets.  Image sets support membership (`2π ∈ {nπ}`), intersection with
  intervals, finite sets and ℝ, unions, complements and the display/parse
  round trip.  **API:** the public `ExprTree` enum (serde trees) gained
  the variant `ImageSet { var, body }`; an exhaustive `match` on it needs
  a new arm (`cargo semver-checks`: `enum_variant_added`).  `reduce_inequalities` returns image sets for unbounded
  periodic equations (was a `ConditionSet`) and `EmptySet` for provable
  contradictions (`cos x = −2` was an error).  `solve` and `solve_general`
  include the zeros at the poles of `tan`/`tanh` (`1/tan x` was "no
  solution"; `cos(2x/3)/(tan(x/2) − 2)` lacked `π + 2nπ`).
- `solve_system_ex` refuses systems with more than 2,048 solutions
  (counted with multiplicity) and powers above 10,000 (they exhausted
  memory or hung); `groebner` gives `InvalidArgument` and `gcd_all`/
  `lcm_all` `None` for such powers; `is_irreducible` returns `None` when
  irreducibility cannot be certified.

### Added

- `ntheory::try_sqrt_mod_all`, `ntheory::try_polynomial_congruence`;
  `prime(n)` up to `π(10¹²)` (`prime(10⁸)` = 2038074743 in 11 ms; every `n
  > 10⁷` was refused).  `eval` of `fibonacci`/`lucas` at negative indices,
  of `catalan` off the non-negative integers (`catalan(−1)` = `−1/2`,
  `catalan(−1/2)` = `zoo`), `euler_number(−1)` = `π/2`, and `binomial`
  with `n` beyond `u64` (`binomial(10²⁰, 2)` stayed unevaluated);
  numerical `catalan`, `fibonacci`, `lucas` and `bernoulli` off the
  integers (SymPy 1.14's values).  Closed-form characteristic functions
  (Cauchy, Student t, logistic, `aX + b`, mixtures; the others by `E[cos
  tX] + i·E[sin tX]`; they were refused), the beta mgf as a Kummer series
  (quadrature lost 8 digits at its endpoint singularity), closed
  geometric and F entropies, an exact binomial `cdf`/`sf`.

### Fixed

- **Number theory, Diophantine equations and combinatorial numbers
  hunted** (generators × 300 seeds against brute force and exact
  identities, 23,797 SymPy oracle cases): before, 3 wrong, 2 panics, 50
  hangs and one process abort on the allocation; now 0.
  `is_quad_residue(0, p⁴⁰)` was `false`; `sqrt_mod(0, 2¹⁰⁰)` and
  `polynomial_congruence((x − 19)², 2·10³²)` aborted the process (they
  listed `2⁵⁰` roots); `nthroot_mod(0, 5, 2³⁷)` hung; `discrete_log` with
  a base sharing a factor with `n > 10⁶` was `None` (it is solvable);
  `n_order` modulo the square of a 28-digit prime hung (it factored `φ(n)`
  whole); `binomial(−1, 2⁶⁴)` was `0` (it is `1`); `rf(1/2, 1/2)` and
  `binomial(−1, −1)` raised `PrecisionExhausted`; `divisor_count(primorial(70))`
  overflowed; `sqrt_mod(49, ∏ odd primes < 200)` was `None` (it is 7).
- **Statistics hunted** (21 families and the wrappers, numeric and
  symbolic parameters, against scipy and mpmath at 50 digits): numeric
  wrong 50 → 37 (every remaining one re-checked: scipy clamps a quantile
  or `quadosc` is wrong, or a density at a support endpoint is `NaN`, as
  before), refused 557 → 197, hangs 13 → 0; symbolic wrong 251 → 8,
  refused 277 → 99.  A triangular distribution with a symbolic mode at an
  end had `NaN` moments and mgf (`0/0`); `Binomial(1000, 167/716).sf(0)`
  and the binomial entropy at `n = 1000` took over 10 s.
- **Polynomial algebra hunted** (25 generators × 300 seeds against exact
  identities, SymPy 1.14 and an independent count of distinct
  solutions): `solve_system_ex` returned `[]` — "no solution" — for
  solvable systems whose back-substitution meets algebraic coefficients
  (`y² = 2, x³ + yx + 1 = 0` has 6 solutions; 99 of 300 such systems), and
  dropped candidates it could not verify: it now certifies the number of
  distinct solutions and, when back-substitution falls short, gives every
  solution with `RootOf` coordinates (a rational univariate
  representation); `solve_polynomial_system` returned non-solutions
  (`(−1, −1)` for `x² − 1, y² − 1, (x − 1)(y − 1)`; 74 of 600 systems);
  `is_irreducible` reported `SD₅(x)·SD₅(x + 1)` (a product of two
  Swinnerton-Dyer polynomials) irreducible; multivariate `factor_all`/
  `factor_list_all` left reducible polynomials whole beyond the Kronecker
  degree bound (235 of 900 random products; now factored by evaluation
  and Hensel lifting, Musser 1975 / Geddes–Czapor–Labahn ch. 6); lex
  `groebner` of a unit ideal took 55 s, of `x⁶⁰ − 1, y⁶⁰ − 1` over a
  minute and 2 GB.
- **Solution sets hunted** (617 cases: members `n = −3..3` substituted
  back with certified evaluation, real root scans, known complex roots,
  membership): 385 wrong (incomplete) → 0.
- `ratsimp` of a zero factor times a function whose argument has a pole
  by an identity of its functions is `nan` (`0·sin(zoo)`):
  `ratsimp(sin(1/(tan x·cos x − sin x))·(x·(x + 2) − x² − 2x))` was `0`
  (`simplify` and `expand` gave `nan`; SymPy 1.14 gives `0`).

- **Integral transforms and definite integrals hunted** (forward and
  inverse Laplace, Fourier, Mellin, Z, residues, Fourier series, definite
  integrals with parameters, every answer against mpmath quadrature at
  random real and complex parameter values): `L{(e^{−2t} − e^{−3t})/t}` was
  `ln|s + 3| − ln|s + 2|`, not analytic in `s` (wrong imaginary part off
  the real axis; now `ln(s + 3) − ln(s + 2)`); `∫ dx/(a + tan x)` jumped by
  `2πi/(a² + 1)` at every pole of `tan x` when `Im a < 0` (the continuity
  correction of 0.38 took the side of the cut as for real `a`); `∫ dx/√(x²
  + a)` jumped by `iπ` at `x = 0` for non-real `a` and real `a < 0`; the
  table and floor errors above.
- `∫₀^{2π} dx/(b + 1 + cos x)` (`b > 0`) and similar integrals with a
  parametric constant part integrate (they were refused: the table wanted
  a two-term denominator, and the non-real zeros `acos(−b − 1)` were
  "undecided" against the interval).
- The assumption system knows that an even power of a non-zero real is
  positive and an odd power of a negative is negative (SymPy the same):
  `a²` for a negative `a` was of unknown sign, and `∫₋₁¹ dx/(x² + a²)` was
  refused ("cannot decide whether the singular point √(−a²) lies inside
  the interval").

### Changed (performance)

- Bernoulli and Euler numbers from the tangent and secant numbers
  (Brent–Harvey): `bernoulli(1000)` 9 s → 0.05 s.  Binomials by Kummer's
  prime-power product: `catalan(300000)` 16 s → 9 ms.  `harmonic(2¹⁸)` 14
  s → 1.4 s by binary splitting.  Stirling numbers, derangements and
  multinomials without the quadratic recurrences (`stirling2(100000,
  50)` over 20 s → 1.8 s, debug build).
- `pell(999999937)` (a 26,659-digit solution) 14 s → 23 ms (the
  convergent by a product tree instead of testing every convergent);
  `continued_fraction_reduce_periodic` 4.4 s → 84 µs on a period of 116
  (no factorisation of the gcd); `is_mersenne_prime` reads the known
  exponents below 6.5·10⁷ (`p = 44497` took 18 s).
`Binomial(1000, 167/716).sf(0)` over 10 s → 5 ms (an exact integer
  recurrence).

### Measured

- `tests/v35/` (0.39–0.40): 9 files, 74 tests.  nextest 13,832 tests (14
  skipped), doctests 1,322.
- Rubi harness: 28,713 verified, 73 real_verified, 0 wrong, 0 undecided, 0
  timeouts (unchanged).  Self-test: 55,475 verified, 0 wrong, 742
  undecided.  `--negative-params`: 73 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.39.0: one major change, the new
  variant `ExprTree::ImageSet` (`enum_variant_added`).
- Hunters (before → after): definite integrals at real and complex
  parameters (1,600) 38 wrong → 0; antiderivatives at complex parameters
  (400) 15 wrong → 2 (both integrate across a pole of the integrand);
  Laplace (300) 7 wrong → 0; number theory (16 generators × 300) 3 wrong,
  2 panics, 50 hangs, 1 abort → 0, SymPy oracle cases (23,797) 1
  documented deviation (`factorint(0)`) as before; combinatorial
  expressions against SymPy: refusals 81 → 24, no evaluated output
  changed; statistics numeric (1,000 seeds) wrong 50 → 37 (all re-checked
  as oracle artifacts or the pre-existing density at a support end),
  refused 557 → 197, hangs 13 → 0, symbolic wrong 251 → 8; polynomial
  algebra (25 generators × 300) wrong or incomplete 409 → 0, hangs 2 → 0;
  solution sets (617) wrong 385 → 0.  No hunter or oracle exceeded its
  memory cap after the guards described in the hand-off.
- Fuzzing: the Fuzz workflow on the release code (12 targets × 600 s on
  CI) was green on all 12.  Locally all 12 targets ran together with a
  10-second and a 2.5 GB limit (`fuzz_simplify` and `fuzz_integrate` 15
  minutes, the others 10): `fuzz_numdist` 19,965,510 inputs,
  `fuzz_refine` 14,072,047, `fuzz_lambertw` 2,984,403, `fuzz_parser`
  1,851,202, `fuzz_eigenvects` 290,216, `fuzz_exact_matrix` 240,746,
  `fuzz_evalf` 104,679, `fuzz_calculus` 53,188, `fuzz_roundtrip` 45,441,
  `fuzz_poly` 42,449, `fuzz_simplify` 25,180, `fuzz_integrate` 9,190: 0
  crashes, 0 timeouts, 0 out-of-memory.

## [0.39.0] - 2026-10-10

Equation solving and inequalities were hunted: a hunter that
substitutes every answer back and checks it against constructed roots
found 2,025 wrong results, none now — `solve` claimed
"no solution" for `tan(x)/x`, returned poles of rational equations,
families of solutions that contained poles, and `reduce_inequalities`
used only the principal solutions of periodic equations.  `solve` now
handles radical equations and `a^x` Lambert forms, and `solve_as_set`
no longer claims an empty set when it merely found nothing.  The
integrator is about a third faster on the Rubi suite (wall 76–86 s →
49–58 s, CPU ~930 s → ~590 s, 0 timeouts) with every answer
byte-identical.

### Breaking (behaviour; no signature changed)

- **`solve` refuses (`ComputationFailed`) instead of returning
  `NoSolution`** when every principal candidate is a pole but another
  branch solves the equation (`tan(x)/x`: `π` solves it); `solve` and
  `solve_general` refuse an equation that a substitution turns into an
  identity; `solve` returns `NoSolution` when every root of the numerator
  is a pole (`(x² − 1)/(x − 1) = 2`; it was refused).  `solve_general`
  refuses a family with members that are not solutions, and splits a
  periodic one into sub-families (`sin 3x/sin x = 0`: `π/3, 2π/3, 4π/3,
  5π/3 + 2nπ`).  `reduce_inequalities` returns a condition set for an
  unbounded periodic equation.  Logarithms of Gaussian rationals in
  solutions are folded (`exp(ix) = i` → `π/2`; it was `−ln(I)·I`).
- **`solve_as_set` returns `ConditionSet(x, Eq(f, 0))`** when no root was
  found or the solver could not decide, instead of `EmptySet` (a claim
  that there is no solution): `(x − cos x).solve_as_set(x)` (`x ≈ 0.739`
  solves it; SymPy `ConditionSet(x, Eq(x - cos(x), 0), Complexes)`).  A
  provably unsatisfiable equation is still `EmptySet`.
- **`eval` folds `ln` of complex constants with a special argument**:
  `ln(i)` = `iπ/2`, `ln(1 + i)` = `ln √2 + iπ/4`, `ln(1/2 + √3·i/2)` =
  `iπ/3`, `ln(−√3/2 − i/2)` = `−5iπ/6` (SymPy 1.14 the same; they stayed
  `ln(…)`).

### Added

- **`solve` handles radicals**: of a linear expression (`√(x + 1) = x − 1`
  → `[3]`, the extraneous root rejected), one or two square roots of
  polynomials (`√(x + 5) + √x = 3` → `[4/9]`), `a^x` Lambert forms (`2^x =
  3x`: both real roots; SymPy 1.14 gives one), and polynomials with
  symbolic coefficients that factor over ℤ[x, parameters]; radical
  inequalities follow (`√(x + 1) ≥ x − 1` → `[−1, 3]`).

### Fixed

- **Equation solving and inequalities hunted** (15 generators × 2,000
  seeds, every answer substituted back with certified evaluation,
  completeness against constructed roots and numeric root scans): 2,025
  wrong → 0, refusals 2,857 → 2,123.  `solve(tan(x)/x)` claimed "no
  solution" when every principal candidate was a pole; `solve_general`
  returned families containing poles (`sin(x)/x`: `2nπ` with `0`);
  `x^(3/2) = i` also returned `−1` (`(−1)^(3/2) = −i`; the principal sector
  is now decided exactly); rational equations returned poles when
  numerator and denominator share an irrational root or a parameter
  (`(x² − a²)/(x − a)` gave `±√(a²)`, SymPy `[−a]`; `(x⁴ − 2x³ − 3x² + 7x −
  2)/(x³ − 3x + 1)` gave 2 and the three poles) — common factors are now
  divided out by gcd over ℚ[x, parameters]; `reduce_inequalities` took the
  principal solutions of a periodic equation for all of them (`sin x = 0 ∧
  −4 < x < 4` was `{0, π}`, missing `−π`; SymPy has the same bug); `sin x/cos
  x − tan x = 0` (true wherever defined) gave `[π]`.

### Changed (performance; results unchanged)

- **The integrator's self-check evaluates `F′` on its own**: the
  difference `F′ − f` of a right answer is a true zero, which `evalf`
  settles only by re-evaluating all of `F′` at its zero-search cap; `F′`
  and `f` certified to 30 digits decide the point unless their distance
  lies near the tolerance (then `F′ − f` is evaluated as before).  The
  check was half of the integration time of the trigonometric chapters.
- **One integration remembers what its degenerate cases repeat**: the
  jumps at the poles of `tan w` and the leading terms behind them, the
  normalised substitution integrands, the u-substitution's variation
  tests, and the parameter values whose re-integration failed: `∫ (A +
  B·sin u)/((a + a·sin u)²·(c + d·sin u)³)` 10.2 s → 1.4 s.  A term of more
  than 2,000 nodes no longer goes to the limit engine for the jump of an
  answer through `tan w` (on the Rubi suite every term it followed had at
  most 243 nodes; one entry timed out there after 10 s).
- Rubi `--check` (12 jobs, loaded machine): wall 76–86 s → 49–51 s, CPU
  888–981 s → 561–578 s, 0 timeouts (was 1); every answer byte-identical.

### Measured

- `tests/v35/` (0.39): 3 files, 17 tests.  nextest 13,766 tests (14
  skipped), doctests 1,314.
- Rubi harness: 28,713 verified, 73 real_verified, 0 wrong, 0 undecided, 0
  timeouts (0.38: 1 timeout); wall 49–58 s with 12 jobs (0.38: 77–86 s),
  CPU ~560–590 s (0.38: ~890–980 s).  Self-test: 55,475 verified, 0 wrong,
  742 undecided (unchanged).  `--negative-params`: 73 real_verified, 0
  wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.38.0: no semver update required.
- Hunters (before → after): equation solving and inequalities (15
  generators × 2,000 seeds) 2,025 wrong → 0, refusals 2,857 → 2,123;
  antiderivative continuity (8,000 integrands) identical before and after
  the speed work, 0 jumps; the `fuzz_integrate` corpus replays in 467 s
  (was 559 s) with identical answers.
- Fuzzing: a nightly-equivalent run on the release code (12 targets ×
  600 s on CI) was green on all 12 targets.  Locally all 12 targets ran
  together with a 10-second limit (`fuzz_simplify` and `fuzz_integrate` 15
  minutes, the others 10): `fuzz_refine` 12,236,479 inputs, `fuzz_numdist`
  11,964,375, `fuzz_lambertw` 2,638,441, `fuzz_parser` 1,426,016,
  `fuzz_eigenvects` 238,147, `fuzz_exact_matrix` 216,538, `fuzz_evalf`
  94,543, `fuzz_calculus` 44,635, `fuzz_roundtrip` 43,799, `fuzz_poly`
  33,794, `fuzz_simplify` 21,027, `fuzz_integrate` 12,297: 0 crashes, 0
  timeouts, 0 out-of-memory.

## [0.38.0] - 2026-10-09

Antiderivatives are now continuous where the integrand is: answers
through `tan(x/2)` and `tan x` jumped at every pole of the substitution
(`∫ dx/(2 + cos x)` dropped by `2π/√3` at every odd multiple of π), a
silent error the differentiation check cannot see — a hunter over
8,000 integrands found 1,441 such jumps, none now.  With that fixed, the
trigonometric chapters of the Rubi suite open up: 23,915 → 28,713
verified, still 0 wrong.  A linear-algebra hunter fixed 157 wrong
results (LDL of non-symmetric input, missing symbolic eigenvectors and
multiplicities, `pinv` of complex matrices); sums, ODEs and recurrences
were hunted for the first time (sums: 8 wrong → 0); more rewrite routes
keep `0/0` undefined.

### Added

- **Trigonometric integrals of linear arguments, `tan`, radicals and
  polynomial factors integrate** (Rubi: 23,915 → 28,713 verified, 70 → 73
  real_verified, 0 wrong; chapters 4.1–4.7: 3,992 → 8,350).  A rational
  function of `sin`, `cos`, `tan` of `c + d·x` (commensurable rates,
  multiple angles by Chebyshev polynomials) goes through `u = c + d·x` and
  Bioche's choice of `t = cos u`, `sin u`, `tan u` or `tan(u/2)`, with the
  continuity corrections below: `∫ dx/(5 + 3·sin(2x + 1))` and `∫ dx/(2 +
  3·tan x)` stayed unevaluated.  Also: rational functions with Gaussian
  coefficients (`∫ (1 + i·t)⁵/(1 + t²)⁶ dt`), algebraic functions of `tan u`
  (`√(b·tan(c + d·x))`), radicals of `sin u` times odd powers of `cos u`,
  `(a + a·sin u)^(k/2)` through the half angle (`∫ √(1 + sin x) dx =
  −2·cos x/√(1 + sin x) + 4√2·⌊(x/2 + π/4)/π⌋`, continuous; Rubi's own
  answer jumps by `4√2`, SymPy 1.14 leaves it unevaluated), and
  polynomials times trigonometric functions of `a + b·x`.  Continuity
  hunter (8,000 integrands): 118 jumps → 0, 1,410 unevaluated → 414, 0
  wrong; 300 newly verified Rubi trig entries checked against quadrature:
  0 jumps.  The Rubi harness takes 48–77 s (was 37–48 s).
- **Linear algebra refusals SymPy answers**: `qr` of a rank-deficient
  matrix (SymPy's reduced factorisation), `matrix_sqrt` and
  `matrix_pow_symbolic` of defective matrices through their Jordan blocks
  (`[[2, 1], [0, 2]]ⁿ = [[2ⁿ, n·2ⁿ⁻¹], [0, 2ⁿ]]`), `matrix_exp`/`sqrt`/`log`/
  `pow` with `RootOf` eigenvalues by Sylvester's formula when `P·f(J)·P⁻¹`
  exceeds the budget, eigenvalues of symbolic matrices whose
  characteristic polynomial factors over ℚ[symbols].
- **Sums**: binomial sums from any integer lower limit (`Σ_{k=1}^{n} C(n, k)
  = 2ⁿ − 1`, refused in 0.37), `Σ C(n, k)·xᵏ/(k + 1)`, geometric `exp(k·x)`,
  even rational series by residues (`Σ_{k≥0} 1/(k² + 1) = 1/2 + π·coth(π)/2`,
  SymPy's `eval_sum_residue`), shifted-factorial power series (`Σ 1/(k +
  2)! = e − 2`).
- **`solve_ode`** solves equations multiplied or divided by factors free
  of `y`, or expanded (229 → 45 unsolved of 300 such forms), Cauchy–Euler
  equations of any order (`x = eᵗ`), and `y′ = e^(x + y)`.
  `rsolve_first_order` gives closed products for a rational `p(n)`.

### Breaking (behaviour; no signature changed)

- **Answers through `tan(x/2)` or `tan x` with parameters not declared
  real carry a `floor` term** that is exact for real values (`∫ dx/(a +
  b·cos x)` dropped by `2π/√(a² − b²)` at `x = π`); for complex values the
  term is locally constant, so the answer is still an antiderivative.
- **`ldl` and `cholesky` refuse a matrix whose symmetry cannot be
  decided** (`ComputationFailed`) instead of factoring its lower triangle;
  `qr` of a rank-deficient matrix returns SymPy's reduced factorisation
  (`Q` m×r, `R` r×n) instead of failing; `pinv` uses conjugate transposes
  for entries not provably real (`conjugate(x)` appears, as in SymPy);
  `is_diagonalizable` answers `Some(false)` for defective symbolic
  rational matrices (was `None`); symbolic eigenvector entries are in
  `ratsimp` normal form; `solve_least_squares` and `condition_number`
  refuse symbolic rank-deficient input.
- **Antiderivatives through `tan(x/2)` and `tan(a·x + b)` carry a `floor`
  term** that makes them continuous (see *Fixed*), and `c·atan(tan w)`
  becomes `c·w`: `∫ dx/(2 + cos x)` is `2/√3·atan(tan(x/2)/√3) +
  2π/√3·⌊x/(2π) + 1/2⌋`.  Some rational `RootSum`s are written over the
  roots of their denominator factor (`ln(x − ρ)`).  `integrate_definite`
  refuses a closed form that adaptive quadrature contradicts
  (`ComputationFailed`) instead of returning it.
- **`together`, `expand_trig`, `trig_combine`, `simplify`, `trigsimp` and
  `fu` return `nan`** for more inputs that are undefined at every point
  (see *Fixed*).

### Fixed

- **Linear algebra hunted** (2,000 random integer, rational, ℚ(√2, √3, i),
  symbolic and structured matrices, 49 operations, every result checked
  by its identity with mpmath): 157 wrong results → 0, 3,789 refusals →
  1,007.  `ldl` of `[[x², x + y], [2x, 0]]` gave `L·D·Lᵀ ≠ A` (SymPy:
  "Matrix must be Hermitian."); symbolic eigenvalues with a square root had
  no eigenvector (`[[x², x + y], [2x, 0]]`; `diagonalize` claimed "not
  diagonalizable"), now from an elimination of known rank (SymPy:
  `[λ/(2x), 1]`); a 4×4 `P·diag(x, x, x, y)·P⁻¹` had the eigenvalue `x`
  twice plus once in disguise (`(x + y ± √(x² − 2xy + y²))/2`):
  characteristic polynomials are factored over ℚ[symbols] (SymPy: `{x: 3,
  y: 1}`); `pinv` of complex matrices used `Aᵀ` (`(A·A⁺)ᴴ ≠ A·A⁺`; `[[1,
  i]]` refused, SymPy `[[1/2], [−i/2]]`); `solve_least_squares` and
  `condition_number` of `[[x − 2, 2], [0, 0]]` divided by an unrecognised
  zero.  `matrix_exp` of a 3×3 Hermitian matrix over ℚ(√2, √3, i) took
  15.6 s for 179 MB (0.31 s); `matrix_sqrt` with Cardano eigenvalues 10 s →
  0.8 s; `√A`, `log A` of Hermitian matrices with negative eigenvalues
  evaluate.
- **`∫ √(b·x⁴)/(1 + x²) dx` stepped by `π·√b` at `x = 0`** (`F(1) − F(−1)` =
  3.0924 for 0.3717).
- **Antiderivatives through `tan(x/2)` and `tan(a·x + b)` jumped where the
  integrand is continuous**, so `F(b) − F(a)` across a pole of the
  substitution was wrong; the integrator's own check (`F′ = f` at sample
  points) cannot see a jump.  `∫ dx/(2 + cos x)` was `2/√3·atan(tan(x/2)/√3)`,
  which drops by `2π/√3` at every odd multiple of π (`F(4) − F(3)` =
  −2.7125, mpmath `quad` 0.9151); `∫ tan x/(tan x + 2) dx` ended in
  `atan(tan x)/5` (`F(2) − F(1)` = 0.8586 for 1.4869).  Both substitutions
  now add `J·⌊w/π + 1/2⌋`, `J = G(+∞) − G(−∞)` computed exactly from the
  antiderivative in the new variable (the correction SymPy's
  `Integral.doit` makes; Jeffrey and Rich, *ACM TOMS* 20, 1994), and write
  `c·atan(tan w)` as `c·w`: `∫ tan x/(tan x + 2) dx` = `x/5 − 2/5·ln|tan x +
  2| + 1/5·ln(tan²x + 1)`, SymPy's form.  `RootSum`s with log arguments of
  degree ≥ 2 crossed the cut of `ln` (`∫₀¹ (x² + 1)³/((x² + 1)⁴ + 32x⁴) dx`
  was −0.53; it is 0.53): the sum now runs over the roots of the
  denominator factor.  Continuity hunter (4,200 integrands, `F(b) − F(a)`
  against quadrature): 1,441 jumps → 346, the rest with symbolic
  parameters (`∫ dx/(a + b·cos x)`, whose jump depends on whether `a > |b|`;
  SymPy 1.14's answers jump there too) or a `RootSum` with real roots
  (`∫ dx/(2·sin⁵x + 1)`).  Rubi unchanged: 23,915 verified, 0 wrong.
- **The remaining jumps of those antiderivatives**: with a `RootSum` over
  a polynomial with real roots (`∫ dx/(2·sin⁵x + 1)` gave `F(4) − F(2)` =
  −1.5391 for 1.9271) and with real or positive parameters (`∫ dx/(a +
  b·cos x)` with `a`, `b` positive, at `a = 2`, `b = 1`, gave −2.7125 for
  0.9151 on [3, 4]; `∫ dx/(a + b·sin²x)` was four logarithms over a quartic
  that jumped at every odd multiple of π).  The jump is 2πi times the sum of
  the residues in the upper half-plane (a `RootSum` that vanishes at the
  real roots); logarithms whose side of the cut depends on real parameters
  use `sign(im(·))`; π-periodic integrands with real parameters go through
  `t = tan x` (Bioche's rule).  Continuity hunter (8,000 integrands): 990
  jumps → 118, all with parameters not declared real (which may be
  complex; SymPy 1.14's answers jump there too).
- **Sums with a pole hidden in a sum of fractions** were summed:
  `Σ_{k=−1}^{n} (1/k − 1/(k + 1))` was `−1/(n + 1) − 1`; the terms at `k = 0`,
  `−1` are `zoo`, so it is refused (as SymPy).  Gosper sums with factorial
  ratios were `nan` (`Σ_{k=0}^{n} (−2)^k·(k + 1)!/(k − 1)!`: `(k + 1)!/(k − 1)!`
  is now the polynomial `k(k + 1)`); `Σ k·C(n, k)·(−1)^k` was `nan` at `n =
  0` (now `−[n = 1]`; SymPy's `0` is wrong at `n = 1`); `Π_{k=−1}^{n} (k −
  1/2)` was `nan` at `n = −1`.  Sum hunter (2,110 cases): 8 wrong → 0.
- **ODE initial conditions at `x₀ ≠ 0`** of order-4 constant-coefficient
  equations took minutes; the general solution is translated to `x₀`
  first (0.6 s).  ODE hunter (2,300 + 300): 0 wrong before and after,
  hangs 10 → 0.
- **`together`, `expand_trig` and `trig_combine` gave a value for `0/0`
  at every point**: a numerator the route's identities make 0 over a
  denominator zero by an identity of its functions dropped the denominator
  with it (`0·d⁻¹ = 0`): `together((x/(x + 1) + 1/(x + 1) − 1)/(tan x·cos x
  − sin x))` was `0`, `expand_trig((x + 1)·(cos 2x − cos²x + sin²x)/(sin²x
  + cos²x − 1))` and `trig_combine((x + 1)·(sin 2x − 2·sin x·cos
  x)/(cosh²x − sinh²x − 1))` were `0`; all are `nan`, as `ratsimp`,
  `expand`, `simplify` give (SymPy 1.14: `0`; deliberately different).
  `simplify(exp(1/(tan x·cos x − sin x))·(exp(x/2)² − exp(x)))` was `0`; it
  is `exp(zoo)·0 = nan`.  Rewrite-route hunter (70,000 cases over 30
  routes, real and complex points, assumptions): 0 wrong values before and
  after, 127 route disagreements → 0; undefined-expression hunter:
  `together` 499 wrong → 324, `expand_trig` 45 → 18 (the rest `s/s = 1`
  and like terms over one zero denominator, as `ratsimp` and SymPy).
- `GenPoly::try_div_rem` could loop forever over a coefficient domain
  whose arithmetic gave up (a step that does not cancel the leading
  term); it now fails.
- **`erfc(Shi(5040))` took 22 s** (a timeout of the local fuzz run before
  this release): the bound on `erf′`/`erfc′` over an argument's error ball
  was computed in `f64`, where an argument of `10²¹⁸⁵` and its radius both
  overflowed, `∞ − ∞` put 0 in the ball, and the bound was `2/√π` instead
  of `e^(−10⁴³⁶⁹)`; the evaluation searched to the maximum precision.
  Beyond the `f64` range the ball is now compared in `log₂` (as `zeta`
  already did): 2 ms, the same refusal (the value underflows).

### Measured

- `tests/v34/` (0.35–0.38): 19 files, 144 tests.  nextest 13,749 tests
  (14 skipped), doctests 1,314.
- Rubi harness: 28,713 verified, 73 real_verified, 0 wrong, 0 undecided, 1
  timeout (0.37: 23,915 / 70); wall 77–81 s with 12 jobs (0.37: 39–46 s),
  most of it spent finding and checking the new answers (mean 26 ms per
  verified entry, 4 ms per unevaluated one).  Self-test: 55,475 verified,
  0 wrong, 742 undecided (unchanged).  `--negative-params`: 73
  real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.37.0: no semver update required.
- Hunters (before → after): antiderivative continuity (8,000 integrands,
  `F(b) − F(a)` against quadrature) 1,441 jumps → 0, unevaluated 1,410 →
  414, 0 wrong; linear algebra (2,000 matrices × 49 operations) 157 wrong
  → 0, refusals 3,789 → 1,007; sums/products (2,110) 8 wrong → 0; ODEs
  (2,600) 0 wrong, hangs 10 → 0; recurrences (700) 0 wrong; rewrite routes
  (70,000 cases × 30 routes) 0 wrong values, 127 route disagreements → 0.
- Fuzzing: the nightly run of 2026-10-09 (on the first half of this
  release) was green on all 12 targets; the `fuzz_integrate` corpus (8,642
  inputs) replays with no input over 5 s (slowest 2 s: `∫ (√x + 27/64)·
  atan(x²)`, unchanged from 0.37).  On the release code all 12 targets
  ran together with a 10-second limit (`fuzz_simplify` and `fuzz_integrate`
  15 minutes, the others 10): `fuzz_numdist` 20,558,251 inputs,
  `fuzz_refine` 14,395,906, `fuzz_lambertw` 3,063,334, `fuzz_parser`
  2,029,547, `fuzz_eigenvects` 292,155, `fuzz_exact_matrix` 242,919,
  `fuzz_evalf` 123,640, `fuzz_roundtrip` 83,263, `fuzz_calculus` 53,226,
  `fuzz_poly` 41,549, `fuzz_simplify` 25,621, `fuzz_integrate` 10,217: 0
  crashes, 0 out-of-memory, one timeout (`erfc(Shi(5040))`, 22 s, fixed
  above); `fuzz_evalf` again alone for 10 minutes after the fix: 408,393
  inputs, 0 crashes, 0 timeouts.

## [0.37.0] - 2026-10-09

The integrator finds 65% more antiderivatives of the Rubi test suite
(14,522 → 23,915 verified, still 0 wrong), through general substitutions
for radicals, binomials and functions of `c + d·x`.  The code emitters
(Rust, C, Python, NumPy, `compile()`, symplex-build) were hunted for the
first time: hundreds of wrong values per target → a handful of
explained edge cases.  One-sided limits at branch cuts and limits at
`∞` of special functions are computed instead of refused (one was wrong:
`asin(2 + ix)` at `0⁺`).  Numerical evaluation holds values above the
exponent range scaled, evaluates Bessel functions at their turning
point, and no longer prints `0` for values next to a function's limit.

### Breaking (behaviour; no signature changed)

- **`binomial`, `rising_factorial`, `falling_factorial` and `factorial2`
  fold at negative and rational arguments** as SymPy 1.14 does:
  `binomial(−1, 3)` = `−1` (it stayed `C(−1, 3)`, and `eval_decimal` of it
  failed), `binomial(7/2, 2)` = `35/8`, `binomial(5, −1)` = `0`,
  `rising_factorial(3, −1)` = `1/2`, `rising_factorial(3, −3)` = `zoo`,
  `falling_factorial(3, −1)` = `1/4`, `factorial2(−17)` = `1/2027025`.
  Both binomial indices negative stays unevaluated (SymPy `binomial(−7,
  −9)` = `0`, mpmath's limit `28`, which `evalf` gives).  `(±1)^n` folds
  for any integer `n`: `(−∞)·(−1)^430587161543285117552609` is `∞` (it
  stayed a product: the exponent was over the power guard).
- **Limits at a branch cut of a function without a continuation formula
  are refused** where they took the value on the cut whatever the side:
  Lambert `W`, `polylog`, `Kν`/`Yν`, `Jν`/`Iν` of non-integer order, `Eₙ`,
  `Γ(s, ·)`, `li` (see *Fixed*).
- **Generated Python** guards general powers with a possibly negative base
  (`nan` instead of a complex number), uses `expm1`/`log1p` for `exp(u) −
  1`/`ln(1 + u)` (also NumPy and Julia), keeps temporaries inside their
  `Piecewise` branch, and prints big integers as floats; Rust output
  changes only where it was wrong, did not compile or blew up.
- **Many more integrals have closed forms** (Rubi: 14,522 → 23,915
  verified; see *Added*), in substitution-shaped forms that are not yet
  simplified (`∫ √(1 + x)/√(1 − x)` is `−2√(x + 1)/(√(1 − x)·((x + 1)/(1 −
  x) + 1)) + 2·atan(√(x + 1)/√(1 − x))`).  The Rubi harness takes 39–46 s
  instead of 15–22 s (12 jobs), most of it spent finding and checking the
  new answers.
- `(sin²1 + cos²1 − 1)·tanh(10⁵)` is refused instead of printed `0` (a
  nonzero part of `tanh` is lost below the working precision; see *Fixed*).

### Added

- **Radicals, binomials and hyperbolic functions of `c + d·x` integrate**
  (Rubi: 14,522 → 23,915 verified, 69 → 70 real_verified, 0 wrong, 0
  timeouts).  Radicals of a linear or fractional-linear function go
  through `t = B^(1/q)` (SymPy's `sqrt_fractional_linear_rule`); pairs
  whose exponents sum to an integer through `t = B₁^(1/q)·B₂^(−1/q)`, so
  `∫ √(1 + x)/√(1 − x)` stays an antiderivative where the integrand is
  imaginary.  The binomial `xᵐ·(a + b·xⁿ)ᵖ` goes through `w = xⁿ`
  (Chebyshev's cases), continuous across `x = 0`.  `e^(k·atanh u)` is
  rewritten as `(1 + u)^(k/2)·(1 − u)^(−k/2)` (DLMF 4.37.24): Rubi 7.3.6
  goes from 1 to 838 verified, 7.4.2 from 0 to 485.  A quadratic radical
  whose discriminant is a perfect square is split into linear factors
  times a locally constant coefficient (`√(d² − e²x²)`, `√(b·x + c·x²)`);
  at a double root the answer is made continuous.  Exponentials and
  hyperbolic functions of `c + d·x` with symbolic `c`, `d` go through `u =
  e^(c + d·x)`.  The rational integrator over ℚ(parameters) takes
  denominators up to degree 40 when their factors as written give the
  square-free decomposition (`(t² − a)⁸`; the limit was 10), within a
  gcd-cost budget.  Hunters (`F′ = f` and `F(b) − F(a)` against mpmath
  `quad`): 2,420 + 1,600 integrands, 0 wrong.
- **Values above the exponent range are held scaled** (`Ext::Above` in
  `evalf/extended.rs`, the mirror of 0.34's values below it): sums,
  products, powers, `ln`, `abs`, `re`/`im` of them come back into range.
  `(e^(10¹⁰) − e^(10¹⁰ − 1))/e^(10¹⁰)` = `0.632120558828558`, `ln(e^(10¹⁰)
  + e^(10¹⁰ − 1))` = `10000000000.3133`, `Γ(10⁸)/Γ(10⁸ − 1)` =
  `99999999`, `ln Γ(10⁸)` = `1742068066.10383`, `cosh(10¹⁰)/sinh(10¹⁰)` =
  `1`, `Γ(10⁸ + 1)/Γ(10⁸)/10⁸` = `1` (all refused in 0.36; mpmath agrees).
  A root above the range is still refused.
- **Bessel functions at the turning point** (`x ≈ ν`, refused in 0.36):
  a recurrence in the order from the uniform expansions, with a rigorous
  bound (the cross product DLMF 10.5.4, Landau's bound 10.14.2, Nicholson's
  formula 10.9.30): `besselj(20000, 20000)` = `0.0164789421069740836` (40
  ms), `bessely(20000, 14800)`, `J`/`Y` of negative non-integer order.
- `polylog` of a complex order inside the unit disc (`polylog(3/2 + i/2,
  1/2)`, refused in 0.36), by the defining series with a bound.
- `CodegenOptions::cfg_gated_math_module()`.
- **Limits at `∞` of `Chi`, `Shi`, `erfi`, `Iν`, `Kν`, `Eₙ`, `Γ(s, x)`,
  `γ(s, x)` and `ζ`** (refused as "unknown growth"): their exponential
  factor is split off and the rest expanded in `1/z` (DLMF 6.12, 7.12, 8.11,
  8.20, 10.40, 25.2): `Chi(x)·x·e⁻ˣ` → `1/2` (SymPy 1.14: `0`),
  `E₂(x)·x·eˣ` → `1` (SymPy: `−∞·i`), `zeta(kx) − 1` → `0`,
  `besseli(0, x)·√x·e⁻ˣ` → `1/√(2π)`; and `Γ(x + 1)/Γ(x) − x` → `0`,
  `x·(Γ(x + 1/2)/(Γ(x)·√x) − 1)` → `−1/8` (two exponentials combined
  before the series).  `I_ν` next to `I_{−ν}` is refused on purpose (equal
  expansions, an exponentially small difference).  Asymptotic hunter (600
  cases, mpmath at 700 digits): 583 refused → 5, 0 wrong.

### Fixed

- **`eval_decimal` printed `0` for nonzero values next to a function's
  limit**: `tanh(400) − 1`, `erf(30) − 1`, `atan(10⁴⁰⁰) − π/2`, `ζ(2000) −
  1`, `polylog(2000, 1/2) − 1/2`, `asinh(10⁴⁰⁰) − ln(2·10⁴⁰⁰)` (now values,
  mpmath at 1,300 and 2,600 digits), `erfc(−10⁵) − 2` (below the range: now
  refused), and `im(polylog(300, 3))` (now `−5.02·10⁻⁶⁰⁰` from the closed
  form on the cut).  A proven lower bound on each function's distance
  from its limit now drives the zero search.  Hunters: 34 wrong → 0.
- **`polylog` of large order** was slow or refused: `polylog(300, 3)`
  0.36 s → 1 ms, `polylog(1000, 3)`, `polylog(10000, 3)`, `polylog(1038,
  −9/10)` refused → 1 ms (the `ln z` expansion with a rigorous tail bound
  while `|ln z|` is small, as mpmath's `polylog_general`).
- **`Eq`/`Ne` of two exact complex numbers are decided**: `Ne(1/2, I)` is
  `True` (it stayed a condition, and a `Piecewise` the integrator attaches
  for `a ≠ ±i` stayed unevaluated after `a = 1/2` was substituted).
- **Limits and series at a branch cut approached from one side** were
  refused (`limit(x/(ln(−2 + ix) − ln(−2)), x, 0, '+')` is `2i`, `0` from
  the left; `x·(acosh(−1 − 1/x) − acosh(−1 − 2/x))` at `∞` is `−∞`) or
  wrong: `limit(asin(2 + ix), x, 0, '+')` was `asin 2` (it is `π/2 +
  i·ln(2 + √3)`), `Ei(−2 + ix)` was `Ei(−2)` from both sides (`± iπ`),
  `limit(Ei(−x + i), x, ∞)` was `0` (`iπ`), and `series_dir(atan(2i + x),
  x, 0, 3, Left)` had the constant of the other side.  The side is the
  eventual sign of the argument's component across the cut (SymPy's
  `log._eval_nseries`), and the function is continued from it in closed
  form (`ln u = ln(−u) ± iπ`, `asin u = π/2 ± i·acosh u`, …; each form
  checked against mpmath at 5,940 points).  Hunters: branch-cut limits
  (1,188) 186 refused → 0, 0 wrong; one-sided series at cuts (864) 30
  wrong, 194 refused → 0, 12.
- **Generated code and `compile()` disagreed with `evalf`** (a hunter over
  6,000 random expressions against `eval_f64`, every target).  A constant
  whose formula cancels was printed as that formula (`x·(√(10²⁰ + 1) −
  10¹⁰)` was 0 in Rust, C, Python, NumPy; it is 5·10⁻¹¹); constant factors
  the canonical form flattens into a product overflowed apart
  (`x·C(2000, 1000)/2²⁰⁰⁰` and `x·e⁻⁸⁰⁰·e⁸⁰⁰` were NaN everywhere); a
  shared `e^(10⁻²⁰) − 1` became the Rust literal 0; `x^(2⁵³ + 1)` at −1
  was 1.  Rust: `(y/x)^(−5)` and literals past `f64::MAX` did not compile,
  nested `sign`/`Heaviside`/cubes grew as 3ⁿ (466 MB, hangs).  Python:
  `x**y` returned complex numbers, a temporary hoisted out of a
  `Piecewise` branch raised `ValueError`, `x/2**1074` raised
  `OverflowError`; NumPy raised `TypeError` on integers past `int64`.
  Hunter: Rust 398 wrong → 4, C 406 → 4, Python 375 → 5, NumPy 360 → 3,
  10 Rust compile failures → 0, 6 hangs → 0 (the rest explained: f64
  limits of the targets).
- **The f64 special-function runtime** (`compile()`, `to_rust_fn`, the C
  helpers): `besselk(n, x)` for small `x` was off by orders of magnitude
  (`K₀(1.7·10⁻²¹⁰)` was 85.7, truly 483.1; now its series, DLMF 10.31);
  `binomial(x, k)` and `falling_factorial(x, k)` near small integers lost
  `x` (`binomial(1.7·10⁻¹⁶, 3)` was 0); `binomial(1/2, k)` for large `k`
  had relative errors to 5·10⁻⁸; `erfc` flushed its subnormal tail; the C
  helpers lacked the Stirling forms of `beta`/`binomial` (errors to
  5·10⁻¹⁰).  Against mpmath: 2,000+ wrong points → 0.
- **symplex-build `no_std` `min`/`max` dropped NaN** (its own copy of the
  `mod math` wrapper); it now uses symplex's.  `no_std` back ends print
  `core::f64::consts`.
- A `RootSum` (or other bound-variable node) depending on the arguments
  is refused by name by the emitters instead of "free symbol `__rs_t`"; a
  `RootOf` of a numeric polynomial is a constant (folded; it was refused).
  `fuzz_roundtrip` covers the printers of `RootSum`.

### Measured

- `tests/v34/` (0.35–0.37): 13 files, 88 tests.  nextest 13,685 tests
  (14 skipped), doctests 1,314.
- Rubi harness: 23,915 verified, 70 real_verified, 0 wrong, 0 undecided,
  0 timeouts (0.36: 14,522 / 69); wall 39–46 s with 12 jobs (was 15–22 s).
  Self-test: 55,475 verified, 0 wrong, 742 undecided (unchanged).
  `--negative-params`: 70 real_verified, 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.36.0: no semver update required.
- Hunters (before → after): code emitters (6,000 expressions × 3 points)
  Rust 398 wrong → 4, C 406 → 4, Python 375 → 5, NumPy 360 → 3, VM 41 →
  4, hangs 6 → 0; special-function runtime against mpmath 2,000+ wrong
  points → 0; branch-cut limits (1,188) 186 refused → 0, 0 wrong;
  one-sided series at cuts (864) 30 wrong → 0; asymptotic limits (600)
  583 refused → 5, 0 wrong; values above the range (2,000) 30 wrong, 937
  refused → 0, 53; Bessel at the turning point (400) 171 refused → 30;
  `polylog` (500) 4 wrong → 0; integration with `F(b) − F(a)` against
  quadrature (4,020) 0 wrong.
- Fuzzing: the `fuzz_integrate` and `fuzz_simplify` corpora (8,557 and
  8,641 inputs) replay with no input over 10 s.  On the release code all
  12 targets ran together with a 10-second limit (`fuzz_simplify` and
  `fuzz_integrate` 15 minutes, the others 10): `fuzz_numdist` 19,713,948
  inputs, `fuzz_refine` 14,196,495, `fuzz_lambertw` 2,962,899,
  `fuzz_parser` 1,982,858, `fuzz_eigenvects` 278,577, `fuzz_exact_matrix`
  229,886, `fuzz_roundtrip` 149,604, `fuzz_evalf` 116,752, `fuzz_calculus`
  52,697, `fuzz_poly` 39,870, `fuzz_simplify` 25,516, `fuzz_integrate`
  9,555: 0 crashes, 0 timeouts, 0 out-of-memory.

## [0.36.0] - 2026-10-09

An audit of the code new in 0.34 and 0.35 found more silent wrong
results, all fixed: numerical zeros printed for nonzero values (in-range
second-order cancellations, and values below the exponent range that a
function or a conversion flattened — 640 such zeros in two hunters, none
now), an antiderivative that jumped at infinitely many points
(`∫ sign(sin eˣ) dx`), and `solve` returning part of the roots of a
product.  Building expressions from huge integers no longer hangs, and
polynomial gcds, factoring and root isolation with large coefficients
are up to 800× faster.  `cholesky` and `ldl` accept Hermitian matrices.

### Breaking (behaviour; no signature changed)

- **`cholesky` and `ldl` take Hermitian matrices**: a matrix provably
  Hermitian and not symmetric is factored as `L·Lᴴ` / `L·D·Lᴴ` (SymPy's
  default `hermitian=True`); before, it was refused as "not symmetric".
  Provably symmetric matrices (every real one, and complex symmetric ones
  such as `[[2, i], [i, 2]]`) keep `L·Lᵀ`.  A matrix that is neither is
  refused with "matrix is neither symmetric nor Hermitian".
- **`solve` no longer returns part of the roots of a polynomial over
  ℚ(√p…, i)**: `(x² + i)·(x⁵ − √2·x − 1)` is refused ("7 distinct roots,
  of which 2 were found"); SymPy 1.14 returns the two.
- **`∫ P·|g|`, `P·sign(g)`, `P·H(g)` with a `g` holding `sin`/`cos` of the
  variable are refused** (see *Fixed*), also where the answer was right
  (`∫ |cos x − 1| dx`; SymPy gives `x − sin x`).
- A radical of `bᵉ·r` whose `b` is a composite of more than 2,048 bits
  found by the perfect-power test now leaves the radical, as SymPy writes
  it: `√(3·(p·q)⁴) = (p·q)²·√3` for `p = 2¹²⁷⁹ − 1`, `q = 2²²⁰³ − 1`
  (it stayed inside before).
- **A few true zeros are refused instead of printed `0`** by
  `eval_decimal`, where the evaluation loses a nonzero part of a value it
  cannot keep (see *Fixed*): `(sin²1 + cos²1 − 1)·besselj(0, e^(−10¹⁰))`,
  `abs(e^(i·asin(e^(−10¹⁰)/3))) − 1`, `f(x)·(sin²1 + cos²1) − f(x)` for
  `10⁻¹⁵⁰⁰ < x < 10⁻⁷⁵⁰` and a series function `f`, and zero balls with
  an exact input `u + h` whose second-order part needs more than the
  configured maximum precision.

### Fixed

- **`eval_decimal` printed `0` for nonzero values below the exponent
  range that a function without a rule for them flattened**:
  `besselj(0, e^(−10¹⁰)) − 1` (truly `−e^(−2·10¹⁰)/4`), `erfc(e^(−10¹⁰))
  − 1`, `sin(exp(e^(−10¹⁰))) − sin 1`, `2^(e^(−10¹⁰)) − 1`,
  `cos(besselk(0, 10¹⁰)) − 1`.  The same happened where a value below the
  range became a number alone and its smaller terms were lost:
  `log(e^(−10¹⁰) + e^(−2·10¹⁰)) + 10¹⁰`, `log(sin e^(−10¹⁰)) + 10¹⁰`,
  `√(t + t²)/√t − 1`, `abs(sin((1 + i)t)) − √2·t`, and in `erf`, which had no
  series (`erf(t) − 2t/√π`, truly `−2t³/(3√π)`).  Every such loss is now
  recorded, so these are refused ("not known to be 0"); `erf` is now its
  series, and `re`, `im` and `abs` work on the polynomial when its
  monomials are real.  Below-range hunter (2,743 cases, SymPy series and
  mpmath): 485 wrong `0` → 0.
- **Second-order hidden terms in range printed `0`**: `sin(1 + 10⁻³⁰⁰) +
  sin(1 − 10⁻³⁰⁰) − 2·sin 1` is `−8.414709848078965·10⁻⁶⁰¹`, `log(1 +
  10⁻³⁰⁰) + log(1 − 10⁻³⁰⁰)` is `−10⁻⁶⁰⁰`, `(1 + 10⁻⁴⁰⁰)^(1/2) − 1 −
  10⁻⁴⁰⁰/2` is `−1.25·10⁻⁸⁰¹`, `atan(10⁻⁴⁰⁰)·(sin²1 + cos²1) − 10⁻⁴⁰⁰
  + 10⁻¹²⁰⁰/3` is `2·10⁻²⁰⁰¹` (mpmath at two precisions).  The canonical
  form folds `1 + 10⁻³⁰⁰` into one rational, which the zero search held
  only to its own bits; the small part of an exact rational is now found
  (continued fraction, leading digits), the second-order term of a
  function at such an argument is recorded, and the search continues to
  the second-order bits.  Zero-search hunter (1,500 cases): 155 wrong `0`
  → 0, all 561 true zeros still `0`.

- **`∫ sign(sin eˣ) dx` was `(x − ln π)·sign(sin eˣ)`**, an antiderivative
  that jumps at every `x = ln(kπ)`, `k ≥ 2` (`F(2.93) − F(−2.31)` = 1.6695;
  mpmath `quad` 2.9267); its derivative is the integrand, so the
  differentiation check could not see it.  The `|g|`/`sign(g)`/`H(g)` rule
  took the principal roots the solver returns for a periodic `g` as all of
  its roots (also `eˣ·|sin eˣ|`, `cos x·sign(sin eˣ)`, `sign(cos eˣ)`,
  `sign(sin e⁻ˣ)`).  A `g` with a `sin`/`cos` of the variable is now
  refused (as SymPy leaves it); for `g ∈ ℚ[x]` the roots found must number
  the Sturm count; a root that does not evaluate is not taken for a
  complex one.  Integration hunter (2,420 integrands, `F′ = f` and
  `F(b) − F(a)` against mpmath `quad`): 6 wrong → 0.
- **`solve(x·(x⁴ + √3·x + 1))` was `[0]`**: the solver solves a product
  factor by factor and dropped a factor it could not solve; `(x² + 1)·(x³
  + √2·x + i)` gave `±i`, `(x − 1)²·(x³ + √2·x + 1)` gave `[1]`.  A
  polynomial over ℚ(√p…, i) with fewer roots found than distinct roots
  (its square-free degree over the field) is now solved whole.  Hunter
  (1,500 factored polynomials against mpmath `polyroots`): 16 partial root
  lists → 0.  The same for any product: a factor the solver returns no
  roots for (roots unknown, not absent) no longer drops out of the union:
  `solve(√x·(x³ + √2·x + 1))` and `solve(x²·(x − cos x))` were `[0]`,
  now refused (SymPy 1.14 raises `NotImplementedError` for the second).
- `cholesky([[2, i], [−i, 2]])` is `[[√2, 0], [−i·√2/2, √6/2]]` (SymPy 1.14
  the same); a pivot is also decided over one denominator (`2 − x²/(x² +
  1)` for a real `x`).
- **Building radicals and products from huge integers no longer hangs or
  takes seconds.**  `(v²)^(3/5)` for a 13,400-digit `v` took 28 s (a BPSW
  test of the base of the perfect square, which cannot change the result);
  bases over 2,048 bits are no longer tested (0.04 s).  Rational arithmetic
  in canonical sums and products no longer reduces with num-bigint's binary
  gcd, quadratic in the digits even against 1 (SymPy's `Rational.__add__`/
  `__mul__`, Henrici's sum): the product of twenty square roots of
  5,000-digit integers 2.7 → 0.7 s, `√` of a 200,000-digit integer 2.7 →
  1.4 s, `together` of ten `1/(x + n)` with 5,000-digit `n` 3.9 → 1.5 s.
  Radical splits are memoised, residues rule out most exponents before an
  exact root, and trial division takes one pass per word of primes.
- **Trigonometric special values at huge rational multiples of π** are
  decided by the denominator first: `simplify(sin(qπ)² + cos(qπ)²)` for
  `q = 3⁸⁰⁰⁰/7⁴⁰⁰⁰` 1.9 s → 0.06 s (5,000-digit random `q`: 4.5 → 0.14 s).

### Changed (performance; results unchanged)

- The Descartes–Euler resolvent of a quartic over ℚ(√p…, i) finds its
  rational roots from its components over ℚ instead of its degree-48 norm
  (same roots, same output): quartics over four square roots 3× faster.
- **Polynomial gcds with large coefficients use modular images and
  Lehmer's integer gcd** (new `poly/modgcd.rs`): one image modulo a word
  prime proves two polynomials coprime (one variable at a time in several
  variables), two polynomials in one variable get Brown's modular gcd,
  and the heuristic gcd (SymPy's `dmp_zz_heu_gcd`) runs on integer
  coefficients.  `ratsimp(Σ₁₀ 1/(x + nₖ))` with 5,000-digit `nₖ` 43.7 s →
  0.05 s, `together` 1.5 → 0.13 s, `simplify` 2.8 → 0.14 s, four-variable
  gcds with 30-digit coefficients 4.0 → 0.12 s (release).
- **Factorisation lifts quadratically** (multifactor Hensel lifting,
  SymPy's `dup_zz_hensel_lift`): `factor((x + a)(x + b)(x² + c))` with
  5,000-digit `a`, `b`, `c` 3.9 s → 0.03 s.
- **Real-root isolation cuts the half-line around the root magnitudes**
  (Newton polygon) before bisecting: sign queries on a quartic with
  5,000-digit coefficients 1.3 s → 4 ms.
- **Fraction arithmetic in the polynomial layer** no longer pays
  num-bigint's binary gcd: Hermite reduction of `(c + dx)¹⁰/(a + bx)²¹`
  with 30-digit parameters 3.8 s → 0.16 s.
- **Interning a rational hashes in linear time** (its value modulo a
  prime, the same for every representation): `poly_gcdex` with 30-digit
  rational coefficients 4.5 s → 0.15 s.
- Construction hunter (10,000 seeds): 43 slow / 1 hang → 1 / 0; a new
  polynomial hunter (3,000 seeds): 256 slow / 21 hangs → 11 / 0, results
  identical.  Rubi `--check` CPU 209 → 182 s.

### Measured

- `tests/v34/` (0.35 and 0.36): 9 files, 43 tests.  nextest 13,640 tests
  (14 skipped), doctests 1,313.
- Rubi harness: 14,522 verified, 69 real_verified, 0 wrong, 0 undecided
  (unchanged; wall 16–22 s with 12 jobs).  Self-test: 55,475 verified, 0
  wrong, 742 undecided (unchanged).  `--negative-params`: 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.35.0: no semver update required.
- Hunters (before → after): below-range values (2,743) 485 wrong `0` → 0;
  zero search with identities and hidden terms (1,500) 155 → 0; the 0.35
  hidden-term hunter (5,000) still 0; integration with `F(b) − F(a)`
  against quadrature (2,420) 6 wrong → 0; factored polynomials over
  ℚ(√p…, i) (1,500) 16 partial root lists → 0; construction paths with
  huge integers (10,000) 118 slow / 12 hangs → 1 / 0; polynomial
  operations with large coefficients (3,000) 256 slow / 21 hangs → 11 / 0.
- Fuzzing: every saved input replays in 0–0.7 s.  On the release code
  all 12 targets ran together with a 10-second limit (`fuzz_simplify` and
  `fuzz_integrate` 15 minutes, the others 10): `fuzz_numdist` 20,942,340
  inputs, `fuzz_refine` 14,544,199, `fuzz_lambertw` 3,052,448,
  `fuzz_parser` 2,171,239, `fuzz_roundtrip` 1,255,115, `fuzz_eigenvects`
  289,015, `fuzz_exact_matrix` 253,644, `fuzz_evalf` 122,165,
  `fuzz_calculus` 50,323, `fuzz_poly` 41,271, `fuzz_simplify` 26,466,
  `fuzz_integrate` 11,814: 0 crashes, 0 timeouts, 0 out-of-memory (the
  polynomial speed-ups raised every target's throughput over the 0.35
  campaign).

## [0.35.0] - 2026-10-08

The last known class of silent wrong numbers in numerical evaluation is
gone: a value that cancelled to zero at the working precision was
printed `0` even when a term that is not zero had been lost in the
cancellation (`sin²1 + cos²1 − 1 + e^(−10¹⁰)` is `e^(−10¹⁰)`, not `0`);
a hunter found 3,159 such zeros in 5,000 cases on 0.34, none now.  More
expressions that are undefined everywhere stay undefined, and several
refusals of 0.34 are values now: Bessel functions of large order by
their uniform expansions, Bessel functions and quotients below the
exponent range, `polylog` of very negative order, `jacobi` to degree
5000.

### Breaking (behaviour; no signature changed)

- **A value that is zero to the precision reached is no longer printed
  as `0` when the evaluation lost something certainly not 0 below its
  error**, or does not hold an exact input in full at that precision: it
  is evaluated at the precision that shows what was lost, and refused
  beyond the configured maximum (`PrecisionExhausted`) or when the lost
  term lies below the exponent range (`Unevaluable`, "not known to be
  0").  True zeros still print `0` (`sin²1 + cos²1 − 1`,
  `exp(−10¹⁰)·(sin²1 + cos²1) − exp(−10¹⁰)`); `eval_f64` still returns
  `0.0` for a lost term below the exponent range, its correctly rounded
  value.  See *Fixed*.
- **More expressions that are undefined at every point give `nan`**, and
  `expand` no longer distributes over a denominator that is zero by a
  trigonometric or hyperbolic identity: `expand(y·(y + 3)/(sin 2x −
  2·sin x·cos x))` is `zoo` (was `y²/s + 3y/s`), `expand(1/(x/s + 1/s))`
  is `nan` (was unevaluated).  SymPy 1.14 gives `0` or the distributed sum
  for these; symplex deliberately differs.  See *Fixed*.
- **Refusals that are now values**: `erfc(10⁸)·10⁸·e^(10¹⁶)` is
  `0.5641895835477563` (pinned as refused in `tests/v30` since 0.31: an
  `exp` above the exponent range is now scaled in a product with a factor
  below it); `polylog(−n, z)` for `1000 < n ≤ 10⁶` and `jacobi` up to
  degree 5000 evaluate (refused in 0.34); see *Added*.

### Added

- **Bessel functions of large order away from the turning point** take
  the uniform (Debye) expansions with Olver's error bounds (DLMF 10.41,
  10.19; new `evalf/bessel_debye.rs`): `bessely(20000, 300)`,
  `besselk(20000, 300)`, `bessely(20000, 30000)` and `besseli(10⁶, 10⁶)`
  were refused in 0.34 ("the Neumann series would take n terms", "more
  than 50,000 terms") and take 1–13 ms (mpmath: `bessely(20000, 300)` =
  `−1.333952734774281e+33811`, `besselk(20000, 300)` =
  `2.208253217266176e+33810`).  At the turning point (`x ≈ ν`) they are
  still refused.
- **Bessel functions below the exponent range are held scaled**: `J_ν`
  and `I_ν` of huge order as `e^L·₀F₁(; ν + 1; ∓x²/4)` with `L = ν·ln(x/2)
  − ln Γ(ν + 1)` (as mpmath's `besselj`), so their logarithms and quotients
  evaluate: `log(besselj(8345185991999992, 61/10²⁷))` =
  `−7.87890140073435·10¹⁷`, `besselj(10⁹, 1)/besselj(10⁹, 2)` =
  `2.168·10^(−301029996)`.  Quotients of other values below the range, and
  products with an `exp` above it, evaluate too: `erfc(10⁵)/erfc(10⁵ + 1)`,
  `exp(−10¹⁰)/exp(−10¹⁰ + 1)` = `e⁻¹` (both refused in 0.34).
- **`polylog` of order −1001 to −10⁶** sums the poles of `Li₋ₙ`
  (Jonquière's formula, as mpmath's `polylog_general`): `polylog(−1500,
  1/2)` 1 ms (refused in 0.34; mpmath `4.011514728419479e+4353`).
- **`jacobi` up to degree 5000**, the cancellation of the explicit sum
  measured (as mpmath's `hypsum`) instead of assumed: `jacobi(2500, 1/3,
  1/5, 1/7)` 0.12 s (refused in 0.34).

### Fixed

- **`abs(exp(I))` stayed unevaluated** and the norm of the matrix
  `[[exp(I)]]` was `√(sin²1 + cos²1)`: `|e^z| = e^(Re z)` on all of ℂ
  (SymPy's `Abs.eval`), for a constant `z` with an exact real part
  (`abs(exp(2 + 3i))` = `e²`, `abs(exp(i·e^i))` = `e^(−sin 1)`), and the
  Frobenius norm takes `|c·e^z|² = |c|²·e^(2·Re z)`; both are `1` now
  (SymPy 1.14 the same).
- **`1 + besselj(10⁹, 1)` was refused** ("not 0 but underflows"; 0.33
  printed `1` only by accident).  `J_ν(x)` with `ν > |x| > 0` has no zero
  (DLMF 10.21.3: `ν ≤ j′_ν,₁ < j_ν,₁`), so its underflow is a nonzero
  number of known sign, as `I_ν`'s already was: `1 ± besselj(10⁹, 1)` is
  `1`; `besselj(10⁹, 1) − besselj(10⁹, 1)` is still `0`.
- **Undefined expressions that still got a value**: `ratsimp(sin((√2 +
  e)/(sin²1 + cos²1 − 1))·y²·((√y + √x)² − x − y − 2√x·√y))` was `0` (a
  function at `c/0 = zoo` is `nan`; `0·sin(c/0)` was `0` too); the
  canonical `0·D⁻¹`, `zoo·f`, `∞ + t` looked only one level into `D`:
  `0/(x + y·(1/d₁ + 1/d₂))` with `d₁`, `d₂` zero was `0`, now `nan`.
  `expand(y·(y + 3)/(sin 2x − 2·sin x·cos x))` (see *Breaking*): the
  residue test of the canonical form relates `sin`, `cos`, `tan` through
  `e^(iu)` and `sinh`, `cosh`, `tanh` through `eᵘ` (Euler's formulas), so
  such a denominator is suspected without multiplying anything out, then
  confirmed by the identity test.  `(sin²x + cos²x − 1)²/√(cosh²x −
  sinh²x − 1)` was `zoo` from `simplify`, now `nan`.  The
  undefined-expression hunter (5,000 × 5 routes): 40 → 30 wrong, all
  remaining as SymPy (`T/T = 1` for an identity zero `T`, like terms over
  an identity zero); all six routes on 2,000 more: 30 → 23; with more
  identities (4,000): 178 → 82.
- **`(sin²u + cos²u − 1)·zoo` was `zoo` for `u = besselj(10⁵, 1)`**, a
  constant the 0.34 cost guard does not evaluate: the identity is now
  decided with `u` taken for a symbol, `nan`.  The identity tests of
  `ratsimp`, `expand` and `simplify` never evaluate such a part either:
  `((x + 1)² − x² − 2x − 1)/(sin²u + cos²u − 1)` with `u = jacobi(999,
  1/3, 1/5, 1/7)` took 107–119 s (debug), now milliseconds, the same
  `nan`.
- **`eval_decimal` printed `0` for nonzero values whose smallest terms a
  cancellation hid** — the one known class where evaluation printed a
  wrong number without warning.  The zero search (1,024 bits beyond the
  working precision) takes a ball around 0 that shrinks with the
  precision for a 0; when the larger terms cancel exactly, the value is
  what the evaluation lost below that ball: a term below the exponent
  range (`sin²1 + cos²1 − 1 + exp(−10¹⁰)`, truly `exp(−10¹⁰)`), the next
  term of a series (`sin(exp(−10¹⁰))·(sin²1 + cos²1) − exp(−10¹⁰)`,
  truly `−exp(−3·10¹⁰)/6`; `atan(10⁻⁴⁰⁰)·(sin²1 + cos²1) − 10⁻⁴⁰⁰`,
  truly `−10⁻¹²⁰⁰/3`), the square of the small part of a sum
  (`(√2 + 10⁻⁴⁰⁰)²·(sin²1 + cos²1) − 2 − 2√2·10⁻⁴⁰⁰`, truly `10⁻⁸⁰⁰`),
  or the digits of an exact input beyond the precision (`sin(2/3 +
  10⁻⁴⁰⁰) − sin(2/3)`, truly `7.86·10⁻⁴⁰¹`: both arguments round to the
  same float).  The evaluator now records every term certainly not 0
  that a sum, a series of `sin`/`tan`/`atan`/`cos`/`exp`/… at a small
  argument, or a power or product of sums with small parts loses below
  its error, and the bits that hold every exact input; a zero ball is
  pursued to the precision that keeps them.  Below the exponent range
  an inexact factor in range of a product is a factor of the monomials
  rather than part of a number, so `F·sin(t) − t` keeps its `t³` term
  apart.  A differential hunter (5,000 expressions built from identities
  that are exactly 1 or 0, such as `sin²a + cos²a`, with a hidden term
  that is 0, in range down to `10⁻⁴⁰⁰⁰`, or below the range; values
  against mpmath at two precisions): 0.34.0 printed 3,159 wrong `0`s
  (2,005 of them below the range); now 0 wrong — 1,399 values, all 1,020
  true zeros still `0`, 2,581 refused (2,117 below the range, 464 beyond
  the configured precision).

### Measured

- `tests/v34/`: 4 files, 21 tests.  nextest 13,606 tests (14 skipped),
  doctests 1,313.
- Rubi harness: 14,522 verified, 69 real_verified, 0 wrong, 0 undecided
  (unchanged; wall 20–22 s with 12 jobs).  Self-test: 55,475 verified, 0
  wrong, 742 undecided (unchanged).  `--negative-params`: 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates:
  identical.
- `cargo semver-checks` against 0.34.0: no semver update required.
- Hunters (before → after): hidden terms (5,000) 3,159 wrong `0` → 0;
  undefined expressions (5,000 × 5 routes) 40 → 30 wrong, all as SymPy;
  special functions at extreme parameters (1,500) 460 → 1,110 evaluated,
  0 wrong, slowest 0.38 s.
- Fuzzing: every input the nightly runs and the local campaigns saved
  since 0.33 replays in 0–0.9 s.  `fuzz_integrate` alone for 15 minutes
  on 0.34.0 (it was starved in the 0.34 campaign): 12,831 inputs, 0
  crashes, 0 timeouts.  On the release code all 12 targets ran together
  with a 10-second limit (`fuzz_simplify` and `fuzz_integrate` 15
  minutes, the others 10): `fuzz_numdist` 18,507,653 inputs,
  `fuzz_refine` 12,647,782, `fuzz_lambertw` 2,626,048, `fuzz_roundtrip`
  858,584, `fuzz_parser` 497,866, `fuzz_eigenvects` 197,162,
  `fuzz_exact_matrix` 195,490, `fuzz_evalf` 91,682, `fuzz_calculus`
  44,193, `fuzz_poly` 29,644, `fuzz_simplify` 22,249, `fuzz_integrate`
  3,090: 0 crashes, 0 timeouts, 0 out-of-memory.

## [0.34.0] - 2026-10-08

Every problem the nightly fuzz runs found since 0.33 is fixed: radicals
of 1,000-digit numbers that took seconds, a limit that came out `0`
instead of −1.862 (complex arguments meeting a branch cut — a hunter
found 131 such wrong one-sided limits in 0.32, none now), Bessel
functions of huge order that froze, and high-order `polygamma` that took
seconds.  A 74-second refusal in the integrator became a closed form in
0.17 s, and the Rubi suite gained 162 verified integrals.  Numbers too
small for the exponent range are no longer printed as `0` when they are
differences of such numbers, `solve` and `eigenvals` handle cubics and
quartics with coefficients in ℚ(√p…, i), and more expressions that are
undefined everywhere stay undefined.  Hunters on the way found and fixed
wrong values in `polylog` of large negative order and in Bessel
functions of huge order.

### Breaking (behaviour; no signature changed)

- **More expressions that are undefined at every point give `nan`** (or
  an evaluation error) instead of a value: a constant `0/0` under `eval`
  (`(exp(2) − exp(1)²)/(sin²1 + cos²1 − 1)` was `0`), zeros by identities
  of exponentials and radicals in canonical products
  (`(exp(2x) − exp(x)²)/(exp(2x) − exp(x)²)` was `1`,
  `(exp(2) − exp(1)²)/(√2² − 2)` was `zoo`; SymPy: `nan`), like terms over
  a denominator that is zero everywhere (`2/D + 3/D` was `5/D`).
- **`eval_decimal` refuses a mixed-sign sum of values below the exponent
  range** instead of printing `0` (see *Fixed*); one that is zero at the
  scale of its terms (`exp(−10¹⁰)·(sin²1 + cos²1) − exp(−10¹⁰)`) is still
  `0`.  Below-range values now carry their series to the fifth order with
  exact coefficients, so second-order cancellations are decided too
  (`log(1 + exp(−10¹⁰)) − exp(−10¹⁰)` printed `0`; it is refused as a
  nonzero value, and `log` of its negative is `−20000000000.693…`).
- **New refusals where evaluation hung or took tens of seconds**:
  `polylog(−n, z)` below order −1000, `jacobi` above degree 2000,
  `bessely`/`besselk` of a large integer order with `x² > 2(n − 1)`, and a
  `besseli` series that would need more than 50,000 terms.  The canonical
  zero test skips a constant holding a special function at a parameter of
  magnitude 10⁵ or more, or an orthogonal polynomial of degree 200 or more
  (as before 0.34): such a constant is not taken for 0.

### Added

- **`solve` gives the radical roots of cubics and quartics with
  coefficients in ℚ(√p…, i)** (Cardano; Ferrari or Descartes–Euler,
  following SymPy's `roots_quartic` case by case, exact in the field):
  `x³ + √2·x + i` was refused as "not polynomial"; a polynomial it cannot
  solve now says so.  `eigenvals` of algebraic matrices with an
  irreducible quartic factor (`[[1, √2, 0, i], [0, 2, i, 1], [1, 0, √3, 0],
  [i, 1, 0, 1]]` had none).  A hunter against mpmath `polyroots`/`eig`
  (600 polynomials and 3×3/4×4 matrices over ℚ(√2, √3, i)): 493 refused
  → 0, all roots verified.
- **evalf keeps values below the exponent range scaled** (`m·2^k` with an
  unbounded `k`, as mpmath's exponents) through `exp`, products, powers,
  sums, `ln`, `Ei` and `erfc`, and an exact rational plus such a value:
  `log(exp(−10¹⁰) − exp(−2·10¹⁰))` = `−10¹⁰`, `log(erfc(10⁵))` =
  `−10000000012.0853…` (both refused before).

### Fixed

- **Bessel functions of huge order froze construction and evaluation**
  (a local `fuzz_roundtrip` run before this release: four inputs over 60 s
  each).  Building `cos(besselj(8345185991999992, 61/10²⁷))/sin(…)` never
  finished: the canonical zero test evaluated the Bessel function, and
  `(x/2)^n` was taken by `n` multiplications.  From order 10⁴ the
  evaluator now takes `(x/2)^ν/Γ(ν + 1)` in log space, as mpmath's
  `besselj`, and refuses a value certainly below the exponent range at
  once; orders beyond 2⁶³ (`besselj(−10²⁰, 258)`) aborted with a stack
  overflow.  `bessely(5000, 1)` 17 s → 22 ms, `bessely(10⁵, 1)` never
  finished → 1 ms; the four inputs 0–2 ms.  Wrong values on the way:
  `besselj(10⁸, 137)` printed `0` (it is `8.72e-573001500`, now computed).
- **Building `sin(10^10321809999995599999)·∞` took 0.8 s** (9.5 s in the
  release fuzz run): orienting `x·∞` asks whether the 20-digit exponent
  is prime, and the assumption system answered by trial division up to
  `√n`.  It now uses the deterministic Miller–Rabin test for `u64`
  (1 ms).
- **High-order `polygamma` took seconds** (the nightly `fuzz_evalf`
  failure of 2026-10-05: `polygamma(1755, 1/10)` 4.7 s locally, over 30 s
  on CI): `n!` and the asymptotic coefficients were built from
  gcd-reduced rationals; exact integers give the same digits.
  `polygamma(1755, 1/10)` 4 ms, `polygamma(9000, 1/3)` never finished →
  22 ms.
- **`polylog` of a large negative order was wrong and slow**:
  `polylog(−200, −1/2)` was `2.03e296` (it is `−5.15e272`; mpmath),
  `polylog(−1000, −1/2)` `−1.84e2376` after 32 s (it is `−4.80e2059`);
  the cancellation of `Li₋ₙ` at negative `z` is now measured, and the
  Stirling numbers are built one row at a time (`polylog(−601, 4/13)`
  18 s → 26 ms).  `jacobi` of large degree is summed term by term
  (`jacobi(1100, …)` 6 s → 0.05 s).  A hunter over special functions at
  extreme parameters (3,000 cases, values against mpmath): 113 hangs, 11
  crashes, 17 calls over 1 s and 1 wrong value → 0, slowest 0.48 s.
- **Limits where a complex argument meets a branch cut gave wrong values**
  (the nightly `fuzz_calculus` failure of 2026-10-03:
  `limit(x/(acosh(acosh(x)) − acosh(acosh(0))), x, 0, '+')` was `0`; it
  is ≈ −1.862, SymPy `I*sqrt(-2 + I*pi)*sqrt(2 + I*pi)/2`).  Three
  causes: Gruntz rewrote `acosh u` as `ln(u + √(u² − 1))`, which is
  `acosh u` only for `Re u > 0`, now SymPy's `ln(u + √(u + 1)·√(u − 1))`
  (`limit(acosh(x) − ln(−x), x, −∞)` was `−∞`, it is `ln 2 + iπ`); the
  L'Hôpital fallback assumed analyticity where a non-real argument
  crosses a cut (`x/(ln(−2 + ix) − ln(−2))` was `2i` from both sides; it
  is `0` from the left); and the series of `f(u₀ + w)` with `u₀` on a cut
  of `f` used the coefficients along the cut for a `w` leaving it
  (`x/(asin(2 + ix) − asin 2)` was `√3` from both sides; `0` from the
  right).  Each side is now right or refused.  A hunter over difference
  quotients of `ln`, `√`, `∛`, the inverse trigonometric and hyperbolic
  functions at points on and off their cuts (1,188 one-sided limits
  against certified evaluation at `±10⁻²⁵`): 0.32.0 had 131 wrong, now
  0 wrong (1,002 right, 186 refused).
- **Mixed-sign sums of values that underflow printed `0`**:
  `exp(−10¹⁰) − exp(−2·10¹⁰)` (mpmath `9.2786e-4342944820`),
  `Ei(−10¹⁰) + exp(−10¹⁰)`, `log(1 + exp(−10¹⁰))`, `cos(exp(−10¹⁰)) − 1`
  — now refused as a nonzero value below the range; an undecidable one
  (`besselk(0, 10¹⁰) − airyai(10⁷)`) is refused as such.  `solve(exp(−10¹⁰),
  x)` said every `x` is a solution.  An underflow hunter (2,100 cases
  against mpmath): 1,007 wrong `0` → 0.
- **Undefined expressions in `ratsimp`, `expand` and the trigonometric
  simplifiers**: `ratsimp`/`simplify` of `xy/(1/(x(x + 3) − x² − 3x) + ((x +
  y)² − x² − 2xy − y²)/(x(y + 4) − xy − 4x))` was `0` (`1/0 + 0/0` is `nan`,
  not `zoo`; SymPy `nan`); `simplify_trig`, `fu`, `simplify_powers`,
  `expand` and `ratsimp` see a denominator that is zero by a
  trigonometric identity when the numerator is zero too (`expand(((x + 1)²
  − x² − 2x − 1)/(sin²x + cos²x − 1))` was `0`).  The canonical zero test
  (a residue at a pseudo-random point) now computes modulo p² with `i`
  exact and exponentials multiplicative, so it sees `exp(2x) = exp(x)²`.
  An undefined-expression hunter (5,000 cases, routes canon/`expand`/
  `ratsimp`/`simplify_trig`/constants): 4,668 wrong → 101, then → 40:
  an identity-zero factor beside a vanishing denominator is tested too
  (`simplify(((exp(2x) − exp(x)²)/(…))/((x − 2)² + (…)/(exp(x + y) −
  exp(x)·exp(y))))` was `0`), and a function argument undefined everywhere
  makes the function undefined (`cos((y + 4)/(y − 3 + (sin 2x − 2 sin x
  cos x)/(e² − e¹²)))` simplified to `1`).  Of the 40, 34 are cases where
  SymPy gives the same value (`T/T = 1` for a `T` zero by an identity).
- **Second-order cancellations below the exponent range printed `0`**:
  `log(1 + exp(−10¹⁰)) − exp(−10¹⁰)` (it is `−t²/2`, `t = e^(−10¹⁰)`)
  and `sin(exp(−10¹⁰)) − exp(−10¹⁰)` (`−t³/6`).  A hunter (1,000 cases,
  SymPy series and mpmath): 681 wrong `0` → 0 (977 right, 5 refused as
  undecided).
- **Radicals of integers with thousands of digits took seconds** (the
  nightly `fuzz_roundtrip` timeout of 2026-10-01: 33 s on CI, 4 s locally
  for a `√(p/q)` with 1,000-digit terms): splitting perfect powers out of
  a remainder over the factoring bound ran a BPSW primality test on it
  (0.1 s at 1,200 digits) and took its exact `q`-th root for every prime
  `q` up to its bit length (0.24 s at 10,000 bits) — neither changes the
  split of a remainder that is not a perfect power.  The primality test
  is skipped there, and a residue filter (Euler's criterion modulo primes
  `ℓ ≡ 1 (mod q)`) discards almost every exponent: `perfect_power` of a
  10,000-bit number 244 ms → 3 ms, those radicals 0.1–0.55 s → 5–12 ms;
  the nightly input 4 s → 44 ms.  Canonical forms are unchanged (byte
  identity identical).
- **`∫ (√x + |x|)/(x + x⁻² + 1) dx` was refused after 74 s** (51 s in
  0.32; the local `fuzz_integrate` timeout of the 0.33 release): by parts
  ran before the rule for `P·|g|`, took `u = x²` in `x²·|x|/(x³ + x² +
  1)` and integrated `v·du` of the Cardano-root antiderivative.  The `|g|`
  rule now runs first; by parts that leaves a multiple of the integrand
  itself (`∫ x²·sign(x)`: `v·du = 2x²·sign(x)`) solves the cycle, as
  SymPy's `manualintegrate` does, instead of recursing to the depth limit;
  and the terms of a sum left unevaluated get every stage of the pipeline
  separately (the substitution `x = s²` for the `√x` term refused the
  whole sum).  The integral now has a closed form in 0.17 s (SymPy 1.14 did
  not finish in 100 s).  Rubi: 14,360 → 14,522 verified, 68 → 69
  real_verified, 0 wrong.
- The `eval_decimal` docs describe the underflow behaviour above.

### Measured

- `tests/v33/`: 8 files, 41 tests.  nextest 13,584 tests (14 skipped),
  doctests 1,312.
- Rubi harness: 14,522 verified, 69 real_verified, 0 wrong, 0 undecided
  (0.33: 14,360 / 68).  Self-test: 55,475 verified, 0 wrong, 742
  undecided (unchanged).  `--negative-params`: 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical
  (against outputs regenerated from `faea25d`, whose outputs had matched
  the long-standing references; those references, kept in `/tmp`, were
  lost).
- `cargo semver-checks` against 0.33.0: no semver update required.
- Hunters (before → after): branch-cut limits (1,188 one-sided limits)
  131 wrong → 0; special functions at extreme parameters (3,000) 113
  hangs, 11 crashes, 1 wrong → 0; values below the exponent range 1,007
  (2,100 cases) and 681 (1,000) wrong `0` → 0; undefined expressions
  (5,000 × 5 routes) 4,668 wrong → 40; algebraic roots and eigenvalues
  (600) 493 refused → 0.
- Fuzzing: every input the nightly runs saved since 0.33 replays in
  0–85 ms (`fuzz_roundtrip` 2026-10-01, `fuzz_calculus` 2026-10-03,
  `fuzz_evalf` 2026-10-05), as do the local timeouts of the 0.33 release
  (`fuzz_integrate`, 0.27 s) and of this one (`fuzz_roundtrip`, 0–3 ms).
  On the release code all 12 targets ran together with a 10-second limit
  (`fuzz_simplify` and `fuzz_integrate` 15 minutes, the others 10):
  `fuzz_numdist` 17,740,811 inputs, `fuzz_refine` 12,196,148,
  `fuzz_lambertw` 2,535,462, `fuzz_roundtrip` 785,636, `fuzz_parser`
  420,152, `fuzz_exact_matrix` 195,699, `fuzz_eigenvects` 192,644,
  `fuzz_evalf` 94,412, `fuzz_calculus` 43,294, `fuzz_poly` 30,411,
  `fuzz_simplify` 19,864, `fuzz_integrate` 3,226 (most of its time went
  to replaying its corpus on the loaded machine): 0 crashes, 0 timeouts,
  0 out-of-memory.  One slow unit (9.5 s, the `sin(10^…)·∞` above) is
  fixed.

## [0.33.0] - 2026-10-01

The nightly fuzz run is green again, and four kinds of silent wrong
answer are gone.  The 2026-09-30 nightly found a series that took seconds
to give up (`sinh(x^x)` at 0, through `x^x = e^(x·ln x)`) and an oracle
that called a correct "divergent" wrong; series through logarithms are
now decided from the two one-sided expansions at once, in the way SymPy
expands around a logarithmic argument, and the oracle no longer trusts a
quadrature that cancels by symmetry.  Expressions that are undefined
everywhere (a denominator that is zero only once multiplied out, or by an
identity like `tan x·cos x − sin x`) stay undefined under `expand`,
`simplify` and canonicalisation instead of becoming `0`, and the default
matrix norm is right for complex entries.

### Breaking (behaviour; no signature changed)

- **`series_dir` from the left is log-extended in `ln(−x)`**, as from the
  right in `ln x` and as SymPy's `dir='-'`: `series_dir(x^x, x, 0, 3,
  Left)` is `1 + x·(ln(−x) + πi) + x²·(ln(−x) + πi)²/2` (the same
  values; it went through a Puiseux substitution and printed
  `1 − x·(−ln(−x) − πi) + …`).
- **`Matrix::norm()` / `norm_frobenius()` sum `|aᵢⱼ|²`**, as SymPy's
  `Matrix.norm()`; they summed `aᵢⱼ²` ("entries treated as real"), so
  every complex matrix had a wrong norm: `[[i, 0], [0, 2]]` is `√5` (was
  `√3`).  An entry not provably real gives `abs(a)^2` (`[[a, b]]`:
  `sqrt(abs(a)^2 + abs(b)^2)`, was `sqrt(a^2 + b^2)`), one with known
  real and imaginary parts `re² + im²`; provably real entries are
  unchanged.  `norm_1`, `norm_inf`, `norm_p` and `condition_number` were
  already right (a norm hunter against numpy: 1,422 wrong of 4,512 → 0,
  all in `norm`/`norm_frobenius`).
- **A sum that is zero everywhere is a zero in canonical products**:
  `(x·(x + 1) − x² − x)/0` and `zoo·(x·(x + 1) − x² − x)` are `nan`
  (were `zoo`), `P/P` and `0/P` are `nan` for such a `P` (were `1` and
  `0`; SymPy 1.14 gives `zoo*P`, `1`, `0`), `zoo + 2/P` is `nan` (was
  `zoo`), so `subs` of numbers into such expressions no longer gives `0`.
  The test (a residue at a pseudo-random point, then an exact
  confirmation) runs only on the rare paths — a product with `zoo` or a
  zero coefficient, a base met with exponents of both signs, a sum with an
  infinity; byte identity of the certificate generators unchanged.

### Added

- **Series of a function without a series rule of an expanded argument**
  (`acos`, `acosh`, `Γ`, `atan`/`asin`/`tan`/`erf` away from 0, …) use
  the Taylor coefficients of the function at the argument's constant term,
  as SymPy's `Function._eval_nseries`, also when the argument carries a
  logarithm: from the right `atan(x^x) = π/4 + x·ln(x)/2 −
  x³·ln(x)³/12 + …` and `atan(x^(x²)) = π/4 + x²·ln(x)/2 + …` (refused
  after up to 2.8 s; SymPy raises `PoleError`).  `e^(m·ln|x| + …)` with
  an integer `m` is `|x|^m·e^(…)`: `x^(x + 1) = x + x²·ln x + …` from the
  right (refused; SymPy: `O(x**3)`, which is wrong).

### Fixed

- **Series with a logarithmic singularity took seconds to refuse** (the
  nightly `fuzz_calculus` slow unit of 2026-09-30: `series(sinh(x^x), x,
  0, 3)` 0.4 s, 10 s on CI): two-sided, `ln x` fell to the
  differentiation fallback, which asked the limit engine for the limits
  of ever larger derivatives, once more for each of five pole-retry
  multipliers.  A two-sided expansion through a logarithm is now decided
  from the two log-extended one-sided expansions: it exists when they
  agree and neither has a logarithm up to the requested order
  (`ln(sin x) − ln x = −x²/6 + …`, as before), otherwise the refusal is
  immediate.  Pole retries are skipped when the function has no pole
  there or its two sides differ (`atan(e^(−1/x))`: 0.14 s → under 10 ms).  Over
  `f(g)` for `f ∈ {sinh, sin, exp, asin, atan, ln(1 + ·), id}`,
  `g ∈ {x^x, x·ln x, |x|^(1/3), √x, e^(−1/x), x^x − 1, x^(x²), ln x}`,
  three directions, orders 3 and 5: 58.8 s → 0.3 s in all, the slowest
  2.8 s → 21 ms.  A hunter over random compositions with logarithms,
  `x^x`, `|x|`, `e^(−1/x²)` (800 cases, residual at 90 digits): 2 wrong
  (`series_dir(x^(x + 1), x, 0, 3, Left)` was `0`), 8 hangs over 8 s and
  70 more calls over 1 s, 476 verified → 0 wrong, 0 hangs, slowest
  0.44 s, 587 verified.
- **`expand` turned undefined expressions into a value**: a denominator
  zero everywhere once its fractions are combined (`−x/(x + 1) + x·(−x/(x
  + 1) + 1)`) or once multiplied out (`(x + y)² − x² − 2xy − y²`), also
  under `√`, `sin`, `|·|`, is decided before multiplying out:
  `expand((x·(x + 1) − x² − x)/(−x/(x + 1) + x·(−x/(x + 1) + 1)))` is
  `nan` (was `0`), `expand(|x − 3|/(cos x + 2 + (x + 3)/((x + y)² − x² −
  2xy − y²)))` is `0` (was `nan`).  An infinite factor is no longer
  distributed over a sum: `expand((x + 1)·∞)` stays `(x + 1)·∞` (was
  `x·∞ + ∞`, `nan` at `x = −1/2`).  An undefined-expression hunter
  (8,000 cases, evaluation at random points): `expand` wrong 628 → 0,
  canonical form and `subs` 253 → 3.
- **`simplify` with a denominator that is zero only by an identity of
  its functions** (`tan x·cos x − sin x`, `sin²x + cos²x − 1`,
  `cosh²x − sinh²x − 1`, `tanh x·cosh x − sinh x`) gave `0`:
  `simplify(((x + 1)² − x² − 2x − 1)/(tan x·cos x − sin x))` is `nan`
  (SymPy 1.14: `0`), and a numerator that vanishes by an identity over a
  zero denominator is `nan`, not `zoo`: `simplify((x + 1)·(sin 2x −
  2·sin x·cos x)/(cosh²x − sinh²x − 1))` (was `zoo`).  Each denominator
  with a function in it is evaluated (certified) at a sample point — a
  nonzero value settles it at once — and a zero at two points is
  confirmed exactly (as a rational function of exponentials once the
  trigonometric and hyperbolic functions are written with `exp`).
  `ln(x²) − 2·ln x`, nonzero over ℂ, is not taken for zero.  A hunter
  (2,000 cases): 430 wrong and 48 left unchanged → 0 and 0; Rubi wall
  time unchanged.
- The docs of `dot` say it is bilinear (no conjugation, as SymPy's `dot`):
  `dot([1, i], [1, i]) = 0`; `singular_values` uses `AᴴA`.
- **The `fuzz_calculus` oracle called a correct `Divergent` wrong**
  (nightly 2026-09-30, `∫₀^∞ ln(√x)/x dx`): its quadrature maps
  `[0, ∞)` by `x = t/(1 − t)`, which sends `x ↔ 1/x` to `t ↔ 1 − t`, and
  the integrand is odd under it, so the Gauss–Legendre nodes cancelled
  to `0 ± 0`.  The oracle now also requires the quadrature of `|f|` to
  converge before trusting a value, and a sum to converge absolutely
  before calling `Divergent` wrong.

### Measured

- `tests/v32/`: 4 files, 21 tests.  nextest 13,538 tests (14 skipped),
  doctests 1,312.
- Rubi harness: 14,360 verified, 68 real_verified, 0 wrong, 0 undecided,
  wall 18 s with 12 jobs (all unchanged).  Self-test: 55,475 verified,
  0 wrong, 742 undecided (unchanged).  `--negative-params`: 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
- `cargo semver-checks` against 0.32.0: no semver update required.
- Hunters (before → after): series through logarithms 800 cases, 2 wrong,
  8 hangs, 70 more calls over 1 s → 0, 0, 0; `f(g)` over 7 × 8
  compositions, 3 directions, 2 orders: 58.8 s → 0.3 s; the 0.30
  limits/series hunter (880 cases): unchanged, 0 wrong; undefined
  expressions 8,000 cases, `expand` 628 wrong → 0, canonical form and
  `subs` 253 → 3; `simplify` over identities 2,000 cases, 430 wrong → 0;
  matrix norms against numpy, 4,512 checks, 1,422 wrong → 0.
- Fuzzing: the 2026-09-30 nightly inputs pass (the slow one in 3 ms; 0.7 s
  before in the local build, 10 s on CI); after the series fix
  `fuzz_calculus` ran 10 minutes with a 10-second limit (153,856
  inputs): 0 findings.  On the release code (10-second limit):
  `fuzz_simplify` 15 minutes (81,713 inputs), `fuzz_roundtrip` 10 minutes
  (3,138,202), `fuzz_calculus` 10 minutes (160,348): 0 findings;
  `fuzz_integrate` 15 minutes (60,451): 1 timeout, not new —
  `∫ (√x + |x|)/(x + x⁻² + 1) dx` is refused after 51 s in 0.32.0 too
  (74 s now: the new zero test in canonical products runs inside the
  integrator's by-parts recursion); left for the next release.

## [0.32.0] - 2026-09-28

The nightly fuzz timeout fixed, and no more wrong-looking values.  The
first nightly fuzz run on 0.31.0 found that a series at a branch point
(`asin(x²)` at `x = 1`) took seconds to minutes before giving up; the
branch points of the inverse trigonometric and hyperbolic functions now
have closed-form rules taken from SymPy, refusals are immediate, and
one-sided expansions there are Puiseux series as in SymPy.  A new hunter
ran fourteen rewrite routes against each other: `simplify` no longer
turns an expression that is undefined everywhere into `0`, and evalf no
longer prints a nonzero number too small for its exponent range as `0`.
Complex QR follows SymPy's Hermitian convention, eigenvalues of matrices
with algebraic entries are found by Cardano's formulas, symbolic QR is
hundreds of times faster, and integrals over the roots of `xⁿ + a` are
compact.

### Breaking (behaviour; no signature changed)

- **`qr` and `gram_schmidt` use the Hermitian inner product** for any
  matrix not provably real, as SymPy's `QRdecomposition`/`GramSchmidt`:
  `Q` is unitary and `R` has a real positive diagonal.  `[1, i]ᵀ` gives
  `Q = [√2/2, √2·i/2]`, `R = [√2]` (it was refused as "linearly
  dependent": `1 + i² = 0`).  A symbol without a real assumption may be
  complex, so its QR carries `conjugate(x)` (`x/√(x·conj(x) + 1)`).
  `solve_least_squares` and `singular_values` use `Aᴴ` for complex `A`
  (`singular_values([[i, 0], [0, 2]])` was `[i, 2]`, now `[2, 1]`).  Real
  matrices are unchanged.
- **`eval_decimal` refuses a nonzero value below the exponent range**
  (`Unevaluable`: "the value is not 0 but underflows the
  arbitrary-precision exponent range") instead of printing `0`:
  `erfc(10⁵)` (≈ 5.2·10^−4342944825), `exp(−10¹⁰)`,
  `2·besselk(0, 10¹⁰)`.  A true zero still prints `0`
  (`erfc(10⁵) − erfc(10⁵)`); `eval_f64` still returns `0.0`, the correctly
  rounded value.
- **An expression whose denominator vanishes identically is undefined in
  every rewrite**: `simplify((x(x+1) − x² − x)/(−x/(x+1) + x(−x/(x+1) +
  1)))` is `nan` (it was `0`: the `expand` strategy multiplied the
  numerator out to 0 before looking at the denominator); `together` sees a
  denominator that is 0 only once multiplied out (`(x(x+1) − x² − x)/(x(x+2)
  − x² − 2x)` was returned unchanged, now `nan`); `trigsimp`, `fu`,
  `powsimp` and `ratsimp` agree (`nan` for 0/0, `zoo` for P/0, and 0 for
  a zero that is absorbed, as SymPy's `simplify`).  SymPy's own `cancel`
  and `ratsimp` answer `0` here; symplex follows `together`.

### Added

- **Eigenvalues and eigenvectors of matrices with algebraic entries**:
  square-free factors over ℚ(√p…, i), split by their norms, then the
  quadratic formula or Cardano's formulas (SymPy's `roots_cubic`).  3×3
  matrices over ℚ(√2, √3, i) were refused unless the characteristic
  polynomial was `λ³ − c`; a hunter over 3,000 such matrices: 1,341
  refused → 0, eigenvalues within 1.1·10⁻¹⁴ of numpy's.
- **One-sided series at a branch point are Puiseux series**, as in SymPy:
  `series_dir(asin(x²), x, 1, 4, Right)` is `π/2 − 2i·√(x − 1) −
  i(x − 1)^(3/2)/6 + 13i(x − 1)^(5/2)/80 − 37i(x − 1)^(7/2)/448`, from the
  left `π/2 − 2√(1 − x) + …`; `√(x² − 1)`, `acosh(x²)` at 1 likewise (in
  powers of `√` or `∛` of the distance to the point).  Before, every
  such expansion was refused.

### Fixed

- **Series at the branch points of `asin`, `acos`, `atan`, `asinh`,
  `acosh`, `atanh` took seconds to minutes before refusing** (found by
  the nightly `fuzz_calculus`: `series(asin(x²), x, 1, 4)` 6.5 s, over
  30 s on CI; `asin(x³)` 42 s): the differentiation fallback asked the
  limit engine for the limits of ever larger derivatives, once more for
  each pole-retry multiplier.  The branch points now have closed-form
  rules (SymPy's `asin._eval_nseries` substitution `1 − u = t²`, in the
  form `asin u = π/2 − √(2(1 − u))·₂F₁(½, ½; 3/2; (1 − u)/2)`; `atanh`
  through its logarithms), so a refusal is immediate (2 ms), and an
  argument that meets the point to even order expands two-sided
  (`asin(1 − x⁴) = π/2 − √2·x² − √2·x⁶/12 + …`, refused before).  A
  branch point written as another constant is recognised
  (`asin(asin x)` at `x = sin 1`: 6 s → 0.03 s).
- **Symbolic QR took 53 s** (debug; a 307 KB `Q`) on a 4×4 matrix over
  ℚ(√2, √3, i)(a): fraction-free exact Gram–Schmidt with Gram
  determinants (de Weger 1987) takes 0.14 s (17 KB).  A QR hunter: 64
  wrong (not unitary, or `R`'s diagonal not real positive) and 4 hangs in
  100 cases → 0 in 1,703.
- **Integrals over the roots of `xⁿ + a` were bloated**: `∫ x⁶/(x⁸ + 1)`
  printed 18 KB (powers of `cos(π/8)`, `sin(π/8)` never reduced); the
  coefficients are now exact in ℚ(ζ_N)[ρ], about 400 characters.
  Over `xᵏ/(xⁿ + 1)`, `k < n ≤ 12`: 38,032 → 12,712 characters in all;
  `∫ 1/(x⁶ + 1)`, `∫ x⁴/(x⁶ + 1)`, `∫ x/(x¹² + 1)`, `∫ x⁹/(x¹² + 1)` were
  unevaluated.  Rubi: 14,336 → 14,360 verified, 0 wrong.
- **Rewrites that changed the value** (a hunter running 14 rewrite routes
  against each other and against evalf at real and complex points: 71
  wrong results in 1,500 cases → 12, all in `expand`): `rationalize_denom`
  used a conjugate that makes the denominator 0 (`1/(√(x²) − x)` became
  `zoo`; it is `1/4` at `x = −2`); `simplify` of an expression with an
  absorbed zero denominator was `nan` (`zoo` spread over a sum); a
  denominator `sin² + cos² − 1` gave `zoo` for `0/0`.

### Measured

- `tests/v31/`: 4 files, 28 tests.  nextest 13,514 tests (14 skipped),
  doctests 1,311.
- Rubi harness: 14,360 verified, 68 real_verified, 0 wrong, 0 undecided
  (0.31: 14,336).  Self-test: 55,475 verified, 0 wrong, 742 undecided
  (unchanged).  `--negative-params`: 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
- `cargo semver-checks` against 0.31.0: no semver update required.
- Hunters (before → after): rewrite routes 71 wrong of 1,500 → 12 (all in
  `expand`, see the hand-off); underflow/overflow 788 wrong of 1,000 → 0;
  QR 64 wrong and 4 hangs of 100 → 0 of 1,703; eigenvalues of algebraic
  3×3 matrices 1,341 refused of 3,000 → 0.
- Fuzzing: the nightly `fuzz_calculus` input runs in 2 ms (6.5 s before);
  on the release code `fuzz_calculus` ran 10 minutes with a 10-second
  limit (156,333 inputs) and `fuzz_integrate` 15 minutes (58,934 inputs):
  0 crashes, 0 timeouts, 0 out-of-memory.  The other targets are left to
  the nightly run.

## [0.31.0] - 2026-09-27

Integration over ℂ and with parameters.  The integrator now treats a
parameter as what its assumptions say, so an unassumed one may be
complex: `ln|u|` only where `u` is provably real, the principal `ln u`
otherwise, and a self-check at complex parameter values rejects
real-only forms (a hunter at complex parameters found 500 wrong
antiderivatives in 6,300 cases before; 0 now).  Rational functions with
parameters integrate over ℚ(parameters), integrands that integrated in
one form now integrate in every equivalent form, `∫ f(ln x)` works, and
the integrator takes less than half its former time.  On the Rubi suite
the verified antiderivatives went from 6,133 to 14,336, with 0 wrong.

New differential hunters covered systems, sets, sums, transforms of
piecewise functions, linear algebra with symbolic and algebraic entries,
integrand normal forms and evalf's refusals; each class they found is
fixed and pinned in `tests/v30/`.  Linear algebra decides its pivots
exactly over ℚ(radicals, i)(parameters); `solve` works over ℂ and
rejects any candidate with a certified nonzero residual; polynomial
systems keep every exact solution; `polylog` evaluates over ℂ.

### Breaking (behaviour; no signature changed)

- **In integration the variable is real; a parameter is what its
  assumptions say.**  `ln|u|` is written only where `u` is real for every
  real `x` under the declared assumptions of every symbol; otherwise the
  principal `ln u`, an antiderivative for complex parameters too.
  `∫ dx/(a·x + 1)` is `ln(a·x + 1)/a`, as in SymPy, Mathematica and
  Maple (it was `ln|a·x + 1|/a`, whose derivative is not `1/(a·x + 1)`
  for a non-real `a`); numeric coefficients keep `ln|x − 2|`, and a
  declared-real `a` keeps `ln|x + a|`.  `∫√((x + a)²)` is no longer
  rewritten to `∫|x + a|` for an unassumed `a`.  A hunter at complex
  parameter values found 500 wrong antiderivatives in 6,300 cases; 0 now.
- **The integrator's self-check samples parameters at complex values
  too** (a second round, for parameters not declared real, at points
  where the integrand is real for real parameters: both sides are
  analytic in the parameters there, so a real-parameter form such as
  `ln|a·x + 1|`, `|a|` or `sign(a)` is rejected), and samples declared
  parameters at values that satisfy their declaration (they made a
  candidate untestable).
- **`integrate_definite` refuses a Newton–Leibniz difference across a
  branch cut of the antiderivative, and a pole whose position on the
  path depends on a complex parameter**: `∫₀¹ atan(x + a) dx` stays
  unevaluated for an unassumed `a` (it was `2.3128i` at `a = −1/2 +
  3i/2`, truly `0.0096 + 0.7420i`), as do `∫₀¹ dx/(x² + 2ax + a² + 1)`
  (it was `atan(a + 1) − atan(a)`, `2.5536` against `−0.5880`) and
  `∫₀¹ dx/(x + a − i)` (finite for every `a`, though the pole is on the
  path at `a = −1/2 + i`); a declared-real `a` gets the closed forms.
- **`d ln|g|/dx = g′/g`, `d|g|/dx = sign(g)·g′` and `d sign(g)/dx = 0`
  need a `g` real under the declared assumptions**: an undeclared
  parameter counted as real, so `d ln|a·x + 1|/dx` was `a/(a·x + 1)`
  (`(1 + i)/2` at `a = i`, `x = 1`; truly `1/2`).
- **`solve` applies range restrictions only to real arguments**:
  `exp(i·x) = −1` is `π`, `cos(i·x) = 2` is `±acosh 2`, `exp(√x) = −1` is
  `−π²`, `sin(√x) = 2` is `asin(2)²` (all were "no solution");
  `|f| = c` with a non-real `f` is refused (it returned `±2i` for
  `|i·x| = 2`).  `solve_general` returns the families of complex
  exponentials: `(−1)ˣ = 1` is `2n` (it was `0`), `exp(i·x) = 1` is
  `2πn`, `2^(i·x) = 1` is `2πn/ln 2`, and a family none of whose sampled
  members solves the equation is dropped.
- **A candidate root with a certified nonzero residual is rejected**
  (`√x = −10⁻¹²` returned `10⁻²⁴`, `asin x = π/2 + 10⁻¹¹` a spurious
  root); `solve(exp(−40))` has no solution (it was an identity).
- **Products through a zero factor are rising factorials**:
  `∏_{k=0}^{n}(k − 2)` was `0` for every `n` (it is `−2` at `n = 0`).
- **Fourier transforms** collect impulses into one term and drop those
  whose coefficients cancel (windows cut from periodic functions no
  longer carry `(sin²1 + cos²1 − 1)·δ` terms).
- **Forms of results.**  With unassumed parameters, `∫ dx/(x² + a)` and
  `∫ dx/(x² + a²)` are principal logarithms (SymPy's form; `atan` needs
  a quadratic provably real, e.g. a declared-positive `a`); a parametric
  irreducible factor of degree ≥ 3 gives a `RootSum`; polynomial
  products in antiderivatives are multiplied out.  `linsolve` with
  algebraic numbers returns reduced forms whose denominators may contain
  radicals; eigenvectors of rational matrices with irrational eigenvalues
  are polynomials in the eigenvalue; eigenvalues of a block-triangular
  matrix come block by block; `lu` may choose another row order when it
  swaps past a hidden zero; `rref` writes hidden zeros as `0`;
  `matrix_exp_t` expands products and collects exponents.

### Added

- **`polylog(s, z)` of a real order at non-real `z` and real `|z| > 1`**
  (every order, integers included): the defining series, the expansion
  in `ln z` (DLMF 25.12.12) and the inversion formula with the Hurwitz
  zeta function (DLMF 25.12.13), every truncation bounded; on the cut
  `z > 1` the limit from below, as SymPy and mpmath.
  `polylog(3/2, −3/16 − 5/18·i)`, `polylog(2, 3)`, `polylog(1/3, −5)` were
  "not yet supported".  A hunter over 6,000 cases at 16/30/60 digits
  against mpmath: 0 wrong; 6,699 refusals where mpmath is stable → 0.
  Complex orders are still refused.  Rubi self-test: 55,120 → 55,475
  verified (undecided 1,097 → 742), 0 wrong.
- **`asec`, `acsc`, `acoth`, `asech`, `acsch`** (and `arc…`) parse, to
  SymPy's principal definitions (`asec(x) = acos(1/x)`, …).
- **`∫ f(ln x)`**: `∫ sin(ln x) dx = x·sin(ln x)/2 − x·cos(ln x)/2`, also
  `x^m·trig(a + b·ln(c·xⁿ))^p`, `sinh(ln x)`, `sin(ln(a + b·x))`.
- **Rational functions with parameters integrate over ℚ(p₁, …)**:
  Hermite reduction and the logarithmic part run over the parameters'
  field (`src/calculus/risch/param_rational.rs`).  Principal logarithms
  with monic arguments, `atan` only where the quadratic is provably real,
  generic answers as SymPy's `ratint`, degenerate cases as `Piecewise`
  branches.  `∫ dx/((x + a)(x + b))`, `∫ dx/(x² + a·x + b)`,
  `∫ dx/(x·(a + b·x))`, `∫ dx/(x² + a)²` and `∫ x·(1 + a²x²)·atan(a·x)`
  were unevaluated; `∫ dx/(x² − a²)` was `atan(x/√(−a²))/√(−a²)`.  A
  hunter over 2,800 cases: 1,077 that SymPy closes were unevaluated, 1
  now; 0 wrong at real and complex parameter values.  **Rubi: 6,168 →
  9,085 verified**, 0 wrong (all 2,917 moves from unevaluated).
- **Exact linear algebra over `ℚ(√2, √3, …, i)(params)`**: the pivots of
  `linsolve`, `rref`, `rank`, `nullspace`, `lu` and `inv` are decided by
  an exact zero test for rational functions with radicals and `i`, and
  systems with square roots are solved fraction-free (a 4×4 system in
  `√2, a, b`: 22 s → 30 ms).
- **`solve`**: rational equations, exponentials of one rate or base,
  `sin`/`cos` of one angle (half-angle substitution, keeping `x = π`),
  sums of logarithms: `sin x + cos x = 1` → `[0, π/2]`,
  `2^(2x) − 5·2^x + 6 = 0` → `[1, ln 3/ln 2]`, `ln x + ln(x + 1) = ln 6` →
  `[2]` (all refused), and `sin 2x − sin x = 0` includes `π` (SymPy
  misses it).
- **`Piecewise` inputs in every transform**: Laplace (with `H(c − t)` and
  `|t − c| < r` conditions; the inverse handles `e^{−as+b}` delays and
  `(1 − e^{−s})²/s²`), Fourier of compactly supported functions, Z of
  piecewise sequences, of `aⁿ·H(n − k)` and inverse of finite windows,
  Mellin with steps at any threshold, compact support and polynomial
  times step.  Values checked against mpmath quadrature (1,197 points).
- **`Σ 1/(k + β)ᵐ` with symbolic limits** by polygamma
  (`Σ_{k=1}^{n} 1/k² = π²/6 − ψ′(n + 1)`).

### Fixed

- **The integrator spends less than half its former time** (Rubi harness
  72,121 integrands: 510 → 231 CPU s): parameters that occur only in a
  numerator stay in the rational integrator's coefficient field (up to
  eight): `∫ x²(d + e·x² + f·x⁴ + g·x⁶)/(a + b·x² + c·x⁴)² dx` takes
  0.03 s and is one `RootSum` (1 s and 56 KB piece by piece); the
  self-check sums numeric `RootSum`s exactly and skips its
  complex-parameter round for candidates analytic in the parameters;
  u-substitution calls `trigsimp` only on quotients that could be
  constant; degenerate cases skip values an enclosing case rules out.
  `∫ sinh x·tanh 4x dx` is about 400 characters (it was 140 KB of
  `cos(π/8)` products: a closed form over 2,000 nodes gives way to its
  `RootSum`).  **Rubi: 14,117 → 14,336 verified**, 0 wrong.
- **Matrix pivots at algebraic numbers outside ℚ(radicals, i)** reach the
  certified test and the minimal polynomial: `rank` of
  `[[∛(−2) − ∛2·(1/2 + √3·i/2), 0], [0, 1]]` was 2.  `together` of `0/0`
  is `nan` (it was `zoo`).
- **An integrand that integrated in one form stayed unevaluated in an
  equivalent one** (a normal-form hunter: 1,349 form gaps and 137 base
  gaps in 2,000 cases → 0, 0 wrong at real and complex parameters):
  exponentials with an irrational rate written as a sum
  (`∫ e^{−t√37/2 − t/2}`), a sum times an exponential
  (`∫ (sin t + cos t)·eᵗ = eᵗ·sin t`), products of exponentials
  (`∫ eˣ⁻²·e⁻ˣ = x·e⁻²`), `exp(x)^c`, trigonometric powers of a linear
  argument (`∫ cos(2x)²`), a trigonometric power times an exponential,
  fractions with a common factor (`(x² cos x + cos x)/(x² + 1)`),
  parametric denominators with a hidden factorisation
  (`∫ (x² + 1)/(x³ + a·x)`, `x/(x² + 2ax + a²)`); `∫ 1/(x³ + a)` is a
  `RootSum`, as in SymPy.  **Rubi: 9,085 → 14,117 verified**, 0 wrong
  (the harness's wall time rose from about 18 s to 33 s, almost all of it
  spent on the 5,032 new answers).
- **evalf refused values it can certify** (the self-consistency hunter,
  extended: refusals where a 60-digit value exists fell from 368 to 13
  per 20,000 expressions; 0 wrong digits): a quotient of two differences
  that are both 0 at the working precision
  (`(e^ε − 1)/(e^{2ε} − 1)`, `ε = 10⁻⁴⁵`) was `NaN` and refused at once,
  and a function whose argument cancelled (`erfc⁻¹(sin(1 + 10⁻¹⁵⁰) −
  sin 1)`) or rounded onto a singular point (`polylog(1/3, 1 − 10⁻⁴⁰)`)
  stopped at the cap; both are now pursued like a root that is zero to
  the working precision, within the same 1,024-bit search.
  Sub-expressions of rationals and `i` take their exact value, so
  `√(8/(1 + i) + 4i − 5)` is `i` (refused at every precision).
  `loggamma(−6/17 + 10⁸i)` had no bound and `binomial(10⁵⁰, 2)` was
  `NaN`.
- **A value beyond the exponent range is reported as such**: `Γ(10²⁰/3)`,
  `exp(10¹⁶)` and `Γ(10⁸ + 1)/Γ(10⁸)/10⁸` say "overflows the
  arbitrary-precision exponent range" (they said `PrecisionExhausted`);
  `ζ(s)` at an `s` whose parity is unknown at the working precision is
  refused at once (`zeta(erfi(−1000))` ran for minutes; found by
  `fuzz_evalf`).
- **`minimal_polynomial` of a root of a negative or non-real number** is
  the factor of `m(xⁿ)` that vanishes at the principal root (it was
  `None`): `√(−4i − 3)` → `x² − 2x + 5`, `(−8)^(1/3)` → `x² − 2x + 4`, so
  zero tests decide `(−2)^(1/3) − 2^(1/3)·(1/2 + √3·i/2) = 0`.
- **`ratsimp` of an identically vanishing denominator** gives `zoo`
  (`nan` for `0/0`), as `together` does; it returned its input.
- **Products of real factors of non-strict sign**: `4a² ≥ 0`,
  `a²b² ≥ 0` and `4a² + b² + 1 > 0` for real `a`, `b` (only strict signs
  counted), so `oo·(4a² + b² + 1)` is `oo`.
- **Wrong linear algebra with algebraic entries** (found by a hunter over
  symbolic and algebraic matrices: 178 wrong answers in 1,650 cases, 0
  now): the pivot zero test understood only rationals and symbols, so
  `linsolve` of a consistent 4×3 system with `√2` and a symbol said
  "Inconsistent", `rank([[√2 − 3, −2], [3√3 − √6, 2√3]])` was 2, `inv`
  divided by a hidden zero determinant and `lu` pivoted on a hidden zero;
  complex 2×2 matrices had no eigenvectors (block-triangular matrices are
  now split first, `diag(1, 2i)` → `{1, 2i}`, as in SymPy); QR gave
  `Q·R = −A` in a column whose squared norm is negative.  Eigenvectors of
  rational matrices are polynomials in the eigenvalue (`c₀ + c₁λ + …`),
  so the one for `λ ≈ −10⁻⁴⁰` evaluates (`PrecisionExhausted`).
- **`together`, `as_numer_denom` and `integrate` panicked** on a
  denominator that vanishes identically
  (`1/(x·(−x/(x + 1) + x·(−x/(x + 1) + 1)))`): `together` gives `zoo`
  (as SymPy's `cancel`), `cancel` returns its input.
- **`harmonic(n)` is `zoo` at negative integers** (it stayed unevaluated).
- **The degenerate-parameter wrapper no longer nests implied
  conditions** (`∫ dx/((x + a)(x + b)(x + c))`: 3 `Piecewise` levels, was
  6).
- **Polynomial systems keep every exact solution**: a candidate whose
  residual is exactly zero made evalf refuse (`PrecisionExhausted`), and
  the check dropped it: `(y³ − 3)² = 0` with `x` linear in `y`, in shifted
  variables, had 1 solution instead of 3.  Candidates are decided by
  certified evalf with the deep zero search (a certified digit is
  nonzero; zero after 1,024 extra bits is zero), falling back to the
  minimal polynomial, instead of the tolerances `10⁻¹⁰` and
  `10⁻⁸·(1 + max|v|)^deg`.  `solve_polynomial_system` finds rational
  roots by factoring over ℤ (a constant term beyond `i64` was read as 0,
  so `y² − 2⁷¹` had the root 0).
- **Inequalities exclude points outside the domain**:
  `(x + 2)/(ln x + 2) ≥ 0` contained `x = −2` (15 of 3,000 hunter
  cases).
- **Integration with a symbolic coefficient**: routes that continue from
  an intermediate antiderivative (by parts) see it in the form the stage
  returns (`ln(a²x² + 1)`, not `ln|a²x² + 1|`); Rubi verifies 35 more
  antiderivatives.  Degenerate-parameter handling no longer solves for
  parameter values that depend on the variable (a panic, and `Piecewise`
  conditions in `x`).
- **`discriminant_symbolic`** by the subresultant PRS: `res(f, f′)/lc(f)`
  with one exact division in `ℚ[params]` (the Berkowitz determinant over
  `Ex` returned `None` for a dense degree-8 polynomial in three
  parameters and took 1.2 s at degree 6; now 3.7 s and 0.2 s, release).
  `MultiPoly` arithmetic on integer coefficients skips `num_rational`'s
  gcd reduction (a binary gcd of an `n`-bit number and 1 costs `O(n²)`).

### Measured

- `tests/v30/`: 10 files, 87 tests.  nextest 13,486 tests (14 skipped),
  doctests 1,311.
- Rubi harness: 14,336 verified, 68 real_verified, 0 wrong, 0 undecided
  (0.30: 6,133 verified, 72 real_verified); wall time 20 s with 12 jobs
  (0.30: about 18 s).  Self-test: 55,475 verified, 0 wrong, 742 undecided
  (0.30: 55,120 and 1,097).  `--negative-params`: 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
- `cargo semver-checks` against 0.30.0: no semver update required.
- Hunters (before → after the fixes): integration at complex parameter
  values 500 wrong of 6,300 → 0; parametric rational functions 1,077
  unevaluated that SymPy closes of 2,800 → 1; integrand normal forms
  1,349 form gaps of 2,000 → 0; linear algebra 178 wrong of 1,650 → 0;
  systems, sets, sums and transforms 9 wrong-answer classes → 0; evalf
  self-consistency 368 refusals where a value exists per 20,000 → 13, 0
  wrong digits; `polylog` 6,699 refusals where mpmath is stable of 18,000
  evaluations → 0, 0 wrong.
- Fuzzing: on the release code `fuzz_integrate` ran 15 minutes (131,076
  inputs) and the other eleven targets 3 minutes each in fork mode (up
  to 19 million inputs for `fuzz_numdist`): 0 crashes, 0 timeouts, 0
  out-of-memory.  Campaigns on two earlier 0.31 commits found one timeout
  (`ζ` at a huge negative argument), fixed.

## [0.30.0] - 2026-09-27

The differential-hunt release.  In-house oracles ran over hundreds of
thousands of random cases: `evalf` against itself (the digits it
certifies at 16 and 30 digits must agree with its 60-digit value), the
calculus routines against numerical ones (quadrature, sequences, Taylor
coefficients, partial sums, substitution, finite differences), exact
algebra against exact identities, display against parse, compiled code
against evalf, number theory against SymPy, transforms and recurrences
against numerics, rewrites at complex points, limits against
high-precision sequences.  They found over a hundred root causes; each is
fixed and pinned in `tests/v29/` against its oracle, and three of the
hunters became nightly fuzz targets (`fuzz_evalf`, `fuzz_calculus`,
`fuzz_roundtrip`).

One principle decides the branch questions: symplex is a CAS over ℂ
with principal branches and SymPy as its reference, and a derived route
(compiled and emitted code, series) either agrees with that meaning or
refuses.  So singular constants fold
when they are built, `x·∞` keeps its direction, `loggamma` is the
analytic continuation, compiled code has no real-root exception, and
`series` is the real asymptotic expansion.  New: Lambert W on every
branch, every family of an ODE's general solution, one-sided series, and
expansions of special functions at their singular points.

### Breaking

- **`ode::OdeResult` has a new public field `branches`** (the other
  families of the general solution, see `Ex::solve_ode_all` below); code
  that builds an `OdeResult` literal must add `branches: Vec::new()`.

### Breaking (behaviour; no signature changed)

- **Compiled and emitted code have a single rule: evalf's value, or
  `NaN` where that value is not real.**  The last exception is gone:
  `x^(p/q)` with an odd `q` is `NaN` for `x < 0` in `compile()` and in the
  Rust, C, Python, NumPy and Julia back ends (it was the real root, while
  evalf's principal value is complex: Cardano formulas from `solve`
  compiled to a different root of the cubic), and a constant such as
  `(−8)^(1/3)` is refused as non-real.  The real root is explicit:
  `Ex::real_root(n)` (`sign(x)·|x|^(1/n)`), which compiles to `−2` at `−8`.
- **`loggamma` is the analytic continuation of `ln Γ` from `x > 0`**
  (SymPy's, mpmath's and Mathematica's `LogGamma`): on the negative axis
  it is the limit from above the cut, `ln|Γ(x)| − iπ⌈−x⌉`
  (`loggamma(−5/2) = −0.05624… − 9.42478…i`; it was the real `ln|Γ|`,
  which is neither side's limit).  Compiled and emitted `loggamma` is
  `lgamma` for `x > 0` and `NaN` for `x < 0`; `eval_f64` refuses it
  there.  The real `ln|Γ(x)|` is `ln(abs(gamma(x)))`, which compiles to
  the overflow-safe `lgamma` (`x = 200` gave `inf`).
- **`series` is the real asymptotic expansion** as `x → x₀` through real
  values, two-sided unless a direction is given — the sense of `limit`,
  not a Laurent series (the contract is now documented).  A two-sided
  expansion approaching a branch cut from off the real axis is refused
  (`ln(−1 + ix)` gave `iπ − ix` on both sides, wrong for `x < 0`);
  Laurent and formal power series refuse essential singularities
  (`exp(−1/x²)` had the "Laurent series" `0`; its formal-series
  coefficients are now `NaN`).
- **Limits at `∞` of functions of unknown growth are refused** instead
  of answered: `Chi(x)·x·e⁻ˣ`, `Shi`, `I₀(x)·√x·e⁻ˣ` and
  `erfi(x)·x·e^{−x²}` were `0` (truly `1/2`, `1/2`, `1/√(2π)`, `1/√π`;
  SymPy 1.14 also answers `0` for `Chi`).
- **Singular and rational constants fold when they are built** (SymPy's
  convention): a function application at an exact argument whose value
  is rational, a rational multiple of `i`, infinite or undefined is
  folded on every construction path, substitution included.  `sin(0)` is
  `0`, `cos(π)` is `−1`, `e^{iπ}` is `−1`, `ln(0)` is `zoo`, `(−3)!` is
  `zoo`, `bessely(0, 0)` is `−oo`, `abs(π)` is `π`.  So substitution gives
  the value, not the limit: `sin(8n)/(8·sin n)` at `n = 0` is `nan` (was
  `1/8`), `ln(0)/ln(0)` is `nan` (was `1`).  Irrational values
  (`sin(π/4)`) are still left for `eval()`.  `0^z` follows SymPy (`0^π =
  0`, `0^i = nan`); `atan2(0, 0)` is `nan`.
- **Directed infinities:** `±∞` times a factor of unknown sign or not
  real stays a product (`x·∞`, `i·∞`; `x·∞` was `∞`, wrong at `x = −1`),
  so substitution decides the direction as in SymPy: `x·∞` at `x = 2`,
  `−1`, `i`, `0` is `∞`, `−∞`, `i·∞`, `nan`; `x·∞ − x·∞` is `nan`; finite
  terms are absorbed.  Functions at the directed infinities fold as in
  SymPy: `asin(∞) = −i·∞`, `acos(∞) = i·∞`, `atan(±i) = ±i·∞`,
  `√(−∞) = i·∞`, `(−∞)^(1/3) = (−1)^(1/3)·∞`, `cos(i·∞) = ∞`,
  `tan(i·∞) = i`, `exp(i·∞) = nan`, `|i·∞| = ∞`.
- **`Ci(0)` and `Chi(0)` are `zoo`** (they were `−∞`): the singularity of
  `ln z`, as SymPy; `Ei(0)` stays `−∞` (real on both sides).
  `besselj(n, 0)` and `besseli(n, 0)` fold to 0 for every integer
  `n ≠ 0` (negative orders included) and to `zoo` for a negative
  non-integer order.
- **`d/dx ln|g| = g′/g`** for a real `g` (was `sign(g)·g′/|g|`):
  `checkodesol` rejected every `ln|x|` solution, and the integrator's
  self-check now verifies 20 more Rubi antiderivatives.
- **`compile()` refuses a non-real constant** (`atanh(9)·x` compiled to
  a function returning `NaN` everywhere), as the code emitters do.
- **A limit with one symbolic parameter** checks the parameter values
  that make a coefficient vanish: `lim_{x→0} x²/(a + x²)` is
  `Piecewise((1, a = 0), (0, True))` (it was `0` even for `a = 0`).
- **Only the error bound certifies digits.**  Two precisions that agree
  no longer count as certified: agreement is no evidence when an input
  rounds the same way at both.  `(1 + 10⁻¹⁵⁰)^(10¹⁵⁰)` printed `1` at 16
  and 30 digits (truly `e`).  Every part of a complex value that is
  printed carries its digits; `eval_f64` refuses a value whose imaginary
  part is not negligible next to its real part (`sqrt(−10⁻⁴⁰)` was
  `0.0`).
- **A value that is zero to the precision cap is pursued 1,024 bits
  further** before it is returned as `0`, and only a ball that contains 0
  with a value that is itself noise becomes `0`; a steady value in a wide
  ball is refused.  `(1/2 − erf(13√2)/2).eval_f64()` was `0.0` (truly
  `2.476e-149`).
- **`is_zero_checked` / `sign_checked`** (the integrator's zero and sign
  tests) decide from certified digits and return `None` rather than
  "zero" for a value that is zero only to the precision reached (an f64
  test called `exp(−40)` zero); `∫ dx/(x² + 2x + 1 + e⁻⁴⁰)` now integrates.
  Its `log_to_real` callers decline on `None` instead of dividing by an
  undecided value.
- **`diff(|f|)` and `diff(sign f)` for a complex-valued `f`** are
  `re(conj(f)·f′)/|f|` (and 0); `sign(f)·f′` only where `f` is provably
  real (an undeclared symbol counts as real).
- **`solve`** returns every root of a power equation (`x⁻² = 3` lost
  `−1/√3`; `(x²)⁻³ = 1/2` lost 5 of 6 roots, complex ones included) and
  substitutes every candidate of a non-polynomial equation back, SymPy
  `checksol`-style: `asin(2x) = π` gave `[0]`, `1/√x = −2` gave `[1/4]`,
  `atan x = 2` gave `[tan 2]`; each is now `NoSolution`.  `√x = x − 2` is
  solved (`[4]`).
- **`limit`** declines at a branch cut approached from the side, and for
  `|u|`/`sign u` rewrites of a non-real `u`, where it returned a wrong
  value; `integrate_definite` with `|·|`/`sign`/Heaviside declines where it
  cannot locate a sign change.
- **Summation over a range through a pole of the term** is `zoo` for a
  concrete range and unevaluated otherwise (SymPy's behaviour):
  `Σ_{k=1}^{n} 1/(3 − k)` was `−H(n−3) + H(−3)`.
- **`parse` builds a chain of factors as one product**: `2*(y+1)*x`
  stays `2*x*(y + 1)` instead of distributing into `(2*y + 2)*x`, so
  displays round-trip.  `parse` reads `Piecewise(v if c, …)` and `H(x)`
  (Heaviside, unless the context has its own `H`).
- **Compiled kernels and emitted code:** `sign` and `heaviside` of `NaN`
  are `NaN` (were `0` and `0.5`), the VM's `min`/`max` propagate `NaN`,
  and `compile()` folds constant subexpressions through the certified
  evaluator (`abs(atanh(9))`, `zeta(3)*x` now compile).
- **`reduce_inequalities` / `solve_for`:** `≠` is `> ∪ <` and `¬` is pushed
  to the relations, so poles stay excluded (`(x+2)/(x−4) ≠ 0` contained
  4); a non-polynomial `≠` without a sign chart is an error.
- **Symbolic `rref`/`rank`/`nullspace`/`columnspace`/`rowspace` and
  `linsolve`** decide rational-function pivots exactly (with a documented
  Schwartz–Zippel fallback beyond 4,000 terms); `ldl` accepts a zero
  pivot over a zero column.
- **`solve` returns both real roots of a Lambert-form equation** when the
  argument lies in `(−1/e, 0)`: `exp(x) − 2x − π = 0` lost `1.9526`
  (SymPy 1.14 misses such roots too, e.g. of `exp(x) − 3x`).  It also
  solves `x·ln x = c`, `ln x + cx + d = 0` and `x^x = c`.
- **Residues at essential singularities are computed** by the residue
  theorem on the Riemann sphere (`Res(z²e^{1/z}, 0) = 1/6`, `Res(e^{1/z}/(z
  − 1), 0) = 1 − e`; SymPy 1.14 gives 0 for the first, and the SymPy
  fixture that encoded it is corrected), and refused when ∞ is essential
  too (they were `0`, then refused).
- **`eval` reduces inverse trigonometric functions of special algebraic
  values**: `asin`, `acos`, `atan`, `atan2` of `±cos(kπ/n)` and
  `±tan(kπ/n)` for `n ∈ {1, 2, 3, 4, 5, 6, 8, 10, 12}`, in any radical form
  (`acos(√(2 + √3)/2) = π/12`), decided by minimal polynomial.
- **Emitted code:** `min`/`max` propagate `NaN` in every back end; a power
  with an even denominator is `NaN` for a negative base in Python, NumPy
  and Julia too (Python returned a complex number); a constant whose
  formula does not evaluate in `f64` is emitted as a literal, and a
  non-real constant (`atanh(9)`) is refused.
- **`infer_dimension`** accepts rational powers (`√(k/m)` is a frequency),
  `abs`/`min`/`max`/`re`/`sign`/Heaviside/Dirac/`atan2`, definite
  integrals, sums and limits.
- **Assumptions:** `r·i` for a real `r` that may be 0 is no longer known
  imaginary (so not known non-zero or non-real); a query after `assume`
  sees the new assumption (cached derived answers were stale); `refine`
  keeps rewrites below `abs`, `sign` and powers.
- **`ctx.apply("lambertw", [x])` is the native `W(x)` node** (it was an
  opaque application the back ends refused).
- **`routh_array`** decides zeros exactly, with a symbolic `ε` and the
  auxiliary-polynomial rule (special-case rows used to hold `1e-9`
  artefacts), drops leading zero coefficients and refuses an all-zero
  input.
- **Residues at essential singularities are refused** (they were `0`).
- **Exact integer sequences and special values stay symbolic beyond the
  digit guard**: `factorial2`, `subfactorial`, `fibonacci`, `lucas`,
  `bernoulli`, `harmonic`, `catalan`, `bell`, `euler_number`,
  `stirling1/2`, `partition_count`, `zeta(−n)`, `beta` of integers, and
  `polygamma(n, p/q)` when its closed form would cancel more than 200 bits.

### Added

- **`Ex::solve_ode_all`**: every family of the general solution of an
  ODE (`y′ = y³` has `(C1 − 2x)^(−1/2)` and `−(C1 − 2x)^(−1/2)`;
  `solve_ode` keeps returning the first).  Separable equations return
  every explicit root (up to eight), Bernoulli equations with an even
  denominator in `1/(1 − n)` the negative branch too, and `solve_ode_ivp`
  fits the initial conditions against each family in turn: `y′ = y³`,
  `y(0) = −1` is `−1/√(1 − 2x)` (it failed to fit).
- **`Ex::series_dir` / `Ex::try_series_dir`**: one-sided expansions at a
  finite point (`exp(−1/x)` from the right is `0 + O(xⁿ)`, from the left
  it has none).  Expansions from the right and at `±∞` may contain
  `ln x` (`Ei(x) = γ + ln x + x + …`).
- **Series of special functions at their singular points**: `Γ`, `ψ` and
  `ψ⁽ᵐ⁾` at their poles (`Γ(x) = 1/x − γ + …`), `ζ` at 1 (leading
  terms), Stirling's series for `ln Γ`, `ψ`, `ψ⁽ᵐ⁾` at `∞`, and `Ei`,
  `Ci`, `Chi`, `li`, `Si`, `Shi`, `K₀`, `Y₀` at 0.  So limits such as
  `Γ(x) − 1/x → −γ`, `ζ(x) − 1/(x − 1) → γ`, `Ei(x) − ln x → γ`,
  `K₀(x) + ln(x/2) → −γ`, `W(x)/x → 1`, `erfc(x)·x·e^{x²} → 1/√π` and
  `Γ(x + 1/2)/(Γ(x)·√x) → 1` evaluate (they were refused).
- **Linear ODEs with symbolic constant coefficients**: `y″ + a·y = 0` is
  `C1·e^{−x√(−a)} + C2·e^{x√(−a)}` (SymPy's form; it was refused); a
  forcing term goes through variation of parameters, and the particular
  solution is returned only if it verifies.
- **evalf of `loggamma` at complex arguments** (the continuation below;
  certified error bounds).
- **`compile()` and every code emitter handle `re` and `im`**, so
  `real_root(x, 3)` of a symbol not known to be real compiles.
- **Lambert W on every branch:** `lambertw(x, k)` / `Ex::lambertw_branch`
  (SymPy's `LambertW(x, k)`; `W(x, 0)` is the existing `W(x)` node, so
  every canonical form is unchanged), with display (`W(x, -1)`), parse,
  LaTeX, MathML, tree, `diff`, a compiled `W₋₁`, and evalf over ℂ for
  every branch (mpmath's algorithm).  `lambertw(x)` of a real `x < −1/e`
  is its complex principal value (it was refused).  `LibFn::LambertW`
  accepts one or two arguments (`arity()` was `Arity::Fixed(1)`; code
  that matches on the arity sees `Arity::Range`).
- evalf evaluates harmonic numbers and rising/falling factorials at
  non-integers, binomial coefficients at the poles of `Γ`
  (`binomial(−7, 2500) = 341942019002818626`), and polygamma of order
  above `10⁴`.

### Fixed

- **evalf printed certified wrong digits** (found by the self-consistency
  hunt: 388 disagreements on the first 19,201 expressions, 0 on the last
  217,000).  Beyond the two policies above:
  - Bessel functions: a half-integer order's terminating Hankel expansion
    was not seen to terminate (`besselj(5/2, 10²⁵)` printed `3.8e10527`,
    truly `1.879e-13`); `I_ν` had no large-argument expansion (garbage or
    hangs); the `K_ν` asymptotic sum stopped at its first growing term
    (`besselk(20, 60)`: `6.14e-27` for `3.748e-26`); `J_ν(x < 0)` with a
    non-integer `ν` was real (it is complex).
  - Fresnel and Airy asymptotic phases lost their integer bits (`airyai`
    of a large negative argument wrong from the 13th digit); `Ei(x < 0)`
    had half its guard bits (`Ei(−196)` wrong from the 24th digit).
  - A special function that underflows to 0 was an exact zero
    (`sign(erfc(10⁵))` was `0`); complex `asin`/`atan`/`asinh`/`atanh` of a
    small argument lost `log₂(1/|z|)` bits; `binomial(10⁻⁷⁰, 6)` was wrong
    from the 8th digit; `tan`'s error ball could reach its pole (a
    `Piecewise` took the wrong branch); `zeta`/`dirichlet_eta` next to
    1 and 0 (`zeta(1 + 10⁻⁴⁵)` was "pole"); `Si`/Fresnel of huge arguments
    hung.
  - Error bounds are base-2 logarithms with a fractional part, combined
    exactly with the known factors: a node no longer adds a bit, so
    `sin(⋯sin(0) + 1⋯) + 1` nested 2,000 deep certifies its 16 digits at
    the first precision.  Special-function sensitivities use the actual
    error ball, not its widest case.
  - `Γ`, `ψ` and `ζ` are 5–300× faster at high precision (`Γ(1/3)` at
    1,200 digits: 20 s → 0.07 s).
- **Calculus** (found by the calculus hunt):
  - Limits and series took a zero constant that doesn't simplify for a
    leading term: `lim x/(asinh(x + 2) − asinh 2)` was `0` (truly `√5`).
  - `eval(sin(−π))` stayed `−sin(π)` (and `lim x/sin(x − π)` at 0⁺ was
    `0`, truly `−1`); Gruntz ranked irrational exponents as 0
    (`lim (x^π + x)/x^π` was `0`), took `exp`/`cosh` of a non-real constant
    as positive, folded `0^g` to 1, and never simplified `exp(k·ln u)`.
  - The series fallback: sign/abs by one-sided limits, unbounded next
    derivatives (`1/ln x` "expanded" to 0), minutes-long expansions bounded.
  - `diff(|sinh x − (−1)^(−1/3)|)` was complex.
  - `integrate_definite` trusted `solve` for the kinks of `|·|`/sign/
    Heaviside: `∫_{−1/2}^{3/2} |asinh x| dx` was `0.8668` (truly `1.1119`),
    `∫_{−1}^{2} x·sign(1/x) dx` was `3/2` (truly `5/2`).
  - Gosper did not cancel the term's polynomial factors:
    `Σ C(k + 1, 3)/5ᵏ` was `zoo` (truly `25/256`).
- **Hangs in `eval`**: `beta(6, 10⁷)`, `beta(10¹², 3)` (a binomial with
  `min(a − 1, b)` factors now), `fibonacci(10⁷)`, `bernoulli(10⁵)` (tangent
  numbers), `harmonic(10⁶)`, `catalan(10⁶)`, `bell(10⁴)`,
  `polygamma(10⁵, 1/2)`; orthogonal polynomials use explicit coefficients
  (DLMF §18.5): `legendre(1000, x)` took over a minute, now 0.2 s.
- **Exact algebra** (found by an algebra hunt with exact oracles, about
  410,000 cases):
  - `Matrix::eigenvects` (and `diagonalize`, `jordan_form`) zero-tested
    pivots in `f64`: a rational matrix with entries between `10⁻³⁰` and
    `10⁻¹¹` got two "eigenvectors" for three eigenvalues and none for the
    fourth.  Elimination on `A − λI` now runs in the eigenvalue's number
    field `ℚ[t]/(g)`.
  - Symbolic `rank([[2t−2, 3t−3], [6, 9], [−6, −9]])` was 2 (truly 1);
    `linsolve` returned `NaN` "unique" solutions, called a consistent
    system inconsistent, and parametrised an inconsistent one.
  - `MultiPoly::gcd` of polynomials in four or more variables was 1 (a
    recursion guard counted the variables left, not those eliminated),
    which also made `solve_system_ex` hang; it now follows SymPy's
    heuristic GCD with a primitive-PRS fallback.
  - `f = 0` for a rational function without roots was an error (now
    empty).
- **`erfcinv` returned certified wrong values**: `erfcinv(941/2³⁴)` was
  `−10573.05` (truly `3.8432`), `erfcinv(10⁻²⁰)` wrong from the 13th digit.
  The inverse error function iteration is bracketed and refuses when it
  does not converge.
- **`(−2)^(−exp(10⁶))` never finished** (a complex power reduced a huge
  angle mod 2π); it is refused as `exp` of such an angle is.
- **Display ⇄ parse round trip** (512 failures in the first 3,000 random
  expressions, 0 in the next 600,000): `(−12/7)!`, `(−oo)^r` and
  `(−16/7)^(−1/2)` print re-parseably.
- **Compiled kernels against `eval_f64`** (127,000 points): `beta` and
  `binomial` at large arguments lost digits to cancellation (`1.3·10⁻⁹`
  at `B(5, 666624)`), large-argument Bessel `J`/`Y` rounded their phase
  (`10⁻¹¹` at `J₂(421888)`), `falling_factorial(0, 950)` was `NaN`, huge
  rational constants were `NaN`.
- **`polynomial_congruence` modulo a prime ≥ 2⁶³** found no roots
  (number theory against SymPy, 13,931 cases).
- **Transforms, recurrences, residues, control** (found by a hunt with
  numerical oracles):
  - `Res(z·e^{1/z}, 0)` and `Res(z²·sin(1/z), 0)` were `0` (truly `1/2`
    and `−1/6`): a numerator that folds to a finite value at the point
    was taken as analytic.
  - `rsolve_linear` ignored initial values when the lowest coefficients
    vanish (`a(n+1) = 3n·3ⁿ, a(0) = 3` gave `a(0) = −1`), and hung or
    returned unevaluable forms for complex, repeated or cubic
    characteristic roots; `rsolve_first_order` returned `3·Γ(n)/Γ(0)`.
  - Inverse Laplace refused `1/(s² + 4)²` and `1/(2s + 1)³`, inverse Z
    refused `1/(z² + 1)`: every proper rational function with rational
    coefficients is now inverted.  Forward Laplace failed its documented
    time-shift rule for every trig/hyperbolic function (`L{sin(3t + 3)}`).
  - Routh–Hurwitz called `s³ + εs² + s + 2ε` (`ε = 10⁻³²`) stable (two
    right-half-plane roots) and `0·s² + s + 2` unstable.
  - `Quaternion::to_euler` at gimbal lock returned the identity.
- **Real-root isolation** returned 2 intervals for 20 roots when the root
  bound was huge (the bisection depth was capped at 256); Sturm chains
  are signed subresultant PRS with a floating-point sign filter (degree
  40, 100-digit coefficients: 2.1 s → 0.1 s).
- **evalf printed `0` for a zero ball wider than the requested digits**:
  `exp(exp(2ix)).rewrite_as_trig()` at `x = 1/3 + 4i` (about `1.00026 +
  0.00021i`) cancels 3,400 bits and came out `0`; the search now goes on
  to the precision limit and refuses if still unresolved.  `exp(ln w)` of
  a hidden constant zero is refused, not `0`.
- **dsolve** (found by an ODE hunt, every solution verified by
  substitution): systems `x′ = Ax` with defective or complex-eigenvalue
  matrices returned a degree-12 Taylor polynomial as the "general
  solution" (now the exact matrix exponential, real modes for complex
  pairs); `y′ = k·y`-type separable equations missed every solution
  `y ≤ 0` (`exp(∫f + C1)` → `C1·exp(∫f)`); reducible equations leaked the
  internal variable `__p` and lost a constant; exact equations dropped
  `C1` from implicit solutions.  Forced Cauchy–Euler equations, linear
  equations with a coefficient on `y′`, homogeneous quotients and more
  integrating factors now solve.
- **Series of Bessel functions at 0:** `Y₀`/`K₀` came back as polynomials
  in `Y₀(0) = −∞`; integer orders of `J`/`I` are exact and `Y`/`K`
  refused.
- **Real-root isolation** runs the Descartes method (Collins–Akritas) on
  the square-free integer polynomial and reproduces the old intervals
  exactly (degree 40 with 30-digit rational coefficients: 66.7 s → 0.13 s
  in a debug build).
- **Rewrites over ℂ** (found by a rewrite hunt at complex points):
  `powdenest` split `√(2^x·3^x)` into `√(2^x)·√(3^x)` (a positive base to
  a non-real power is not non-negative: wrong at `x = −1/100 + 2i`);
  `simplify` flattened `(exp(3/2·ln 256·i))^x` to `256^(3ix/2)` (its
  `pow_pow` rule needs a real inner exponent); `expand_log(ln(−w))` for a
  negative `w` looped forever; `expand` left `(4 − √5)²` unexpanded in a
  distributed power (not idempotent).
- **`infer_dimension` of `x^127·y` panicked** (i8 overflow) in debug
  builds and gave a wrong dimension in release.
- **`poly_compose` is about 80× faster** (degree 25 ∘ 25 with 30-digit
  coefficients: 6.5 s → 0.08 s) and `resultant_symbolic` about 5×
  (subresultant PRS over `ℚ[params]`); outputs unchanged.
- **Canonical products** (found by `fuzz_roundtrip`): the reciprocal of a
  rational beyond the digit guard stayed `q^(−1)` while its display
  parsed as the rational `1/q`; factors that combined to an infinity
  (`sqrt(−oo)·sqrt(−oo) = −oo`) stayed ordinary factors of the product
  (`x·sin(f(x))·(−oo)`, whose display parsed as `zoo`).
- **`erfinv` of a tiny argument and `erfinv(erf(−9))` at 60 digits**
  failed to converge (found by the new `fuzz_evalf` in its first 10
  minutes).
- **Wrong limits at `∞`** (found by a limit hunt against high-precision
  sequences): functions of exponential growth were treated like powers
  of `x`, so `Ei(kx)·kx·e^{−kx}`, `Γ(x)/eˣ` and Stirling's ratio were `0`
  (truly `1`, `∞`, `1`) and `x·(Ei(x)·x·e⁻ˣ − 1)` was `−∞` (truly `1`).
  Gruntz now rewrites `erf`, `erfc`, `Ei`, `li` and `Γ` with their
  exponential factor explicit (as SymPy does) and refuses a function
  whose growth it does not know.  `exp(x − e⁻ˣ) − eˣ` depended on
  hash-map order (now `−1`); `Γ(x + 1)/(x·Γ(x))` and `x!/xˣ` looped.
- **`(sin x/x)^(1/x²)` at 0** is `e^(−1/6)` (Gruntz split the power into
  two exponentials of one class and ran out of depth).
- **`check_ode_solution` false negatives**: the Bernoulli solution
  `1/√((C1 + e^{−2x})·e^{2x})` of `y′ + y = y³` and the variation-of-
  parameters solution of `y″ + y = tan x` were rejected (radical bases
  not combined; `sin² + cos² = 1` over a common denominator).  Every
  route is a chain of identities, so `true` remains a proof.
- **Compiled code** (found by the compile-versus-evalf hunter, 180,000
  points): `harmonic` at tiny arguments was off by up to 100 %,
  `rising_factorial`/`falling_factorial` overflowed at large ones; the
  Rust emitter printed a `Piecewise` first in a sum without parentheses
  (the generated code did not compile).
- **evalf:** `polylog` of an order within `10⁻¹²` of an integer took the
  integer order (`polylog(2 + 10⁻²⁰, 999/1000)` wrong from its 20th
  digit) and is up to 4× faster near `±1`; `erfcinv` of a tiny argument
  at 60 digits took 7.5 s (6 ms now: a converged Halley step that
  rounded onto the bracket end started a bisection); `uppergamma(10²⁰/3,
  10²⁰/3)` ran 20 s before failing (it overflows the exponent range and
  says so at once).  One Bernoulli-number implementation instead of two.
- **Display:** `x*oo - oo` (was `x*oo + -oo`).
- **Integrals with a constant factor** (found by a hunt of 116 integrands
  times 7 constants: 37 unevaluated before, 0 after): the integrator
  takes constant factors out first, at the top level and inside every
  stage, so `∫2·sin x/cos x`, `∫−sin x/cos x`, `∫c/cosh x`,
  `∫c·eˣ/(e²ˣ + 1)`, `∫c·x⁵·e^(x³)`, `∫a^(x+1)` and `∫2^(x+1/2)` evaluate
  (a constant times an unevaluated trigonometric-power integral hid it
  from the next stage).  `sinᵐx·cosⁿx` integrates for every pair of
  integer exponents (negative ones included) and `tanᵏx` in products;
  trigonometric powers above 256 stay unevaluated (a huge exponent
  recursed without bound).  Rubi: 75 more antiderivatives verified.
- **Initial-value problems with nonlinear conditions** fit the constants
  equation by equation, the one with the fewest unknowns first, trying
  every root: `y″ + 2y′² = 0`, `y(1/3) = 2/3`, `y′(1/3) = 5/4` solves
  ("could not solve for C2").
- **`rewrite` with the `TopDown` and `Innermost` strategies terminates**
  on rules whose replacement contains a new redex
  (`sin(2·a_) → 2·sin(a_)·cos(a_)` on `sin(18x)` never finished a pass;
  a self-reproducing rule took over 20 s under `Innermost`).
- **`is_polynomial` of the zero polynomial is `true`** (`x − x` and
  `(x + 1)² − (x² + 2x + 1)` were not polynomials).  `Poly::eval` at 1 of
  a polynomial of degree `2³² − 1` no longer tabulates `2³²` powers.
- **`inverse_kinematics_2dof`** solves by the law of cosines: a reachable
  target whose joint angles have irrational sines and cosines returned no
  solution (the Gröbner route found only rational points).
- **`manipulator_equation`** includes the gyroscopic matrix and the
  velocity-free part of the kinetic energy (`T = ½·q̇ᵀMq̇ + b(q)ᵀq̇ +
  T₀(q)`), so `M·q̈ + C·q̇ + G` equals the Euler–Lagrange equations (the
  terms were silently dropped); a kinetic energy not quadratic in the
  velocities is refused.
- **`domains::combinatorics` size guards:** `catalan(2⁶³)` overflowed
  (panic) and `stirling2(u64::MAX, 2)` aborted on allocation; they and
  `stirling1`, `derangements`, `bell` and `partition_count` return `None`
  for a result (or table) beyond 2³² bits, decided on a lower bound of
  its size.
- **Fuzzing:** three new nightly targets — `fuzz_evalf` (evalf
  self-consistency), `fuzz_calculus` (calculus against numerical oracles)
  and `fuzz_roundtrip` (display/parse); the local campaign ran all nine
  existing targets 5 minutes each (0 crashes) and each new one 5 minutes
  (0 crashes after the fixes); a second campaign ran all twelve 4 minutes
  each (0 crashes, 0 timeouts).

### Measured

- `tests/v29/`: 14 files, 195 tests.  nextest 13,387 tests (14 skipped),
  doctests 1,311.
- Rubi harness: 6,133 verified, 72 real_verified, 0 wrong, 0 undecided
  (0.29: 6,038 verified).  Self-test: 55,120 verified, 0 wrong, 1,097
  undecided (unchanged).  `--negative-params`: 0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
- `cargo semver-checks` against 0.29.0: one failure,
  `OdeResult.branches` (listed under Breaking).
- Hunters: evalf self-consistency on about 320,000 expressions (0
  disagreements on the last 217,000); exact algebra about 410,000 cases;
  compiled code against evalf 180,000 points (0 finite values where evalf
  is not real); limits and series 1,021 cases (0 wrong, from 67 wrong at
  0.29).
- Fuzzing: on the release code all twelve targets ran 3 minutes each in
  fork mode, 0 crashes, 0 timeouts, 0 out-of-memory (from 15,000 inputs
  for `fuzz_integrate` to 19 million for `fuzz_numdist`; `fuzz_simplify`
  replayed its 3,821-input corpus and 101 new inputs).  The nightly
  `fuzz_parser` crash of 2026-09-26 replays clean (fixed in 0.29.0).

## [0.29.0] - 2026-09-26

Every known bug of 0.28, resolved, and the statistics audit finished.
The integrator checks each closed form it returns; substitution respects
binders; the evaluator keeps separate real and imaginary error bounds,
decides branch cuts by certified signs, and scales a special function's
error by its sensitivity to each argument, so it no longer prints digits
it does not have.  Every statistics module was differentially tested
against scipy, statsmodels, pingouin, sklearn or mpmath (rounds 2a–4:
regression, survival and Cox, ANOVA, agreement, reliability,
aggregation, estimation, data, information, multivariate, Markov chains,
sequential tests, and the two incomplete gamma/beta engines against each
other); each bug found is pinned in `tests/v28/` against its oracle.

### Breaking

Panics on caller input become `Err` (CONTRIBUTING.md "No Panics
 Rule"): the `ASSERT_ALLOWLIST` of runtime assertions drops from 82
sites in 19 files to 23 in 7.  Migrate each call by adding `?` (or
`.unwrap()` where the input is known to be valid).

- **The `Matrix` and `ExactMatrix` (`QMatrix`, `ZMatrix`) constructors
  return `Result<_, SymplexError>`:** `zeros`, `identity`, `from_fn`,
  `row_vector`, `col_vector` and `diag`.  A zero dimension or an empty
  entry list is `InvalidArgument`, where it panicked.  The `matrix!`
  macro is unchanged for callers (its shape is checked at compile time);
  it now expands to a hidden infallible constructor, so **`symplex-macros`
  is at 0.3.4** and symplex requires it.  The index accessors `get`,
  `get_mut`, `row`, `col` (the bodies of `m[(i, j)]`) still panic out of
  range, like `Vec`, with the new checked twins `try_get_mut`, `try_row`
  and `try_col` beside `try_get`.
- **`ExprTree`:** `RootOf` has a `var: Option<Box<ExprTree>>` field
  (absent from JSON when the polynomial has one symbol, so univariate
  trees serialise as before and old JSON still reads), and there is a new
  `Subs { body, var, point }` variant.  Exhaustive matches need an arm.
- **`IntervalMethod::Jeffreys`** is a new variant (statsmodels'
  `'jeffreys'` proportion interval); exhaustive matches need an arm.
- **`StateSpace`'s fields are private:** `StateSpace::new` is the only
  way to build one, so every model has conformant shapes.  Read the
  matrices with `a()`, `b()`, `c()` and `d()`.
- **These now return `Result<_, SymplexError>`:**
  - `StateSpace::new`, `control::routh_array`;
  - `ntheory::legendre_symbol`, `Context::apply` (empty name),
    `MultiPoly::eval`;
  - `matrix::jacobian`, `matrix::cross`, `matrix::dot`,
    `Matrix::submatrix`, `matrix_decomp::hessian` (also re-exported as
    `vector::hessian`);
  - in `vector`: `CoordinateSystem::scale_factors`, `gradient` /
    `gradient_in`, `divergence` / `divergence_in`, `curl` / `curl_in`,
    `laplacian` / `laplacian_in`, `directional_derivative`,
    `line_integral_scalar`, `line_integral_vector`.
- **`Context::symbol_with`, `Ex::assume` and `Ex::refine_with` return
  `Result`:** an empty name is `InvalidArgument`, and contradictory
  assumptions (positive and negative, say) are
  `SymplexError::ContradictoryAssumptions`.  `refine_with` checks every
  temporary set before applying any.  `sym!` expands with `?`.
- **`multipoly::monomial_mul`** returns `Option`.
- **`MultiPoly::mul_monomial`** (and `reduce` and `s_polynomial` through
  it) no longer wraps exponents in release builds.  It now fails loudly,
  with a documented panic, where it used to give a silently wrong answer;
  `try_mul_monomial` is the checked form.  `div_exact` returns `None` for
  a ring mismatch, and `is_solenoidal` returns `Some(false)` for a bad
  shape; both used to panic.
- The dead `plotting/rk4.rs` is removed.

### Breaking (behaviour; no signature changed)

- **Substituting into the variable of a `Derivative` or an indefinite
  `Integral` evaluates it at a point.**  A new unevaluated node
  `Subs(body, var, point)` (SymPy's `Subs`) carries what cannot be
  evaluated: `f(x).diff(x).subs(x, 0)` is `Subs(Derivative(f(x), x), x,
  0)`, and `Integral(x²y, x).subs(x, 1/3)` is `Subs(Integral(y*x^2, x),
  x, 1/3)`.  A `Derivative` whose operand depends on the variable alone
  is differentiated first where `diff` makes progress (`(x²f(x))′` at 0
  is `0`); a formal `Derivative(y, x)` built for an ODE stays `y′(0)`.  Replacing the variable by a new symbol
  renames it (`Derivative(f(y), y)`).  `Subs` binds its variable
  (`free_symbols` of `f′(0)` is empty), prints and parses as `Subs(…)`,
  renders as `\left. … \right|_{x=0}` in LaTeX, differentiates by the
  chain rule, is resolved by `eval_derivatives`, and counts as
  unevaluated (`has_unevaluated`, `ExprType::Unevaluated`).
- **Partial derivatives of an undefined function in an argument that is
  not a lone symbol are `Subs` forms**, as in SymPy: `f(x²)′` is
  `2*x*Subs(Derivative(f(_xi), _xi), _xi, x^2)` (was
  `2*x*Derivative(f(x^2), x^2)`), and `f(x, x)′` is the sum of the two
  slot derivatives (was `2*Derivative(f(x, x), x)`, twice the total
  derivative).  The same holds for library functions whose parameters
  depend on the variable.  `d/dy` of a `Derivative` or `Integral` that
  does not depend on `y` is `0` (was formal).
- **A `RootOf` records its variable** (`RootOf(poly, var, index)`, as
  `RootSum` does; SymPy's `CRootOf` keeps its generator).  It binds that
  variable only, so a parametric root is a function of its parameters:
  `RootOf(x^5 - a*x + 1, x, 0)` has the free symbol `a`, is unchanged by
  `x ↦ 1/3` (was `RootOf(-1/3*a + 244/243, 0)`), and evaluates once `a`
  is a number.  Display writes the variable only when the polynomial has
  other symbols; `parse("RootOf(p, i)")` is an error when `p` does not
  have exactly one symbol (SymPy refuses a multivariate `CRootOf` too).
  The sort key appends the variable, which can reorder sums of `RootOf`s
  whose keys are truncated (degree ≳ 20).
- **`Ex::try_replace` refuses to make a bound variable a non-symbol**
  (`Sum(k*x^2, x, 0, 3)` with `x → 1/3` was `Sum(1/9*k, 1/3=0..3)`;
  SymPy's `xreplace` raises).  `replace` documents the case.
- **`integrate` checks every closed form it returns.**  The numeric
  self-check now sits at the exit of each stage (rule-based search,
  substitutions, Risch tower, heurisch); a rejected answer falls through
  to the next stage.  Before, by parts, the standard rules,
  u-substitution and heurisch returned answers unchecked: with a hidden
  zero `k = sin²1 + cos²1 − 1`, `∫ x·e^{kx} dx` returned `x·e^{kx}/k −
  e^{kx}/k²`, which is undefined everywhere.
- **`ln|u|` only where `u` is known to be real.**  Realness is decided
  exactly (assumptions, with undeclared parameters taken as real) or
  numerically with certified digits; otherwise the answer uses `ln u`.
  `∫ dx/(x − √(1/2 − √5/2))` and `∫ dx/(a + x√(−a))` returned `ln|…|`,
  whose derivative is the conjugate of the integrand.  `∫ dx/(x + √a)` is
  now `ln(x + √a)`, which is right for either sign of `a`.
- The integrator's dependence test respects binders:
  `RootOf(x⁵ − x + 1, k)` is a constant.  `∫ dx/(x − RootOf(…))` now
  integrates, where it stayed unevaluated.
- **`integrate` accepts a candidate antiderivative only on evidence.**
  The self-check (`antiderivative_rejected`, which was
  `antiderivative_is_wrong`) used to pass a candidate whenever it could not
  evaluate `F′ − f` at any sample point.  Since 0.26 (when `evalf` began
  refusing a quotient by a difference that cancels to 0) that let answers
  with a vanishing denominator through: with a hidden zero `k = sin²1 +
  cos²1 − 1`, `∫ x/(kx + 1) dx` returned `(x − ln|kx+1|/k)/k`.  It now stays
  unevaluated.  The verdicts are:
  - *verified* (accept): `F′ = f` at a point where `F` evaluates;
  - *wrong* (reject);
  - *undecided* (reject, after a second round of points);
  - *untestable* (accept only when `f` itself evaluates nowhere).

  Free parameters are bound to generic values instead of skipping the
  check.  The Rubi harness is unchanged.
- **`RandomVariable::transform`, `probability`, `given`** return
  `InvalidArgument` for an empty name or an expression from another
  context, where they panicked.
- **Definite integrals report only the digits the quadrature
  certifies.**  The error bound of an `f64` Gauss–Kronrod value is its
  error estimate plus the rounding of the integrand values (`16ε·∫|f|`)
  and of the endpoints, no longer "working precision + 16 bits".
  `eval_decimal(16)` of `∫₀¹ xˣ dx` printed `0.7834305107121128` (the
  truth is `0.78343051071213441`); it is now refused, and 10 digits give
  `0.7834305107`.  `eval_f64` / `eval_complex64` of an expression with a
  definite integral need 8 certified digits.
- **An undecidable side of a branch cut is refused, not guessed**
  (`PrecisionExhausted`): `ln(−1 − i·(sin²1 + cos²1 − 1))` was `−iπ`.
  See Fixed.
- **Statistics on data:** `majority_vote` returns an empty `counts`
  for labels too large to count densely (the winner and ties stay
  exact); `posterior_entropy` returns `NaN` for a row containing `NaN`
  or `+∞`; `Mauchly::p_value` is `min(…, 1)`.
- **`Distribution::quantile_f64` of a symbolic continuous family
  without a closed quantile** is `Unevaluable` up front, as documented
  (the search could stop at a point where the tail folds to a number).
- **`cox_ph` judges convergence in log-hazard-ratio units and by the
  gain the Newton step predicts**, so the result no longer depends on the
  covariates' units or offsets.  The ±25 divergence bound is gone, and
  `CoxOpts::tol` measures the step in log hazard ratios.  Some fits that
  errored now succeed, some that "converged" to an infinite estimate now
  error, and the messages changed.
- **`LogitOpts::tol` must be finite and positive**, and the convergence
  test is measured on standardised coefficients: `iterations` and the
  last digits of estimates may differ.
- **`survival_function(d, t)` at a numeric `t` is `Distribution::sf(t)`**
  (printed `½ erfc(…)` rather than `−½ erf(…) + ½`); a symbolic `t`
  uses the family's survival form when it has one.
  `KaplanMeier::quantile` / `quantile_strict` return `None` for `p`
  outside `[0, 1]`.
- **Critical values come from the small tail:** proportion intervals
  (Wald, Wilson, Agresti–Coull), `confidence_interval_mean`, the upper
  end of `credible_interval`, `Ols::conf_int` / the regression intervals
  and `power_t_test_two_sample` invert `α/2` itself instead of the
  rounded `1 − α/2`.  Endpoints change in their last digits, and
  substantially near `c = 1`.  New `IntervalMethod::Jeffreys`
  (statsmodels `'jeffreys'`; the symbolic and exact variants refuse it).
- **`subs` of an undefined function's application goes under binders**
  (`Subs`, `Sum`, `Integral`, `Limit`, …), read as defining the function
  (SymPy's rule for undefined functions):
  `Subs(Derivative(f(x), x), x, 0).subs(f(x), sin(x))` is
  `Subs(Derivative(sin(x), x), x, 0)` (it came back unchanged).  A
  simultaneous rename of a derivative's variable with a function pattern
  now renames: `Derivative(f(x), x).subs_map([x → t, f(x) → g(x)])` is
  `Derivative(g(t), t)`, as doing the two one after the other gives.
- **`evalf` refuses a value whose error ball grows with the precision.**
  At the precision cap a value whose ball contains 0 was returned as 0;
  now the ball must also have shrunk with the precision, as a true zero's
  does.  `tan(π(1/2 − 10⁻³⁰⁰)).eval_f64()` was `0.0` (truly `3.18e299`)
  and is now `PrecisionExhausted`.
- **Special functions of large rational arguments stay symbolic beyond the
  digit guard:** `gamma(p/q)`, `n!`, `gamma(n)`, `loggamma(n)`, `binomial`,
  `rising_factorial` / `falling_factorial` expand exactly only up to
  `max_result_digits`; `evalf` evaluates them beyond it.  Printed forms of
  such huge values change (`gamma(3000 + 1/3)` stays `gamma(9001/3)`).
- **The parser reads `Derivative(f, x)` and the undefined functions the
  context already knows**, so the display of an expression with `f(x)`
  parses back in its own context.  An unknown name in a fresh context is
  still an error (a typo like `sni(x)` does not become a function).
- **`spearman_brown` returns `nan` outside its domain** (it returned
  `zoo` at the pole, `6/5` for `ρ = 3/2`); `try_spearman_brown` returns
  the error, and `split_half` / `standardized_alpha` report the pole.
- **`MultiPoly::degree_in`, `partial_derivative` and `eval_var` accept any
  variable index**: one the polynomial doesn't have gives 0, the zero
  polynomial, or the polynomial unchanged (as SymPy's `degree`).
- **Markov chains and the multivariate normal:** `limiting_distribution`
  is `Some(π)` for any chain with a single aperiodic closed class (it was
  `None` for every reducible chain); `with_labels` rejects duplicate
  labels; `correlation_matrix` rejects a single constant variable; the
  accessors of an unchecked `MultivariateNormal::new` return
  `InvalidArgument` for an asymmetric or indefinite covariance (a density
  of `exp(1/6)/√(−12π²)` before); `pca_f64` refuses `NaN` entries and a
  non-positive trace, and tests symmetry relative to the largest entry.

### Added

- `Distribution::isf_f64(q)`, the upper-tail quantile
  (`scipy.stats.<dist>.isf`), on the same routes as `quantile_f64`: the
  `numdist` kernels' `isf`, closed quantiles at the exact `1 − q`, affine
  maps (either sign), lattices and tables decided exactly on the level
  itself.  `credible_interval` of a table, a die or a geometric law no
  longer errors at `c = 1 − 2⁻⁵³`.
- `DawidSkenePriors::try_symmetric` and `reliability::try_spearman_brown`
  (checked twins).
- `studentized_range_{cdf, sf, quantile}` accept `df = ∞` (as scipy).
- `MultiPoly::{try_var, try_substitute}` and `multipoly::try_s_polynomial`
  (checked twins; `ASSERT_ALLOWLIST` for `poly/multipoly.rs` 10 → 6).
- rubi-harness: when the five sample points decide nothing, up to three
  points where the integrand is real are taken from a fixed log-spaced
  list.  `3.5 #134` (`1/(x√(ln²x − 3))`) is `real_verified`.
- `Matrix::{try_get_mut, try_row, try_col}` and the same on
  `ExactMatrix`.  The parser reads `Subs(body, var, point)` and
  `RootOf(poly, var, index)`.
- `StateSpace::{a, b, c, d}`, `MultiPoly::{try_add, try_sub,
  try_mul_monomial}` and `Ex::try_replace`.  `# Panics` sections are now
  written on `replace` and `s_polynomial`.
- `rubi-harness --negative-params` re-checks every verified parametric
  answer with the parameters negated: 2,558 answers re-checked, 0 wrong.
- rubi-harness: `real_verified` needs at least one agreeing point where
  the integrand is real.  Six vacuous cases are reclassified: five were
  wrong answers (and are now verified, after the `ln|u|` fix), and
  `3.5 #134` is undecided because no sample point lies in its real
  domain.  Rubi: 6,037 verified, 71 real_verified, 0 wrong, 1 undecided.

### Fixed

- **`numdist` quantiles of a tiny shape in the far subnormals.**
  `f::isf(3.274381818895057e-36, 7.972220621509184e-39, 1.37e7)` was
  `0` (whose tail is `1`); it is `2.5032e-319` (mpmath).  The nightly
  `fuzz_numdist` crash.  Below `x = e⁻⁶⁹⁰` the F and gamma iterations
  took the upper tail as `ln1p(−e^{ln P})`, `−∞` once `P = 1 − O(shape)`
  rounds to 1; it is now `ln(−expm1(ln P))` (Mächler 2012), compared to
  its level to `ε`, with `ln(a·B(a, b))` and `ln Γ(1 + k)` to their own
  relative accuracy.  `gamma::isf(7.2e-37, 1e-39, 1)` and
  `chi2::isf(7.2e-37, 2e-39)` were `2.69e-220` and `5.38e-220` (tails
  30 % off the level); they are `1.141e-313` and `2.282e-313`.
- **`Distribution::quantile_f64` near `p = 1` for a density without a
  closed quantile or an `f64` kernel** (mixtures, order statistics,
  transformed and wrapped families).  The generic route solved
  `F_classic(x) = p` to an absolute `2·10⁻¹²`, and the classic CDF rounds
  to 1 next to 1.  At `1 − 2⁻⁵³`, `2·T₃ + 1` gave `524287` (the tail
  there is `6.1e-17`; truly `429906.996`), `3·Gamma(5/2)` gave `255`
  (truly `126.29`), a mixture of exponentials `35.3537` (truly
  `35.3505`).  At `10⁻¹²`, the minimum of five `Exp(1)` gave `0` (truly
  `2.000000000001e-13`).  The smaller tail is now solved against its
  level, relative to it, through the non-cancelling forms, to `4ε` of
  `x`; an increasing affine map carries the inner quantile (2.7 s →
  80 µs for `2·T₃ + 1`, debug build).
- **Branch cuts are decided by certified signs.**  evalf keeps separate
  error bounds on the real and imaginary parts.  The part across a cut
  decides the side: exactly 0 gives the principal value, a nonzero part
  outside its error gives its sign, and a part within its error is
  refined, then refused.  Before, one bound per complex value could not
  tell an exact 0 from a rounding residue.  With `h = e^(10⁻³⁰) − 1 −
  10⁻³⁰ ≈ 5·10⁻⁶¹`:
  - `arg(−1 − i·h)` was `+π` and is `−π`;
  - `sqrt(−4 − i·h)` was `2i` and is `−2i`;
  - `(−8 − i·h)^(1/3)` was `1 + 1.732i` and is `1 − 1.732i`;
  - `asin(2 + i·h)` and `atan(2i − h)` had the wrong sign;
  - `acos(1 + h)` was refused and is `1e-30·i`;
  - `Ci(−h)` was `Unevaluable` and is `−138.27… + iπ`.

  This covers `ln`, `arg`, `atan2`, `sqrt`, non-integer powers, the
  inverse trigonometric and hyperbolic functions, and the special
  functions with cuts.  A sum or product whose non-real terms pair up as
  conjugates is exactly real; `sin(asin u)`-type compositions take `u`'s
  value and bound.
- **`RootOf` / `RootSum` of polynomials with repeated or clustered
  roots** were `PrecisionExhausted`.  The roots come from the squarefree
  factors (with multiplicity), clusters are refined at higher precision,
  and roots with equal real parts are ordered by imaginary part:
  `RootOf((x² − 2)², 1)` is `−√2`, `RootOf((x² + 1)²(x − 3), k)` is `±i`
  or `3`.  A `RootSum` that finds fewer roots than its degree is an error.
- **Polynomially convergent infinite sums of rational terms** (and
  alternating ones) were `Unevaluable`.  They are summed directly up to
  a cut-off, plus an Euler–Maclaurin tail with the classical proven
  remainder: `Σ_{k≥0} 1/(k² + 1)` is `2.0766740474685811741…` (=
  `(1 + π·coth π)/2`).  Hypergeometric terms with an irrational or
  complex ratio constant (`√2ᵏ/k!`, `iᵏ/k!`) are summed too.
- **`eval` decides `c > 0` for a constant of known sign:**
  `Piecewise((1, exp(−4·10⁹) > 0), (0, True))` was `PrecisionExhausted`
  and is `1`.
- **Studentized range and Tukey HSD far tails.**  `studentized_range_sf`
  and `tukey_hsd`'s adjusted p-values were `1 − cdf`, with a quadrature
  good to about `10⁻⁹` absolute.  They are now integrated directly, in a
  non-cancelling form, to about `10⁻¹⁴` relative in either tail:
  `sf(40, 4, 100)` was `4.1e-15` and is `9.8158e-49` (mpmath).
  `studentized_range_quantile` solves on the smaller tail:
  `ppf(1 − 2⁻⁴⁰, 2, 1)` was `66454.6` (truly `9.899e11`), and
  `ppf(1e-300, 2, 5)` was `0`.
- **Mauchly's sphericity p-value** could exceed 1 (`1.0063`).
- **Dawid–Skene, MAP Dawid–Skene and MACE** stay proper distributions
  when finite inputs overflow a sum (starting posteriors `[f64::MAX,
  f64::MAX]` gave priors `[½, 0]` and a log-likelihood of `−∞`,
  "converged").  `posterior_entropy` of `[MAX, MAX]` was 0 bits; it is 1.
- **`item_response_summary`** computes α-if-deleted per item: one
  undefined value blanked every item's.
- **No panics on counts or labels near `usize::MAX`** in
  `majority_vote`, `weighted_vote`, `plurality`, `bradley_terry`,
  `fleiss_kappa`, the Cohen's κ functions, `LabelTable::new`,
  `category_metrics`, `wins_matrix` and `TwoWayData::from_long`
  (`InvalidArgument`, or exact rational arithmetic).
- **Ordered-logit probabilities in the tails:** `predict_proba`,
  `predict` and `fitted_probabilities` were `σ(u) − σ(l)` and `1 − σ(l)`,
  `0` for a true `2.63e-22` and `3·10⁻⁷` off between nearly tied
  thresholds.  Each probability is now `σ(u)·σ(−l)·(−expm1(l − u))`; the
  likelihood, score and information no longer cancel or divide by the
  probability.
- **`logit`, `mnlogit` and `ologit` standard errors lost digits like
  `cond(X)²` while reporting `converged`**: a regressor offset by `10⁶`
  gave a slope se `2.9·10⁻⁶` off (mpmath), a degree-8 polynomial design
  `4·10⁻⁸` off, and offsets of `10⁸` were refused as rank deficient.  The
  fits run on a standardised design and the covariance is computed in
  square-root form (Givens rotations); `logit` shares `mnlogit`'s
  step-halving Newton iteration.  No panic for category labels near
  `usize::MAX` or `polyfit(…, usize::MAX)`; `LogitOpts { tol: ∞ }` no
  longer claims convergence after one step.
- **`cox_ph` reported an infinite estimate as converged:** on separated
  data (`t = [0, 3, 3]`, events `[1, 0, 1]`, `x = [2, 4, 4]`) it returned
  `β = −18.6`, `se = 2.4e7`.  It is now an error naming the covariate.
  Standard errors with a large covariate offset cancelled (`x + 10⁶`:
  `0.3809254` for `0.3809028`; `x + 10⁸` was refused): covariates are
  centred internally.  Risk-set sums are shifted per risk set, so an
  extreme covariate no longer breaks the fit; valid fits on small-scale
  covariates are no longer refused as monotone.  Risk sets,
  `martingale_residuals` and `concordance` are `O(n log n)` (6,000
  subjects: 7.5 s, 3.5 s, 3.6 s → 39 ms, 4 ms, 18 ms, debug build).
- **`survival_function` was `1 − F(t)`:** `S(26)` of `N(0, 1)` was `0`
  (truly `2.476e-149`), and outside the support it extrapolated (`S(−1)
  > 1` for an exponential, `S(3) = −½` for `U(0, 2)`).
  `hazard_function` of `N(0, 1)` was `PrecisionExhausted` from `t = 20`.
- **`p_value_ln` / `p_value_log10`:** the decimal-expansion fallback is
  gone; the evaluator certifies these directly (786 p-values probed down
  to `1e-21718`).
- **Special functions scale their arguments' errors by their
  sensitivity.**  `evalf` bounded a special function by its arguments'
  relative error plus 4 bits, whatever its condition number, so an
  argument rounded to the working precision gave certified wrong digits:
  `betainc_regularized(27/11, 1/26562500, 0, 1 − 3·10⁻³⁰).eval_f64()`
  was `2.5118502017106955e-6` (truly `2.5118502017194425e-6`), `besselj(0,
  x)` next to its zero was wrong from the second digit, and
  `betainc_regularized(1/3, 1/7, 0, 1 − 10⁻⁶⁰)` was exactly `1`.  The bound
  is now `Σ |∂f/∂xᵢ|·err(xᵢ)` over the inexact arguments, from closed-form
  derivative bounds, the change over the error ball at a singular limit,
  or a second evaluation (`evalf/sensitivity.rs`).  Probing the class also
  fixed `digamma` (wrong from digit 46 at `1/3`: a truncated asymptotic
  series), `loggamma(1 + 2⁻¹⁰⁰)` (from digit 13), `gamma`/`polygamma` near
  their poles, parameters within `10⁻¹²` of an integer taken for it
  (`binomial(2 + 10⁻¹³, 3)` was `0`; Bessel orders; polynomial degrees),
  and a panic in `expint` of a huge order.
- **`gamma(3000 + 1/3)`, `3000!`, `loggamma(3000)` hung in `eval()`** (an
  unbounded exact expansion; `factorial(1500)` 5.5 s → 2 ms, debug).
- **`quantile_f64` / `isf_f64` at subnormal levels:** the lattice tie test
  formed `S − q` in `f64`, which underflows (`geometric(1/3)` at `5e-324`
  was one atom low), and the continuous search read subnormal tails with
  few bits (a mixture at `5e-324`: `743.029` for `743.0538`).
- **`tukey_hsd` tabulates the range tail once per call**: 30 groups take
  27 ms instead of 1.8 s (release), p-values unchanged to `10⁻¹⁴`.
  `studentized_range_sf(1, 12, 1)` was `NaN` (a rounded tail ratio above
  1 inside `ln1p(−r)`).
- **Incomplete gamma and beta, cross-checked (evalf against numdist,
  mpmath as referee):** evalf printed certified wrong digits in four
  places.
  - `betainc_regularized` above its switch point computed `1 − I_{1−x}(b,
    a)` assuming one bit lost; for a small `b` everything cancels.
    `betainc_regularized(1/3, 10⁻¹⁰⁰, 0, 9/10)` printed `1.2766e-82` at 50
    digits for `4.7878e-100`.  Both tails are now computed directly, and
    a measured cancellation is paid for with precision or refused.
  - `uppergamma` guarded for `x`, not for the cancellation of `Γ(s) −
    γ(s, x)`: `uppergamma(10⁻¹⁰⁰, 1/2)` printed `0.56498…` for `0.55977…`
    (and `1.69e18` at 30 digits).  The loss is bounded by `log₂(1/min(1,
    s)) + 5` bits; `x ≈ 7·10⁶` no longer hangs on 10⁷ guard bits.
  - The `s ≤ 0` recurrence reserved 16 bits per step and snapped an `s`
    within `10⁻¹²` of an integer to it: `expint(3 + 10⁻¹⁴, 1/3)` was wrong
    from the 14th digit.
  - The two-limit `betainc_regularized` returned its third attempt
    whatever it had lost: `(10⁻³⁰⁰, 1; 1/10, 1)` was `−8.56e-256` at 50
    digits (truly `2.3026e-300`).

  `B(a, b)` is formed in logarithms (shapes near `10⁸` were refused), and
  `Γ(10⁻⁴⁰⁰)` is no longer taken for the pole at 0.  numdist forms `(a +
  b)x − a` exactly and keeps Loader's `bd0` series up to `|v| = ½`: beta
  tails at shapes near `10¹⁵` were `3.3·10⁻⁸` off and gamma far tails
  `10⁻¹²`; over 7,521 tails the worst is now `3.5·10⁻¹³` (the module's
  accuracy table is restated from these measurements).
- **Rational powers at the digit guard:** `2/9991999999^589.99919999`
  overflowed the stack while parsing (the nightly `fuzz_parser` crash).
  `n^(−a/b)` is rationalised as `n^(−k−1)·n^((b−s)/b)`; when the digit
  guard refused to fold `n^(k+1)`, the product added the exponents back
  and the rewrite recursed without end.  And `(10¹⁰⁰⁰ + 7)^(1999/2)`
  built the million-digit integer part `n⁹⁹⁹` (15.9 s, release build)
  without consulting the guard.  Both rewrites now apply only within the
  guard; beyond it the power keeps its exponent.
- **Capture-avoiding renaming renames the replacements too:** `d/dx
  (y·f(x))` at `x = 0` with `{f(x) ↦ sin x, y ↦ x}` was `0`; it is `x`.
- **Proportion intervals near `c = 1`:** `z` came from the rounded level
  `1 − α/2` (the Wilson lower end of `(5, 5)` at `c = 1 − 10⁻¹⁵` was
  `0.071773`, truly `0.072013`; `c = 1 − 2⁻⁵³` was an error), and the same
  for the t interval of the mean, the upper end of `credible_interval`,
  and the regression `conf_int` (the intercept of a six-point line at
  `1 − 10⁻¹²` was `−1414.34074` for `−1414.38001`).  Clopper–Pearson
  comes from Beta quantiles: `O(1)` in `n` (it never finished at `3·10⁹`
  trials) and accurate to about `10⁻¹⁵`.  The Wilson lower end no longer
  cancels (exactly 0 at `k = 0`).
- **`kendall_tau` overflowed `i64` from about 78,000 untied pairs** (a
  wrapped `τ` in release builds); concordance counts are `O(n log n)`
  (Knight 1966) and `τ_b` is formed exactly.  `kendall_test` uses them
  too, with exact tie sums (20,000 pairs: 0.4 s in a debug build).
  `goodman_kruskal_gamma`, `somers_d` and `kendall_tau_c` get faster.
- **`normalized_mutual_information` (`Min`/`Max`)** chose the normaliser
  from entropies summed in `f64`, which cancel: `0.495` for a true
  `0.980`.  It compares them exactly (or by certified sign).
- **`aic` / `bic` with counts beyond `i64::MAX`:** `bic(−3, 1,
  usize::MAX)` was `πi + 6`.  No panic in `joint_from_counts`,
  `probability_vector`, `Distribution::sample(usize::MAX)`,
  `MultivariateNormal::sample`, `MarkovChain::sample_path`.
  `posterior_predictive_beta_binomial` is `O(n)` (22.4 s → 0.5 s at
  `n = 300`, debug).
- **Wald's SPRT operating characteristic and average sample number:**
  an absolute drift cut-off `|E[Z]| < 10⁻¹³` made `L = 0.562` for a true
  `0.00117` between close hypotheses; `E[N]` cancelled near zero drift
  (`−2.4·10⁷` for a true `23.57`); small `p` gave `NaN` or "could not
  bracket"; log-likelihood increments rounded `p₁/p₀` first, and
  `p₁ = 1 − 10⁻⁴⁰⁰` gave a `NaN` ratio, so the test never stopped.
  `wald_boundaries` is accurate as `α + β → 1`.  The docs label Wald's
  approximations, with simulated errors of the ASN (3–32 % low).
- **Symmetric eigenvalues at extreme scales:** the Jacobi sweeps' relative
  test formed sums of squares, which underflow at `10⁻¹⁷⁰`, and returned
  the unrotated diagonal (`pca_f64` of `[[2, 1], [1, 2]]·10⁻¹⁷⁰` gave `2, 2`
  for `3, 1` times the scale).  The matrix is first scaled by a power of
  two, as LAPACK does.  The exact `pca` orders eigenvalues exactly
  (`diag(1, 1 − 10⁻²⁰)` came out reversed).
- **`MarkovChain::sample_path`** froze in state 0 when the transition
  probabilities were huge rationals (`inf/inf`).
- **`dsolve`'s structural checks no longer recurse over the expression**
  (`expr_contains`, `contains_sym_outside_deriv`, `collect_mul_factors`):
  a deeply nested ODE could overflow the stack.
- **Numerical evaluation: error-bound fixes.**
  - A value that rounds to exactly `0` at two precisions is no longer
    taken as certified.  It goes on to the precision cap, where a true
    zero is still `0`: `1 − e⁻¹Σ_{k≤60} 1/k!` was `0.0` and is now
    `7.37e-85`.
  - `err(exp z) = |exp z|·err(z)`: `ln(exp(−2601/10))` was
    `PrecisionExhausted` and is now `−260.1`.  (The bound took the
    argument's absolute error as the result's, so a tiny `exp` looked
    indistinguishable from 0.)
  - A value that underflows the exponent range is no longer an exact
    zero, so a decision on it is refused instead of guessed.
  - `Piecewise` and `KroneckerDelta` conditions count as decided only
    when the difference is certified away from 0; otherwise the evaluator
    retries, then refuses.  With `x = √2 + 10⁻¹⁰⁰`, `x < √2` took the
    wrong branch.
  - `RootOf` and `RootSum` roots are bounded by certified Newton
    inclusion disks, and a root certified real has an imaginary part of
    exactly 0.  `im(RootOf(y⁵−y+1, 0))` was `−4e-161`.
  - An infinite `Sum` of a hypergeometric term is evaluated, with a
    rigorous bound on the tail (following SymPy's `hypsum`).  A divergent
    sum is `Divergent`; a polynomially convergent one is refused
    honestly.  Before, all of them failed with "not in cache".
  - Finite sums and products report their terms' error bounds.
- **Big integers convert to floats in linear time**: the p-value of a
  large exact binomial test evaluated in 12 s (debug build), now 0.4 ms.
- **A power refused by the digit guard is no longer computed first:**
  `(999999999999999/10¹⁵)¹⁰⁰⁰` took 0.55 s at every construction; now
  microseconds, with byte-identical canonical forms.
- **The `lowergamma` cancellation guard covers irrational arguments:**
  `γ(5, √2/10³⁰)` was `0` and is now `1.13e-150`.
- **`subs_algebraic` respects binders** through the same walk as `subs`:
  `Σ_{x=0}^{3} k·x²` with `x² → y` became `Σ_{x=0}^{3} k·y`.
- **More dependence tests respect binders** (`walk::has_free_symbol`):
  summation, the Laplace and Z transforms, and the ODE solver (whose
  structural walk had no visited set).  `ℒ{RootOf(t⁵−t+1, 0)}` is now
  `RootOf(…)/s` (was unevaluated), and its Z transform `c·z/(z−1)` (was
  an error).
- The Risch reductions (`hermite_reduce`, `logarithmic_part` and their
  tower forms) return `None` for a zero denominator instead of asserting;
  they are crate-internal and the integrator never passes one.  Plot
  sampling's range check is an error, not an assert.
- **`subs` replaces only free occurrences, and never captures.** Every
  binder-aware pass (`free_symbols`, `subs`, `diff`, the integrator's and
  heurisch's dependence tests) now reads one binder table.  It covers
  `Sum`, `Product`, definite `Integral`, `RootSum`, `ConditionSet`,
  univariate `RootOf`, and now `Limit`, `Residue` and the Laplace
  transforms.  A binder that would capture a variable is renamed to `v_1`.
  - `RootOf(x⁵−x+1, 0).subs(x, 1/3)` was `RootOf(163/243, 0)`, which
    failed to evaluate.
  - `Σ_{x=0}^{3} k·x` with `x ↦ 1/3` became `Sum(1/3*k, 1/3=0..3)`.
  - `Σ_{k=0}^{n} x·k` with `x ↦ k` became `Σ k²`.  SymPy 1.14 captures
    here too; symplex now differs from it deliberately.
  - `d/dx Σ_{k=0}^{x} k` was `0`; it now stays formal.
  - `∫ (x + RootOf(x⁵−x+1, 0)) dx` was partly unevaluated.
  - `Limit(sin(x·y)/x, x, 0).free_symbols()` is `[y]`.
- **`apart` decides whether a root is real by its certified value**, not
  by whether it contains an explicit `i`.  It pairs imaginary roots such
  as `±√(−1/2 − √5/2)` into a real quadratic term: `1/(x⁴+x²−1)` has one
  now, where before two of its four terms were complex.
- **`quantile_f64` of a discrete distribution compared `F(k)` with
  `p − 10⁻¹²`,** so every level below `10⁻¹²` and every level within
  `10⁻¹²` of 1 was wrong.  `poisson(10⁶)` at `10⁻¹³` gave 962716 and
  now gives 992660; `poisson(7/3)` at `1 − 2⁻⁵³` gave 20 and now gives 24
  (scipy says 23; mpmath says 24).  Negative binomial, geometric and
  finite tables were affected the same way.
  - Binomial and Poisson pass `p` to the `f64` kernel unchanged.
  - Every other lattice family decides `F(k) ≥ p` exactly, comparing the
    smaller tail (`S(k) ≤ 1 − p` above ½).
  - A hypergeometric quantile or CDF no longer searches for a symbolic
    closed form: 4.5 s → milliseconds.
- **More far tails keep their digits**, each of which evaluated to `0`:
  - lower tails at irrational parameters for Exponential, Weibull, Pareto
    and Geometric (`1 − e^{−y}` is now written `2e^{−y/2} sinh(y/2)`);
  - Triangular and Binomial survival functions (`Binomial(1000, 1/e)
    .sf(990) = 1.771e-411`);
  - Cauchy with an undecidable sign.
- symplex-build: an empty joint name, or a NaN or infinite DH parameter,
  is an error from `write_to_*` / `from_toml`, where it panicked.
- **`∫ atan(√x − x⁹) dx`** runs in 2.3 s in a debug build; 0.25's profile
  put it at about 27 s.  The answer is unchanged.  The changes:
  - the Lazard–Rioboo–Trager logarithmic part takes `R(t)` and its log
    arguments from one subresultant PRS in `ℤ[t][x]`
    (`ztx_subresultant_prs`), replacing Euclid over `ℚ(t)`, whose
    coefficients grew exponentially;
  - resultants over `ℚ` go through `ℤ[x]`;
  - root sets are cached per thread;
  - the partial-fraction fallback is skipped when all it can do is
    restate the `RootSum`.
- **Radicals of mid-size integers:** `sqrt(78243492961199594876179935)
  .simplify()` takes 18 ms in a debug build, where the hunt measured
  0.9 s.  Two changes:
  - the canonical form reads a memoised squarefree decomposition instead
    of factoring the radicand up to 15 times;
  - `factorint` splits 65–84-bit composites with one rho pass, then ECM
    with a stage 2.

  Canonical forms are byte-identical: 109,991 forms were checked against
  0.28.0.  `pearson_test` on large integers speeds up with it.
- Timing tests in `v02`, `v11` and `v19` compare side-by-side workloads
  instead of wall-clock bounds, so they no longer fail on a loaded
  machine.

### Measured

- `tests/v28/`: 19 files, 228 tests.  nextest 13,179 tests (14 skipped),
  doctests 1,305.
- Rubi harness: 6,038 verified, 72 real_verified, 0 wrong, 0 undecided
  (0.28: 6,032 verified, 1 undecided).  Self-test: 55,120 verified, 0
  wrong, 1,097 undecided (0.28: 55,044 and 1,173).  `--negative-params`:
  0 wrong.
- Byte identity of the LP paths and the s42 Lean certificates: identical.
- `fuzz_numdist` and `fuzz_parser` (the two nightly crashes): 50 s in fork
  mode each, 0 crashes.

## [0.28.0] - 2026-09-24

Far tails of the symbolic distributions keep their digits.  0.27.0 listed
this as a known issue: a tail built as `1 − F`, or from the classic
closed forms, cancels in a far tail and evaluates to `0`.  No signature
changed; `Family` gains two provided methods.

### Breaking (behaviour; no signature changed)

- **`eval` no longer folds `lowergamma(s, x)` into `Γ(s) − Γ(s, x)` where
  that difference cancels.** For an integer or half-integer `s ≤ 64` and a
  rational `x` well below `s`, the closed form would lose more than 64
  bits: `lowergamma(5, 10⁻³⁰)` was an exact expression that evaluates to
  `0`, and now stays `lowergamma(5, 1/10^30)`, which `evalf` computes by
  its power series (`2e-151`).  Everywhere else the closed form stays, as
  SymPy writes it: `lowergamma(3, 1)` is still `2 − 5e⁻¹`.
- **A far tail of a symbolic distribution is written in a
  non-cancelling form**, so its exact expression changes.  This applies
  where the classic CDF puts a numeric point below `2⁻³²` or above
  `1 − 2⁻³²`.  For example, `P(N > 20)` is `½ erfc(10√2)`, not
  `½ − ½ erf(10√2)`.  Near the median the classic forms stay.

### Added

- `Distribution::sf` and `RandomVariable::sf`: the survival function
  `P(X > x)` on the whole line (scipy's `sf`).
- `Family::sf` and `Family::cdf_lower`: the non-cancelling survival
  function and lower-tail CDF a family may supply.  Both are provided
  methods, so existing families compile unchanged.  Every built-in
  continuous family has an `sf`; Normal, LogNormal, Cauchy, Exponential
  and Weibull also have a `cdf_lower`.  Of the discrete families, Poisson,
  Geometric and NegativeBinomial have an `sf`.

### Fixed

- **The symbolic distributions' far tails keep their digits.** Each of
  the following evaluated to `0` (or was an error) in 0.27.0, and now
  matches mpmath to 1e-14 or better:
  - standard normal: `P(X > 20) = 2.75e-89`;
  - `Normal(2, 3).cdf(−100) = 1.11e-253`;
  - log-normal: `P(X > 10²⁰) = 2.63e-463`;
  - Cauchy: `P(X > 10¹⁰⁰) = 3.18e-101`;
  - `Gamma(⅓)`: `P(X > 800)`;
  - `Gamma(5).cdf(10⁻³⁰) = 8.33e-153`;
  - `Exponential(1).cdf(10⁻¹⁰⁰)`;
  - Poisson(1): `P(X > 60) = 7.37e-85`;
  - NegativeBinomial(3, ½): `P(X > 2000)`, which was an unevaluable
    infinite sum;
  - the same tails through a truncation, a decreasing affine map, a
    mixture and an order statistic.

  Changes that make this work:
  - `probability_of` measures a region that reaches the support's upper
    end as `P(X ≥ lo)`, and an interval inside the far upper tail as
    `S(lo) − S(hi)`.
  - The wrappers transport both forms.

### Measured

- `tests/v27/`: `v27_tails` (8 tests).
- Rubi harness: unchanged (6,032 verified, 0 wrong).  Self-test: 55,044
  verified, 0 wrong, 1,173 undecided.
- Byte identity of the LP paths and the s42 Lean certificates: identical.

## [0.27.0] - 2026-09-24

The first round of a bug hunt in `symplex::stats`.  `hypothesis` was
differentially tested against scipy 1.18.1 and statsmodels 0.15.0 (about
19,700 value checks on random datasets, and 2,625 degenerate cases), and
`numdist` (the `f64`
reference distributions) against mpmath at 50 digits, far tails and extreme
shapes included.  Every bug found is pinned in `tests/v26/` against the
oracle call that produced the reference value.  No signature changed.

### Breaking (behaviour; no signature changed)

- **`mcnemar_test` with the continuity correction at `b = c`** gives
  statistic `0` and `p = 1`.  It used to give `1/(b + c)`: `b = c = 5` gave
  `χ² = 1/10`, `p = 0.7518`, more significant than the exact test's
  `p = 1`.  The correction now moves `|b − c|` towards 0 and stops there,
  as R's `mcnemar.test` and scipy's Yates correction do.  statsmodels
  squares the `−1`, so symplex now differs from it here (documented).
- **`bonferroni` and `holm` decide rejection by `p ≤ α/m`**, as
  statsmodels does, instead of `m·p ≤ α`.  The two disagree in the last
  bit: `p = 0.05/11` with `m = 11` is now rejected at `α = 0.05`.
- **`sample_size_for_proportion` returns `ComputationFailed`** when the
  size doesn't fit in `usize`.  A margin of `1e-200` used to return
  `18446744073709551615`.
- **Counts that overflow `usize` are an `InvalidArgument`** in
  `mcnemar_test` (`b + c`) and `relative_risk` (a row total), instead of an
  overflow.  `z_test_two_proportions` and `phi_coefficient` compute their
  sums without overflowing.
- **`cohens_h` returns `2·atan((p₁ − p₂)/(√(p₁q₁) + √(p₂q₂)))`**, one
  arctangent, instead of the difference of two arcsines (same value, no
  cancellation; see Fixed).
- **`numdist`:**
  - A quantile beyond the positive floats is `5e-324`, `+∞` or `1`.
    `f::isf(0.3, 1e-300, 1e-100)` and `beta::isf(0.1, 2, 1e20)` used to
    return `Ok(NaN)`.
  - Beta quantiles return `InvalidArgument`, and the beta tails `NaN`,
    when `α + β` overflows a double.
  - Many quantiles change in their last ulps: each is now the float where
    the level is crossed.

### Fixed

- **`hypothesis`:**
  - `p_value_ln` and `p_value_log10` are finite for every χ² tail.
    Goodness of fit on `[301, 1, 0]` gave `PrecisionExhausted`; it now
    gives `ln p = −299.00993377483445` (mpmath
    `log(gammainc(1, Fraction(90301, 151)/2, inf, regularized=True))`).
    This helper also serves `anova` and `regression`.
  - The exact binomial, sign and McNemar tests stream integer weights over
    one denominator instead of adding reduced rationals:
    `binomial_test(0, 1500, ½)` took 2.1 s and now takes 1.1 ms (debug
    build), with the same exact p-value.
  - `p_value_f64`, `p_value_ln` and `p_value_decimal` of an exact rational
    no longer go through the evaluator, which is slow on the
    `10⁵`-bit rationals of the large exact tests.  `p_value_decimal`
    rounds exactly, ties to even, in `eval_decimal`'s format.
  - `cohens_h(½, ½ + 10⁻¹⁰⁰)` evaluated to `0`, and
    `cohens_h(1 − 10⁻³⁰, 1)` to `PrecisionExhausted`.  They now give
    `−2e-100` and `−2e-15`.  `power_two_proportions` uses the same form.
  - `power_t_test_two_sample`:
    - it no longer overflows `2n − 2`;
    - its χ² density no longer cancels terms of size `ν ln ν`: at
      `d = 0` and `n = 10⁹` the power was `α − 1.65e-6` (now within
      `1e-13` of `α`).
  - `relative_risk` forms its variance exactly, as `b/(a n₁) + d/(c n₂)`.
  - The docs spell out the remaining deliberate differences from scipy:
    - the two-sided binomial p compares the pmf exactly (scipy allows a
      `1e-7` slack: `binomtest(198, 950, 0.25)` is `0.00305` in scipy and
      `0.0027180105491057661` exactly);
    - `kendall_test` with `n = 2` is asymptotic (scipy raises
      `ZeroDivisionError`);
    - scipy's `method='auto'` rules are listed on `RankMethod`.
- **`numdist`:**
  - Every tail carries its logarithm (a mantissa and a separate exponent),
    so quantiles at subnormal levels are right.
    `t::ppf(4.4e-323, 111961533.34)` was `−38.410885323407236` (1.2e-5
    off); it is now `−38.41040928038728`.
  - The quantile solver returns its best evaluated point plus a Newton
    correction, snapped to the floats where the level is crossed.
  - Discrete quantiles compare the smaller tail:
    - `poisson::isf(1 − 2⁻⁵², 1229036.68)` was `1220000`; it is now
      `1220039`;
    - binomial quantiles near 1 and at subnormal levels are fixed.
  - The incomplete gamma for a shape below 1 uses the Taylor route of
    DiDonato & Morris (1986).  `gammaincc(1e-300, 0.9)` was
    `−4.64e-14`; it is now `2.6018393932599960e-301`.
  - The incomplete beta with a tiny second shape (`bgrat`) and with two
    tiny shapes is fixed.
  - F tails beyond the normal range of the beta arguments are fixed.
  - `gamma::ppf` for shapes of `1e10` and above uses Cornish–Fisher plus
    Newton: `gamma::ppf(0.3, 1e30)` was `7.389e30` and is now
    `9.999999999999995e29`, and `gamma::ppf(0.5, 1e300)` converges.
  - `gamma::sf(f64::MAX, 1e300)` was `2.2e-159`; it is now `0`.
  - `t::ppf(1e-300, 1e100)` converges.
  - `fuzz_numdist` covers wider shape ranges and checks the discrete
    `isf`.

### Known issues (reproduced; next round)

- The symbolic distributions build tails as `½ + ½ erf(…)` or
  `1 − Σ pmf`, which cancel in a far tail, so the result evaluates to `0`:
  - `Distribution::normal(2, 3).cdf(−100)` gives `0.0` (Φ(−34) is
    1.11e-253);
  - the standard normal `P(X > 20)`, the log-normal `P(X > 10²⁰)` and
    Poisson(1) `P(X > 60)` do the same.
- `Distribution::quantile_f64` for Binomial and Poisson compares against
  `p − 10⁻¹²`:
  - `poisson(10⁶).quantile_f64(10⁻¹³)` gives `962716`; the answer is
    `992660`;
  - `poisson(7/3)` at `1 − 2⁻⁵³` gives `20`; the answer is `24`.
- The evaluator's error bound for `ln(exp(x))` is too pessimistic below
  `x ≈ −250`: `exp(−2601/10).ln().eval_f64()` is `PrecisionExhausted`.
  `stats` works around it.

### Measured

- `tests/v26/`: `v26_hypothesis`, `v26_numdist` (33 tests).

## [0.26.0] - 2026-09-23

Numerical evaluation knows how many of its digits are right.  Until now an
expression was evaluated once, bottom-up, at a fixed working precision,
and the result was returned whatever its accuracy: catastrophic
cancellation silently lost digits, and a quotient by a difference that
cancels to zero came out as noise presented as a number (the two false
"wrong" verdicts of the Rubi harness self-test).  Every sub-expression now
carries an error bound, propagated to first order (`src/transforms/evalf/
accuracy.rs`); when the bound does not cover the requested digits the
expression is re-evaluated at a higher precision, as SymPy's `evalf` does
for a cancelling sum, and otherwise the evaluation is refused.

### Breaking (behaviour; no signature changed)

- **`eval_decimal`, `eval_f64` and `eval_complex64` return
  `PrecisionExhausted` when the digits cannot be certified** within twice
  the initial working precision plus 256 bits: `1/(sin²1 + cos²1 − 1)`,
  `sign(sin²1 + cos²1 − 1)`, Rubi's `∫ cot(x)/ln(e^sin x)` answer at
  `x = 13/4` (which evaluated to `−64` at every precision).  Such a value
  used to be noise.
- **Digits lost to cancellation are recovered:** `exp(10⁻³⁰) − 1` is
  `1e-30` (was `0`), `sqrt(10⁴⁰ + 1) − 10²⁰` is `5e-21`.  A value that is
  zero to the precision reached is `0` (was a rounding residue such as
  `1e-40`).
- **`n^(a/b)` with `a > b` splits off its integer part**, as SymPy writes
  it: `2^(3/2)` is `2*sqrt(2)`, `15^(3/2)` is `15*sqrt(15)`, `(29/15)^(-3/2)`
  is `15/841*sqrt(435)`, `2^(5/3)` is `2*2^(2/3)`.  Before, `15^(3/2)` and
  `15*sqrt(15)` were two canonical forms of one number and did not
  cancel; 0.25's flattening of `(√b)ⁿ` produced more of the first kind,
  and 161 of Rubi's own answers lost their numeric value in the self-test
  (54,993 verified at 0.24, 54,832 at 0.25) because `polylog` terms that
  should cancel no longer did.

### Fixed

- LaTeX and the pretty printer render `b^(-1/2)` as `\frac{1}{\sqrt{b}}`
  and `1/√(b)` again: 0.25 flattened `(√b)^{-1}` to `b^(-1/2)` and they
  showed `(x + 1)^{1/2}` in the denominator.  The pretty printer also
  showed a denominator of several factors with their negative exponents
  (`x⁻²·y` for `x²·y`) and without parentheses around sums.

### Measured

- Rubi harness: unchanged (6,032 verified, 0 wrong).  Self-test on Rubi's
  own answers: 55,044 verified (0.25: 54,832; 0.24: 54,993), **0 wrong**
  (0.24 and 0.25: 2 false alarms), 1,173 undecided (0.25: 1,383).
- `tests/v25/`: `v25_evalf`, `v25_radicals` (6 tests).

## [0.25.0] - 2026-09-23

No integrand can exhaust memory.  The three Rubi "timeouts" of 0.24 were
`∫ x³/(x⁸+1)`-shaped integrands that passed 8 GB within seconds.  The root
cause was in the rational integrator: the Rothstein–Trager resultant of
`x³/(x⁸+1)` is `(64t²+1)⁴`, and a residue of multiplicity `i` needs a log
argument of degree `i`, but only the degree-1 member of the remainder
sequence was ever used.  The integrand therefore fell through to partial
fractions over the eight complex roots, whose common-denominator expansion
headed for ~10⁸ terms.  The logarithmic part is now the full
Lazard–Rioboo–Trager algorithm, quadratic factors get exact real forms,
and budgets on `expand`, on the integrator's arena growth and on dense
polynomial degree bound what is left.  On the Rubi suite: **6,032 verified**
(0.24: 5,524), 77 real_verified (73), **0 wrong, 0 panics, 0 timeouts, 0
undecided** (3 timeouts and 2 undecided in 0.24), 66,012 unevaluated.
Each change is pinned in `tests/v24/`.

### Breaking (behaviour; no signature changed)

- **`(a^b)^c = a^(b·c)` for every base when `c` is an integer and `b` a
  rational.**  `z^c` is single-valued for integer `c`, so the rule holds on
  the principal branch for all complex `a` (SymPy's `Pow._eval_power`
  does the same).  Before, only integer `b` or a positive rational `a`
  flattened, so `(√y)²` stayed `(√y)²` instead of `y`, and
  `((x²+1)^{1/2})^{-1}` stayed nested instead of `(x²+1)^{-1/2}`.
  Structural results change accordingly: `∫ atan(√x − x⁹) dx` now
  begins `x·atan(…)` instead of `(√x)²·atan(…)`.
- **Display: `b^(-1/2)` prints as `1/sqrt(b)`** (`a/sqrt(x + 1)`,
  `1/(sqrt(x + 1)*sqrt(y + 1))`).  That was the printed form of the old
  nested `(√b)^{-1}`; it is kept for the flattened power.  A power that
  prints as a quotient is now parenthesised where it binds: `x^(1/y)`
  printed as `x^1/y`, which re-parses as `x/y`.
- **`expand` leaves an expansion of more than 1,000,000 terms unexpanded**
  ([`EXPAND_TERM_LIMIT`](https://docs.rs/symplex/0.25.0/symplex/macros/constant.EXPAND_TERM_LIMIT.html)):
  a product of 21 binomials, or `(a + b + c + d + 1)^100`, stays as it is
  (it is still equal to its expansion) instead of exhausting memory.
- **Rational-function antiderivatives take the Lazard–Rioboo–Trager
  forms.**  `∫ x/(x⁴ + 1) dx` is `atan(x²)/2` (was a sum of two linear
  `atan`s), `∫ 1/(x² − 2) dx` is `√2/4·(ln|x − √2| − ln|x + √2|)` (was a
  `RootSum`), `∫ x/(x⁶ + 1) dx` has `atan(√3/3·(2x² − 1))`, and
  integrands `x^(k−1)·F(x^k)` are integrated through `u = x^k`.  The
  answers agree with SymPy's where it has one.
- `integrate` evaluates the integrand first (`ln 1`, `atan 0` are exact
  zeros): `∫ ln(x)/(x² + ln 1) dx` was built on `atan(x/√(ln 1))`, whose
  derivative is 0 (found by `fuzz_integrate` during this release).
- The conversion to a dense `ℚ`-polynomial behind `collect`, `cancel` and
  the rational integrators refuses a power of degree above 10,000
  (`x^1000000000` asked for a billion coefficients); `∫ 1/(x^1000000000 +
  1) dx` is unevaluated at once and `collect` leaves such a power alone.

### Fixed — memory and time

- `∫ x³/(x⁸+1)`, `x⁴/(16+x¹⁰)`, `x⁵/(9+x¹²)`, `x⁷/(x¹⁶+1)`: 5.8–10 GB
  resident when killed at 6 s → `atan(x⁴)/4`, `atan(x⁵/4)/20`,
  `atan(x⁶/3)/18`, `atan(x⁸)/8` in about 1 ms, as SymPy.
- One top-level `integrate` may create at most 2,000,000 arena nodes;
  past that the remaining sub-integrals stay unevaluated.  The rational
  integrator refuses anything that is not in `ℚ(x)` before expanding it.
- The integrator remembers the outcome of each sub-integrand for the rest
  of the call: `∫ x^(3/2)/(sin(−1) − 2x) dx` made 918 u-substitution
  attempts on 53 distinct integrands (1.3 s, 850,000 nodes) to give up;
  it now has a closed form, as does `∫ atan(√x·cos 4) dx` (0.8 s → a few
  ms; both SymPy's): polynomials over quadratics with transcendental
  coefficients are divided out over the field of constants.

### Fixed — closed forms that were missing

- A real irrational root of the resultant (`∫ 1/(x³ − 2) dx`, root `∛2/6`)
  lost its `α·ln|x − root|` term, so the derivative check rejected every
  such answer: `1/(x³ ± 2)`, `x/(x³ − 2)`, `1/(x⁵ − 2)`, `1/(x⁶ − 2)` now
  integrate.
- Quadratic factors of any multiplicity (`x/(x⁸+1)`, `x/(x⁶+1)`,
  `x/(x⁸+x⁴+1)`, `x³/(x¹²+1)`, `x²/(x⁹+1)`, `(x⁴+1)/(x⁶+1)`) were
  unevaluated or `RootSum`s.
- `∫ sech(6x)·sinh(x) dx` and `∫ cosh(x)·sech(6x) dx` (the two Rubi
  "undecided" cases, whose derivative evaluated to NaN) are verified.

### Fixed — panics reachable from user input

- `symplex-wasm` passed JavaScript strings to `Context::symbol`, which
  panics on an empty name; every entry point now returns an error, as does
  an empty DH configuration.
- `RandomVariable::try_new` panicked on an empty name; it returns
  `InvalidArgument`.
- `Ex::refine_with` left the temporary assumptions of earlier symbols in
  place when a later one was contradictory (the panic corrupted the
  `Context`); the stored assumptions are now restored before the panic
  continues.
- Three `_ => unreachable!()` arms (the Weierstrass substitution, the
  Fourier transform of `sin`/`cos` products, `i^n` in `canon`) are gone;
  the no-panics ratchet now counts `panic!`/`unreachable!` anywhere on a
  line (it only saw them at the start), with the matrix and polytope
  operators that panic on a shape mismatch allowlisted and documented.

### Added

- `Context::try_symbol` (an error, not a panic, for an empty name) and
  `symplex::macros::EXPAND_TERM_LIMIT`.
- Stage tracing for debugging (`src/base/stage.rs`, CONTRIBUTING.md →
  "Finding where a slow or memory-hungry call spends its time"): the
  expensive steps of the integrator and the Risch rational path are
  `DEBUG` spans that log their time and arena growth under the
  `symplex::stage` target (`RUST_LOG=symplex::stage=debug` lists the hot
  ones).  Nothing is computed unless a subscriber enables them.
  `rubi-harness --probe` logs under `RUST_LOG`.
- `tests/v24/`: `v24_canon`, `v24_integrate`, `v24_panics` (11 tests).

## [0.24.0] - 2026-09-23

The Rubi release.  `rubi-harness/` runs `integrate` on the Rubi integration
test suite (72,254 integrands, MIT, vendored) and judges every answer by
differentiation at five real points (both signs) with fixed rational
parameters.  Against 0.23.0 it found 76 answers whose derivative is not the
integrand; all are fixed, and the suite now reports **0 wrong, 0 panics**:
5,524 answers verified, 73 more verified wherever the integrand is real (the
real-variable convention: `ln|u|` where the integrand is complex), 66,519
unevaluated, 3 timeouts.  A ratchet (`rubi-harness/ratchet.tsv`, `--check`)
keeps each file's counts from regressing.  Each fix is pinned in
`tests/v23/`.

### Breaking (behaviour; no signature changed)

- `d/dx acosh(u)` is `u′/(√(u−1)·√(u+1))` (SymPy's form), the derivative
  of the principal `acosh` everywhere; `u′/√(u²−1)` had the wrong sign for
  `u < −1`.
- Antiderivatives of `1/√(x² − a²)`, `√(x² − a²)` and
  `1/√(a x² + b x + c)` with a gap in the real domain are written with
  `ln|x + √(x² − a²)|` instead of `acosh(x/a)` (which is right only on
  `x > a`); `∫ acosh(g) dx` uses `√(g−1)·√(g+1)`.
- `eval` folds `exp(ln w) = w` and `exp(w + i·k·π)` for half-integer `k`
  (`exp(ln 2 − 3πi) = −2`); the `exp_ln` pattern rule therefore no longer
  appears in `simplify_traced` steps.

### Fixed — wrong antiderivatives (Rubi suite)

- `∫ (a·x + b)/(x² + 1) dx` was `0` (and 55 more of the linear-over-
  quadratic shape): a coefficient containing a parameter has no numeric
  value, and was dropped as if it were zero.
- `∫ dx/√((3x − 2)²)` was `ln|x − 2/3|/3`: `√(a·u²)` is `√a·|u|`, so the
  antiderivative needs `sign(u)`.
- `∫ cosh x/(i + sinh x) dx` was `ln|i + sinh x|`, whose derivative is the
  conjugate: `ln|u|` is the real-variable antiderivative only for real `u`;
  a `u` containing `i` now gives `ln u`.
- `acosh`-based answers (above) were wrong for `x < −a`.

### Fixed — found by `fuzz_integrate` / `fuzz_simplify`

- `∫ |√x|² dx` was `x²/2`: `|g|ⁿ → gⁿ` for even `n` needs `g` real on the
  real line.
- `√((e^{ln(−2)})^{−3})` evaluated to `−(√2/4)i` at 30 digits (`+` at 50):
  the exponential of `−3 ln 2 − 3πi` carried a rounding residue that chose
  the branch (fixed by the `eval` folds above).

### Added

- `rubi-harness/` (own workspace, not published): Maxima-syntax reader and
  translator, per-integrand time and memory limits in worker processes, the
  verdicts `verified` / `real_verified` / `wrong` / `unevaluated` /
  `undecided` / `timeout` / `panic` / `unsupported`, per-file summary, a
  `--selftest` that judges Rubi's own answers (54,993 verified, 2 false
  alarms, both Rubi answers dividing by `x − log(e^x) ≡ 0`), and the ratchet.
- `tests/v23/`: `v23_eval`, `v23_integrate` (9 tests).

## [0.23.0] - 2026-09-23

One domain model.  The documentation has always promised a CAS over ℂ — a
symbol without assumptions may be complex, every function takes its
principal branch — and the code now keeps it everywhere: in the exact
evaluator, in numerical evaluation and in every rewrite.  `fuzz_simplify`
now compares *complex* values at real and complex points (it used to skip
every point where either side was not real) and found each of the defects
below; each is pinned by a test in `tests/v22/` quoting the point where the
old answer was wrong and the mpmath / SymPy value.  The new model is
documented in one place, [Key Concepts → The Domain
Model](book/src/getting-started/key-concepts.md#the-domain-model).

### Breaking (behaviour; no signature changed)

- **`expand_log` and `log_combine` apply only identities that hold** (the
  forced forms were the default).  `expand_log` splits off factors known
  positive (`ln(2x) = ln 2 + ln x`), a known-negative factor as `ln(−f)`,
  and `ln(a^c) = c·ln a` for `a > 0` with real `c`, or `−1 < c ≤ 1`
  (`ln √x = ½ ln x` for every `x`); `ln(xy)`, `ln(x²)`, `ln(1/x)` stay.
  `log_combine` joins the logarithms of known-positive arguments with each
  other *and with at most one other logarithm* (`ln 2 + ln x = ln(2x)` for
  every complex `x`, since `arg 2 = 0` — SymPy's `logcombine` refuses it),
  and `c·ln a → ln(a^c)` under the same condition.  The old behaviour is
  `expand_log_with(true)` / `log_combine_with(true)`.  Symbols that are
  positive should be declared so (`Assumption::Positive`).
- **`simplify` no longer combines `ln x + ln y` into `ln(xy)`** for
  arguments of unknown sign (strategy 6 used the forced `log_combine`):
  at `x = y = −1` the two differ by `2πi`, and even at real negative
  points `−ln x → ln(1/x)` was off by `2πi`.
- **Real-analysis identities need a known-real argument.**
  `ln(e^w) → w` and `√(w²) → |w|` (the simplify rules and
  `powdenest(false)`) fired for every argument not known *non*-real;
  `asinh(sinh w) → w`, `atanh(tanh w) → w` and `acosh(cosh w) → |w|` had
  no condition at all.  All five now require `w` known real (for real
  arguments they still fire — SymPy 1.14 leaves the three hyperbolic ones
  alone even then).  `√(i²) = i`, `ln(e^{1/3+4i}) = 1/3 + (4 − 2π)i`,
  `acosh(cosh(1 + 2i)) = 1 + 2i`.
- **`eval` takes the principal root of a negative number**, as `evalf`
  always did: `(−8)^(1/3)` is `2·(−1)^(1/3) = 1 + √3·i` (SymPy's
  `2*(-1)**(1/3)`), not `−2`.  Before, the two evaluators disagreed, so
  `simplify(∛x²) = x^(2/3)` looked wrong at `x = −2`.  The real root is the
  new [`Ex::real_root`].  `compile()` and the Rust / C / Python / NumPy /
  Julia back ends are unchanged: generated `f64` code takes the real odd
  root (the documented exception since 0.11.1 — an `f64` cannot hold the
  principal value).
- **`eval` merges `(e^f)^g` into `e^(f·g)` only on the principal branch**:
  for integer `g`, or `f` known real (`√(e^{4i}) = −e^{2i}`, not `e^{2i}`).
  This also changes `eval_decimal`/`eval_f64` of such expressions, which
  run `eval` first and so returned the wrong branch.  Limits are
  unaffected: the limit variable is now a positive dummy inside Gruntz, as
  in SymPy.
- **`evalf` (`eval_f64`, `eval_complex64`, `eval_decimal`) returns
  `PrecisionExhausted` for `sin`/`cos`/`tan` of an inexact argument above
  `2⁶⁴`** (e.g. `sin(exp(100))`), whose reduction modulo 2π the working
  precision cannot determine — it used to print digits the argument did not
  determine.  Exact rational arguments are reduced exactly at any size up to
  `EvalConfig::max_evalf_precision` bits (`sin(10¹⁰⁰)` is right); beyond
  that, or for a huge imaginary part of `exp`/`sinh`/`cosh`/`tanh`, the
  same error instead of a minutes-long computation.

### Fixed — the evaluator (found by `fuzz_simplify`: the oracle itself)

- The sign of a zero imaginary part chose the side of a branch cut:
  `c_neg` turns `+0` into `−0`, so `ln(−sin(1/3))` evaluated to `… − πi`
  and `√(−tan(1/3))`, `(−sin(1/3))^(−3/2)` to the conjugate of the
  principal value.  A negative real now has argument `+π` however it was
  computed; `(−r)^(n/2)` is exactly `r^(n/2)·iⁿ`; and `sin`/`cos` of the
  working-precision constants `0, ±π/2, ±π` are exact, so
  `e^{ln(−5/7)}` has no `1e-50·i` residue to push the next function onto
  the wrong side.
- `acosh` was the other branch for `Re z < 0` (`acosh(−2 + i/2)` came out
  negated); `atanh` and `atan` were wrong on their cuts (`atanh(2)`,
  `atan(2i)`); now `ln(z + √(z+1)·√(z−1))`, `½(ln(1+z) − ln(1−z))`,
  `(i/2)(ln(1−iz) − ln(1+iz))`, which agree with mpmath across the plane.
  `asin` and `asinh` (and so `acos`) of large `|z|` in half the plane had no
  correct digit — the two terms of the logarithm's argument cancelled:
  `acos(cosh(x^(9/2)))` at `x = 1/3 + 4i` was `2.64 + 346.7i`, mpmath
  `0.548 − 476.7i`.  The sum is now formed without cancellation.
- Real arguments outside the real domain gave NaN (an error): `asin(2)`,
  `acos(−2)`, `acosh(1/3)`, `acosh(−2)`, `atanh(2)` now evaluate to their
  principal complex values.

### Fixed — rewrites

- `refine`'s `√(r²) → |r|` returned `|r|` for the *whole* expression:
  `simplify(cos(√(|x|²)))` was `|x|`, `refine(√(r²) + 1)` stayed
  `√(r²) + 1` (the rewrite of an inner node was dropped).
- The assumption system called `asin`, `acos` and `atanh` of any real
  real, and `acosh` of any positive real real and non-negative:
  `asin(4)`, `atanh(−2)`, `acosh(1/64)` are not, and `refine` dropped
  `|acosh(e⁻³)|`.  Now only on `[−1, 1]`, `(−1, 1)` and `[1, ∞)`.
- Integration flattened `(g^m)^n → g^(m·n)` whenever both exponents were
  rational, so `∫ √x·√(1/x) dx` was `x` (the integrand is `−1` for every
  `x < 0`), and `∫ cos(√x)/√(x⁻²) dx` lost `|x|` through `x = s²` (found by
  `fuzz_integrate`).  The flattening now keeps the value, and
  radical-substitution results are verified by differentiation like the
  other risky routes; these integrals are unevaluated.
- `powdenest(true)` denests the factors it distributes (`√(4x²) → 2x`
  in one pass), which is what keeps `matrix_exp_t([[0, −ω], [ω, 0]])` in
  `cos(ωt)` form without a realness assumption on `ω`.

### Added

- `Ex::real_root(n)` — SymPy's `real_root`: the real odd root of a real
  (`real_root(−8, 3) = −2`), the principal root for even `n`, and SymPy's
  `Piecewise` on `im(x) = 0` for a symbol not known real.
- `fuzz_simplify` compares complex values at real and complex points, and
  its grammar (`Grammar::Full`) adds `sinh`/`cosh`/`tanh`, their inverses,
  `asin`/`acos` and rational powers; points where either side is not
  continuous (on a branch cut) are skipped.
- `tests/v22/`: `v22_evalf`, `v22_simplify`, `v22_integrate` (34 tests).
  39 existing tests and 3 doctests pinned the old behaviour (a sum of logs
  of unassumed symbols combined, `√(x²) = |x|` and `ln(e^x) = x` for
  unassumed `x`, `∛(−8) = −2`, …); they now declare their symbols `Real`
  or `Positive`, or assert the value is kept.
- `THIRD-PARTY-NOTICES.md`: how SymPy, mpmath, SciPy and statsmodels are
  used (as oracles; a few modules follow SymPy's implementation of a
  published algorithm), with SymPy's BSD-3-Clause notice.  CONTRIBUTING
  gains the provenance policy (mathematics is free; restrictively licensed
  code is not read, and a clean-room description is used instead).

### Documentation

- The domain model — ℂ by default, principal branch, which identity needs
  which assumption, the `force` variants, the real-variable conventions of
  limits and integration, and the generated-code exception — in Key
  Concepts, README principle 7, the complex-analysis guide and the SymPy
  migration table (`expand_log(force=True)`, `logcombine(force=True)`,
  `cbrt`, `real_root`).  Stale lines fixed: `ExprNode` has 92 variants,
  "Patterns 2–5", `stats` is no longer listed as missing.

## [0.22.3] - 2026-09-22

The fuzzing release.  Five new cargo-fuzz targets check *properties* —
exact linear-algebra and polynomial identities, probability invariants of
the `f64` distributions, value preservation of the rewriting transforms,
`F′ = f` for every closed-form antiderivative — and run nightly in CI.
A few hours of local fuzzing found the defects below — wrong closed forms,
wrong quantiles, a stack overflow and two searches of tens of seconds;
each is fixed at its cause and pinned by a regression test in `tests/v21/`.  No
API change.

### Fixed — found by `fuzz_integrate`

- `∫ |√x| dx` was `⅔ x^(3/2)·sign(√x)` and `∫ |c/cos x| dx` was
  `|c|·ln|sec x + tan x|` — wrong wherever `√x` is imaginary or `cos x < 0`.
  The `|g|`/`sign(g)` route now requires `g` real *and continuous* (a pole
  changes sign without a root), and the `x = t²` substitution refuses
  integrands whose value depends on `t` being real.
- `∫ x^(−5/2)·atan(√x) dx` contained `−⅔ ln|√x|`, wrong for `x < 0`: after
  `x = t²` the analytic `ln t` is kept instead of the real-variable
  `ln|t|`.
- `∫ (x + ln x − ¾)·ln x dx` lost its `∫ x·ln x` part: the Risch tower's
  extraction of a polynomial in `θ = ln x` kept only the first coefficient
  when two terms had the same power.  Tower results are now also verified
  by differentiation, like the other risky routes.
- `∫ x²(x + 1/x) dx` stayed unevaluated (a reciprocal inside a sum was not
  recognised as a rational function) and `∫ x²(x − x⁻³ − ¼)·|x| dx`
  returned `nan` (the `|g|` route shifted by an antiderivative singular at
  the root).
- `∫ ln(√x + sin(−2)) dx` searched for 12.5 s and gave up: nothing handled
  `∫ N(x)/(a·x + b) dx` for a constant `b` that is not rational (`π`, `√2`,
  `sin 2`, a symbol).  New exact route; 2 ms, SymPy's answer.  A failing
  search is also capped at 20 000 `integrate_node` calls per `integrate`
  (successful integrations in the suite use ≤ ~600).
- `∫ atan(√x − x³) dx` took 36 s and returned a 32 KB sum; now 0.2 s and
  700 characters.  The Lazard–Rioboo–Trager step computed the whole
  Euclidean remainder sequence over ℚ(t) though it needs only the degree-1
  member (`GenPoly::euclidean_prs_until`), each remainder's coefficients
  grew in `t` (now made primitive over ℚ[t] at every step,
  `euclidean_prs_normalized`), and `RootSum` was expanded over `RootOf`
  placeholders (now kept compact).
- `diff` of a `RootOf` was the unevaluated `Derivative(RootOf(…), x)` —
  even when `x` is the polynomial's bound variable — so no antiderivative
  containing a root could be differentiated or evaluated.  A node in which
  the variable is not free differentiates to 0.

### Fixed — found by `fuzz_numdist`

- Quantiles whose true value is below the smallest positive float (tiny
  shapes put their mass within e⁻⁷⁰⁰ of 0): `beta`, `gamma`, `chi2` and `f`
  returned values whose cdf was far from the level (`beta::ppf(0.2055,
  10⁻³, 10⁻³) = 5.6e-309` with cdf 0.246, or 0); they return the smallest
  float with `F(x) ≥ p`, and `F` quantiles beyond `f64::MAX` are `+∞`.
- Subnormal quantiles: the beta logit `1/(1 + e^{−v})` stopped at 5.6e-309,
  the gamma solve scaled after exponentiating, and the F solve formed
  `d₁·x` — all now reach the subnormals (the solvers work in logarithms and
  use the tail's log-linear leading term below e⁻⁶⁹⁰).
- `gamma::cdf`/`chi2::cdf` at subnormal `x` were 0 (`bd0` overflowed `k/m`;
  `x/θ` underflowed); `f::cdf` at subnormal or huge `x` lost the tail
  (`d₁·x` under- or overflowed); the beta deep-tail Newton start underflowed
  to `ln 0 = −∞`.

### Fixed — found by `fuzz_parser`

- `7.4**77.4**74` overflowed the stack: the radical normal form rewrote
  `5^(−a/b)` as `5^(−(k+1))·5^((b−s)/b)` even when `5^(k+1)` (k ≈ 10¹⁴⁰)
  cannot fold to a number, and `mul` added the exponents back — an endless
  recursion.  The arena also hashes rationals iteratively now (`Ratio`'s
  `Hash` recurses once per continued-fraction partial quotient).

### Added

- `fuzz/`: `fuzz_numdist`, `fuzz_exact_matrix`, `fuzz_poly`, `fuzz_simplify`,
  `fuzz_integrate` (and `print_expr`, which decodes an input), a shared
  expression generator, and `fuzz/README.md` with the replay loop (build
  once, replay an artifact in ~1 s, 30 s bursts).
- `.github/workflows/fuzz.yml`: nightly (and on-demand) fuzzing, one job per
  target, ten minutes each, the corpus cached between nights, a failing
  input uploaded with its decoded expression.
- `GenPoly::euclidean_prs_until`, `GenPoly::euclidean_prs_normalized`.

## [0.22.2] - 2026-09-22

### Changed

- `Poly::extended_gcd` (and `Ex::poly_gcdex`, the partial-fraction and
  Hermite-reduction steps that call it) runs through the primitive PRS in
  `ℤ[x]` via a new `Field::poly_extended_gcd` hook, as `gcd` has since 0.21:
  remainders are made primitive and the cofactors kept over one integer
  denominator per step, instead of Euclid over ℚ paying a gcd per rational
  operation.  Degree 11 × 12 with 40-digit rational coefficients: 5.15 s →
  0.18 s (release).  The results are the same three polynomials as
  Euclid's (pinned in-crate against the Euclidean reference on 250 random
  and edge-case pairs, and against SymPy `gcdex` in
  `tests/v21/v21_poly_gcdex.rs`); the LP pivot-path baseline and the
  Mathlib-compiled Lean certificate are byte-identical.

## [0.22.1] - 2026-09-22

Fixes the seven known issues 0.22.0 shipped with reproducers for, and a
packaging gap.  No API change.

### Fixed

- `eval_f64` / `evalf` of a factorial with a non-integer argument: `x!` is
  now `Γ(x + 1)` (`(−1/2)! = √π`); it used to be `Unevaluable`.
- One-sided limits of `x!` at its poles: `limit_right(x!, x → −1) = ∞`,
  `limit_left = −∞`, and the signs alternate at `−2, −3, …` (gruntz
  rewrites `x!` to `Γ(x + 1)`); they used to stay unevaluated.
- `from_tree(to_tree(e))` is the identity for `Factorial` and `Binomial`
  (they came back as opaque `factorial(…)` / `binomial(…)` applications
  that no longer evaluated).
- A `physical_constant` whose value is a composite expression (ħ = h/2π)
  evaluates numerically; the value was never visited because the constant
  is an atom to every tree walk.
- `fourier_series`' fallback no longer returns the literal `nan`:
  coefficients go through the definite integrator (one-sided limits at
  `±π`, where tan-half-angle antiderivatives are `zoo`) and, without a
  closed form, stay `DefiniteIntegral` nodes that report
  `has_unevaluated()` and evaluate by quadrature.
- `evalf` decides `=` / `≠` between complex values (equality needs no
  order), so a `Piecewise` guarded by `a ≠ (−4)^(−1/2)` evaluates at a
  numeric `a`; this made the `exp(a·x)` Fourier fallback evaluable.
- The published package includes the book's Markdown sources, so
  `cargo test --doc` works from the crates.io tarball (`src/doctests.rs`
  includes them); only the rendered HTML is excluded.

## [0.22.0] - 2026-09-22

The audit release.  Four independent reviews of 0.21 — a documentation-vs-code
audit, an instrumented coverage run (89.9 % of lines, 93.4 % of functions),
and differential tests of the symbolic core, the polynomial / exact-kernel
layer and the statistics layer against SymPy, SciPy, statsmodels and mpmath
— found wrong answers in `simplify`, `series`, `integrate` and
`partial_fractions`, five defects in the `f64` reference distributions, a
degraded `solve`, and ~100 stale sentences.  All are fixed here, each with a
regression test citing its oracle (`tests/v21/`, 231 tests).  The poly /
exact-kernel layer (863 comparisons) and the data-statistics layer (381
comparisons: tests, intervals, ANOVA, Cox, logit / mnlogit) had no wrong
answers.  The Rust blocks of `README.md` and the book now compile and run as
doctests.  The LP pivot-path baseline and the Mathlib-compiled Lean
certificate are byte-identical to 0.14.0.

### Breaking

- The 0.18 transitional re-exports are removed; use the names' homes
  (unchanged since 0.18):
  - `stats::aggregation::{IntervalMethod, proportion_interval,
    proportion_interval_exact, proportion_interval_symbolic,
    z_for_confidence}` → `stats::estimation`;
  - `stats::hypothesis::{AnovaResult, anova_one_way}` → `stats::anova`,
    `stats::hypothesis::confidence_interval_mean` → `stats::estimation`;
  - `stats::reliability::{KappaCi, cochrans_q, cohen_kappa_ci,
    cohen_kappa_maximum, kappa_ci_from_confusion,
    kappa_maximum_from_confusion, kappa_test, kappa_test_from_confusion}` →
    `stats::agreement`; `{ConcordanceCounts, Dependent, concordance_counts,
    goodman_kruskal_gamma, kendall_tau_c, somers_d}` → `stats::data`;
    `{fisher_z, pearson_ci}` → `stats::estimation`; `{adjusted_residuals,
    chi2_contributions, compare_two_correlations, expected_counts,
    pearson_t_statistic, pearson_test, standardized_residuals}` →
    `stats::hypothesis`.
- The deprecated `stats::hypothesis::two_proportion_z_test` (0.18) is
  removed; the name is `z_test_two_proportions`.
- `numdist::binom::ppf` and `numdist::poisson::ppf` return
  `InvalidArgument` for `n` / `rate` above 2⁵³, where integer quantiles are
  no longer representable (they used to loop forever).

### Fixed — wrong answers

- **`simplify`: `(x^a)^b → x^(a·b)` fired whenever *either* exponent was
  an integer.**  An integer *inner* exponent is exactly the unsafe case:
  `(x²)^(3/2) → x³` (8 vs −8 at x = −2), `sqrt(1/x²) → 1/x`,
  `(x²)^(1/4) → sqrt(x)`, `cbrt(x³) → x`, and even the real constant
  `cbrt(|sin 6|²) → sin(6)^(2/3)` (complex).  The rule now fires iff the
  outer exponent is an integer, the base is known non-negative, or the inner
  exponent is a rational in (−1, 1] — SymPy's condition.  Consequently
  `(x^(1/2))^(1/3)` now simplifies to `x^(1/6)` and `sqrt(x³)` stays as
  written (it used to become `x^(3/2)`, false for x < 0).
- **`series` treated `|g(x)|` as the constant `|g(0)|`**: `series(|x²|)` was
  `0`, `series(cos|x|)` was `1`, `series(e^|x|)` was `1`.  `|g|` with an
  even-order leading term `c·xᵏ` of known sign expands as `±g`; an odd-order
  one has no two-sided expansion and returns the unevaluated `Series` unless
  both one-sided expansions of the whole expression agree.  `series(x^(5/2),
  x, 0, 3)` returned `0`; Puiseux exponents now return unevaluated at every
  order.
- **`integrate`**: `∫ sqrt(x²) dx` was `x²/2` (now `x·|x|/2`); the
  tan-half-angle path applied a constant factor twice (`∫ 3(cos x − 4) sin x`
  had derivative `3f`); `∫ cos x·R(sin x)` and `∫ sin x·R(cos x)` with a
  coefficient on `sin²`/`cos²` gave wrong `atan(3·tan(x/2))` forms (now the
  substitution `u = sin x` / `cos x`: `∫ cos x/(sin²x + 1) = atan(sin x)`);
  `∫ 1/(sin²x + 4)` was wrong; `∫ 1/((x²−4)²+1)` and `∫ ln((x²−4)²+1)`
  emitted `re(…)`/`im(…)` garbage.  Candidate antiderivatives from the
  Risch-rational, partial-fraction and Weierstrass routes are now verified
  (`F′ − f` at up to six rational points, 30 digits) and rejected on
  mismatch; a new exact route integrates biquadratic denominators
  `x⁴ + px² + q`.  `∫ 1/|x|` and `∫ |sin x|` are now unevaluated (they
  were wrong).  A latent infinite recursion in the piecewise-parameter path
  (reachable once a wrong result was no longer accepted) is fixed.
- **`partial_fractions`** returned float-rounded poles as "exact" rationals
  for irreducible cubics (`1/(−91/64·x³ + 3x − 1)` → denominators of
  5·10¹¹, relative error 2.6e-9).  Every `nsimplify`d root, residue and
  quadratic factor is now verified exactly against the denominator, or the
  exact symbolic route is used.
- **`Ex::to_latex` of `Sum` / `Product`** dropped the brace closing the
  subscript (`\sum_{n=1^{\infty} …`).
- **`stats::numdist`**:
  - `t` tails were exactly 0 once `x²` overflowed (|x| > 1.3e154), so for
    `df < 2` every far quantile was clamped to ±1.34e154 (`t::ppf(1e-200, 1)`
    is −3.18e199).  The tail is now computed from `ln(ν/x²)`; quantiles
    beyond `f64::MAX` are `±∞`.
  - Temme's incomplete gamma (a ≥ 10⁶) returned a *negative* tail when
    `erfc` underflowed (`gamma::sf(5.027e7, 5e7, 1) = −6.4e-321`), so
    `chi2::isf`/`gamma::isf` failed below ~1e-306.  Both terms now share one
    exponential scaling (`erfcx`), and the tail is clamped to [0, 1].
  - `norm::cdf(x)` was exactly 0 for x ∈ (−38.47, −37.5); `erfc` now
    continues through the subnormal range.
  - `poisson::cdf(+∞, μ)` was NaN (now 1).
  - `binom::ppf` / `poisson::ppf` hung for `n`, `rate` ≥ 2⁵³ (see Breaking).

### Fixed — degraded answers

- **`Ex::solve` on polynomials** depended on a constant factor: `p` gave
  `[5/2, 7/3, −7/3, 9]` but `4p` gave seven `RootOf`s (the rational-root
  search silently gave up on constant terms above 10⁶).  Polynomials are now
  factored exactly over ℤ first; each irreducible factor is solved once
  (radicals through degree 4, `RootOf` only over an irreducible factor of
  degree ≥ 5); each distinct root is returned once.
- `poly::modpoly`: `PolyIn::roots` over 𝔽₂ returned `[]` for `x² + x`
  (Cantor–Zassenhaus cannot split at p = 2); p = 2 is now evaluated
  directly.

### Added

- `numdist::binom::isf`, `numdist::poisson::isf` (the smallest `k` with
  `sf(k) ≤ q`), completing `{cdf, sf, ppf, isf}` for all eight families.
- `src/doctests.rs`: `README.md` and every book chapter are included as
  doctests (`cargo test --doc -- doctests::`, 233 blocks run); fragments
  were completed with hidden `# ` setup lines (invisible in the rendered
  book), stale examples corrected, and the 10 before/after migration
  listings stay `ignore`.
- `tests/unit/test_no_panics.rs` also ratchets runtime `assert!` /
  `assert_eq!` / `assert_ne!` in library code (`ASSERT_ALLOWLIST`, 82 sites
  in 19 files, each with its reason; the list may only shrink).
- `tests/v21/`: the audit regressions (`apart`, `integrate`, `numdist`,
  `series`, `simplify`, `solve`), every unit-conversion constructor pinned
  to its SI / NIST SP 811 definition (`units`), and tests for public
  functions no test reached before (`coverage`: `Matrix::lll`,
  `QMatrix::{set, get_mut, as_slice}`, every `Outcome` method, `fourier`,
  LaTeX / MathML / tree / compaction of ~45 node kinds).
- `tests/unit/test_size_assertions.rs` pins `SymplexError` at 72 bytes (the
  figure CONTRIBUTING.md quotes).

### Documentation

- README, CONTRIBUTING, `tests/README.md`, the crate docs and the book
  brought up to date: version banners (0.11 / 0.16 / 0.3 → 0.22), test and
  line counts, the 21 test binaries, the architecture tree (the whole
  `domains/stats/` directory and ~20 newer files were missing), the
  no-panics policy stated truthfully (the `assert!` category), fifteen
  continuous families (`FDistribution` was missing), Beta / Student-t CDFs
  are closed-form, polytope volume works in any dimension, five certificate
  provers, the `stats` data modules listed in the README, `cox` and
  `numdist` in the `stats` placement table, the `numdist` algorithm table
  describes the Temme dispatch and a realistic far-tail accuracy (≈ 1e-11
  for shapes ≥ 10⁴).
- `Ex::solve` documents the distinct-roots / factor-first convention.

### Known issues (reproducers in `tests/v21`, `#[ignore = "BUG: …"]`; all fixed in 0.22.1)

- `fourier_series(ln(2 + cos x), x, 2)` returns the literal `nan` without an
  unevaluated marker; `fourier_series` of `exp(a·x)` leaves a `Piecewise`
  that `eval` cannot resolve at a numeric `a`.
- `eval_f64` of the literal `(−1/2)!` is `Unevaluable` (expected √π);
  `limit_right(x!, x → −1)` stays unevaluated (expected ∞).
- `from_tree(to_tree((n+1)!))` yields an opaque `factorial` application.
- A `physical_constant` with a composite value (e.g. ħ = h/2π) is
  `Unevaluable`.
- Not fixed in this release, found by the same audit: three evaluators
  disagree on rational powers of negative numbers (`eval` takes the real
  root for `(−n)^(1/k)`, `evalf` the principal branch, `compile` the real
  root); `ln(exp(x)) → x` and `sqrt(x²) → |x|` fire without a realness
  assumption; `Poly::extended_gcd` does not use the fast gcd path.

## [0.21.0] - 2026-09-22

The consolidation release.  Three surveys catalogued every type, trait and
algorithm the crate had written more than once; this release merges them
into single shared versions — one `f64` linear-algebra kernel, one
polynomial gcd path, one RNG, one budget, one binomial, one special-function
registry, one numeric reference-distribution kernel — and gives the
symbolic `Matrix` the exact fast tier `Poly` already had.  Fifteen
measured speed-ups, from 6× to 1 000×; no numeric result changed; the LP
pivot-path baseline and the Mathlib-compiled Lean certificate are
byte-identical to 0.14.0.  ~10 900 lines added, ~5 800 removed.

### Breaking

- `exact_matrix::ExactScalar` (sealed; implemented only by `BigInt` and `Q`)
  is now a thin supertrait `Sealed + Ring + IntegralCoeff + Ord + Hash +
  Display + Signed`; its `add_ref`/`sub_ref`/`mul_ref`/`from_i64` are the
  `poly::traits::Ring`/`IntegralCoeff` methods of the same meaning.
- `stats::common`'s numeric Student-t helpers lost their unused `ctx`
  (`t_two_sided(op, df, confidence)`, `student_t_quantile_f64(op, df, p)`);
  they are `pub(crate)`, listed for completeness.
- `Matrix::as_qmatrix()` (`pub(crate)`) returns `Option<&QMatrix>` from a
  cache instead of a fresh `Option<QMatrix>`.
- `MultiPoly::mul`/`pow` assert on `u32` exponent overflow (previously a
  debug-only overflow); `try_mul`/`try_pow` return `None`.
- The homogeneous-tuple ratchet counts *any* repeated element type;
  `stats::Rng` is now a re-export of `base::rng::SplitMix64` (same path,
  same methods, bit-identical streams).

### Added — shared kernels (each replaces the copies named)

- **`base::dense_f64`** (crate-private): flat row-major `f64` Cholesky
  (`cholesky`, `cholesky_solve`, `spd_inverse`, `quadratic_form`,
  `congruence_inverse`, `solve_spd_regularised`), cyclic Jacobi `sym_eigen`
  with `EigenTol::{RelativeFrobenius, Absolute}` and `OnExhaust::{Error,
  Accept}`, `solve_partial_pivot`, `lstsq_householder`.  Replaces four
  Cholesky copies (`regression`, `cox`, `multivariate`, `sos`), two Jacobi
  copies, four dense solvers (`heurisch` moved from normal equations to
  Householder QR — no result changed).  `stats::common` gains `norm_cdf`/
  `norm_sf`/`norm_pdf`/`normal_two_sided`/`wald_summary` (five normal-CDF
  wrappers and two inlined Wald blocks gone).
- **`Field::poly_gcd` hook** in `poly::traits`, implemented for `Q` by the
  ℤ[x] primitive PRS (`poly::zpoly::gcd_via_z`): every `Poly::gcd`, `square_free_part`,
  `squarefree_factors`, `is_squarefree` — 17 call sites in `apart`, `gosper`,
  Risch, canonicalisation, `polybridge`, `ratfn` — is on the fast path with
  no call-site change.  Degree-30 gcd with a degree-10 common factor:
  349 ms → 20 ms.  `sturm::square_free_part` deleted.
- **`poly::zpoly`**: `ZPoly<O>` (common-denominator integer form, moved from
  `poly_ex` and made generic over the monomial order) now backs
  `MultiPoly::mul` (11.2 ms → 2.4 ms on 35×35 terms), new `MultiPoly::pow`
  (repeated squaring) and `eval` (14 ms → 0.8 ms); the integer-scaling
  helpers of `dense`, `multipoly`, `sturm`, `poly_ex` are one set.
- **`poly::interp`**: Newton divided-difference interpolation (`O(n²)`)
  replacing four `O(n³)` Lagrange builders; `Ex::poly_interpolate` through
  31 points 627 ms → 52 ms.  One `cauchy_bound`; `bigint_to_bigfloat`/
  `ratio_to_bigfloat` in `base::numeric` replace three identical copies;
  `ratio_to_f64` replaces `to_string().parse()` in `apart`, `evalf`,
  `algebraic`.
- **`base::rng`**: `SplitMix64` and `XorShift64Star` replace three and two
  copies (`stats::sample`, `optimize`, `expr_ops`; `ntheory`,
  `factor_zassenhaus`); the first ten outputs from seed 42 are pinned so the
  streams can never drift.  `shuffle` replaces two Fisher–Yates copies.
- **`base::budget`**: `Budget`/`BudgetHit`/`deadline_from`/`deadline_passed`
  moved from `linprog` (re-exported there and at the crate root); `Budget`
  gains `time_limit`, `with_max_steps`, `unlimited`, `exhausted`;
  `SosOpts`/`PolyhedronOpts` route their deadlines through it and expose
  `budget()`/`with_budget()`.  `EXPRESSION_BUDGET` lives in `base::config`
  (removing an allowlisted upward layering edge).
- **`base::combinatorics`**: `factorial` (binary splitting), `binomial`,
  `multinomial` replace fourteen copies (`fu::binomial_coeff` was `i64` and
  overflowed at `n ≈ 66`); `eval`'s negative-`n` guard preserved.
- **`Extended<T>` adopted** by `sets::Pos`/`Piece`, `limit::Ext`,
  `definite::LimVal`; `Ratio<BigInt>` is spelled `Q` throughout.
- **`regression::LikelihoodFit`** (`log_likelihood`, `null_log_likelihood`,
  `n_params`, `nobs`, `df_model` → provided `aic`, `bic`, `llr`,
  `pseudo_r_squared`, `llr_test`) and **`WaldFit`** (`coefficients`,
  `standard_errors` → `z_values`, `p_values`, `conf_int`) for `Logit`,
  `MnLogit`, `OrderedLogit`, `CoxModel`: sixteen method bodies deleted,
  `CoxModel::bic` added (`−2ℓ + p·ln n_events`, R's `BIC(coxph)`).  One
  `family_boilerplate!` macro; `Support::accumulate`,
  `Distribution::mass_below` centralise the continuous/lattice decisions.
- **`evalf_f64`/`evalf_complex64`**: `Ex::eval_f64` rounds the 128-bit
  result directly (the old decimal-string route was *less* accurate: up to
  4 ulp) and a per-thread constants cache stops recomputing π/ln 2 per call
  — `sin(1) + exp(2)` × 10 000: 7.3 s → 1.2 s.  No test value changed.
  `optimize::grow_bracket` and `partition_point_by` replace five
  bracket-doubling loops, two fixed 200-step bisections and three hand-rolled
  integer searches.  `base::graph::strongly_connected_components` (Tarjan)
  replaces `MarkovChain`'s Warshall reachability, whose classes are now
  cached (seven methods recomputed them).
- **`base::libfn::LibFn`**: the 50 special functions as an enum with
  `name`, `from_name`, `arity`; `eval`, `evalf`, `diff`, `latex`, `mathml`,
  `codegen`, `codegen_c`, `lambdify`, `codegen_py` and `parse` match on it
  exhaustively, so adding a function is a compile error in every printer
  instead of a runtime `unsupported`.  This surfaced that **C code
  generation lacked `erfinv`/`erfcinv`** (added, verified against
  `scipy.special.erfinv`), that `mathml` rendered only the Bessel family by
  name, and that `codegen_py` refused every special function (its refusal
  now cites the `scipy.special` routine).  The parser accepts every
  registry function at its arity.  `SymbolId` numbering is unchanged
  (names are resolved from text, not pre-interned).
- **`Matrix` exact tier, stage 1**: `QMatrix::char_poly_coeffs` (Berkowitz
  on the escalating kernel), `QMatrix::lu` (fraction-free), fraction-free
  `QMatrix::matmul`; `Matrix::{char_poly_coeffs, matmul, trace, lu}` take
  the exact path when every entry is rational and the decision is cached
  (`OnceLock`) instead of rescanned per call.  Rational 8×8 `char_poly`
  9.8 ms → 1.0 ms, 20×20 `matmul` 43 ms → 3.4 ms, 15×15 `lu` 25 ms → 2.7 ms;
  results are the identical arena nodes.  (Stage 2 — storing the tier
  instead of caching it — is blocked on `get_mut`/`IndexMut` needing an
  unreachable arm; documented in the source.)
- **ℤ[x] and 𝔽ₚ[x] on the generic polynomial**: `Ring + EuclideanDomain +
  IntegralCoeff for BigInt`, so `GenPoly<BigInt>` replaces the hand-rolled
  `Vec<BigInt>` helpers in the Zassenhaus factoriser; **`poly::modpoly`**
  (`RingOps` value-level ring, `Fp64`, `PolyIn<R>` with `div_rem`, `gcd`,
  `extended_gcd`, `powmod`, `roots`, …) replaces both hand-rolled 𝔽ₚ[x]
  copies (`factor_zassenhaus`, `ntheory`).  Factoring timings unchanged to
  within noise (debug and release, 16 polynomials up to `x¹⁰⁵ − 1`).
- **`stats::numdist`** — the `f64` reference-distribution kernel:
  `betainc_regularized_f64` (the full TOMS 708 dispatch: `bpser`, `bup`,
  `bgrat`, `bfrac`, `basym`), `gammainc_{lower,upper}_regularized_f64`
  (series / Lentz continued fraction, and **Temme's uniform asymptotic
  expansion** for `a ≥ 10⁶` within 40σ of the mean — DLMF 8.12.3–8.12.10
  with the `c₀, c₁` Taylor series of 8.12.12–8.12.14; verified against
  50-digit quadrature of the density, worst relative error `9·10⁻¹³` at
  `a = 10⁹`), and `norm`/`t`/`chi2`/`f`/`beta`/`gamma`/`binom`/`poisson`
  `{cdf, sf, ppf, isf}`.  Numeric quantile routes switched:
  `student_t(10).quantile_f64(0.975)` 670 ms → well under a millisecond,
  `confidence_interval_mean` on 20 points 407 ms → microseconds; the exact
  `Ex` CDFs are untouched and remain what `cdf()`/`p_value` return.  While
  writing the reference grid: **scipy 1.18's `gammaincinv(5·10⁷, 10⁻¹⁰)` is
  18 % off** (the mass below its answer is `1.18·10⁻¹⁰`); the crate's value
  carries `9.99999999995·10⁻¹¹`.

### Fixed

- `DivRem` over 𝔽ₚ: a `debug_assert!` contradicted the documented `(0, self)`
  contract for a zero divisor; removed.
- Two test oracles had used the composite `7 000 021 = 7 · 1 000 003` as a
  "prime" (`sympy.polynomial_congruence` happily works modulo composites);
  replaced by the prime `7 000 009`.

### Changed

- `scripts/gate.sh` honours `GATE_LOG_DIR` (the sandbox may forbid `/tmp`).

## [0.20.0] - 2026-09-21

Multinomial and ordinal logistic regression, Bayesian rater models (MAP
Dawid–Skene, MACE), and the exact linear-algebra kernel shared between the
matrices and the LP solver — with width escalation (`i64 → i128 → 256-bit
→ BigInt`) now available to `QMatrix`: `rref` on a 40×48 matrix is 4.7×
faster, results identical.  Additive except the `i128` verification below.
LP pivot paths and Lean certificates are byte-identical.

### Added

- **`regression::mnlogit`** — multinomial logit (reference category 0,
  Newton–Raphson on the full `(k−1)·p` vector with the exact block Hessian,
  step-halving, separation named by category and covariate).  `MnLogit`
  with `coefficients`/`standard_errors`/`z_values`/`p_values` as
  `[category−1][param]`, `cov_params`, `log_likelihood`,
  `null_log_likelihood`, `pseudo_r_squared`, `predict_proba`, `predict`,
  `relative_risk_ratios`, `conf_int`, `llr`/`llr_test`, `aic`, `bic`.
- **`regression::ologit`** — proportional-odds (cumulative-link) logit
  `P(Y ≤ j | x) = σ(θ_j − xβ)` with the *actual* thresholds reported
  (statsmodels' `OrderedModel` reports `θ₁` and log-differences; the
  transform is verified in the tests and standard errors are moved by the
  delta method), `OrderedLogit` with `thresholds`, `coefficients`,
  `cumulative_proba`, `predict_proba`, `predict`, `odds_ratios`,
  `conf_int`, `llr_test`, `aic`, `bic`.  34 tests against `statsmodels`
  (Newton fits at `tol = 1e-12`) and a 40-digit mpmath Hessian.
- **`aggregation::dawid_skene_map`** with `DawidSkenePriors` (Dirichlet
  priors on class prevalence and on the shared confusion rows; posterior-mode
  M-step; all-ones priors reproduce `dawid_skene` bit for bit) and
  **`aggregation::mace`** (Hovy et al. 2013: each rater copies the truth
  with competence `θ_r` or spams from `ξ_r`; `MaceOpts`, `MaceInit`,
  `Mace { posteriors, competence, spam_distribution, log_likelihood, … }`).
  On a 200-item synthetic table MACE labels 199/200 correctly against
  majority vote's 164/200.  Also `rater_confusion_from_gold` (exact
  per-rater confusion against gold) and `posterior_entropy` (bits, to rank
  items by uncertainty).
- **`markov`**: `impl Display for MarkovChain` (rows of exact rationals,
  labelled when labels exist) and `limiting_distribution()` (`Some(π)` iff
  the chain is irreducible and aperiodic).
- **`domains::exact_kernel`** (crate-private): the `Cell` trait (`i64`,
  `i128`, 256-bit, `BigInt`), the single-pivot fraction-free row update,
  a resumable Gauss–Jordan `Elimination` and `Bareiss` determinant shared
  by `exact_matrix`, `polytope` and `linprog`'s tableau.  `QMatrix::{rref,
  rank, det, inv, solve, nullspace, …}` start in `i64` cells and escalate
  on overflow, converting the pre-overflow state instead of restarting:
  `qmatrix/rref/40` 6.05 ms → 1.28 ms, `det/40` 2.1 ms → 0.26 ms,
  `inv/40` 12.5 ms → 4.6 ms.

### Changed

- The fraction-free kernel's exactness check runs in **release** builds
  (was `debug_assert!`): every exact division is verified (`BigInt`: the
  remainder of the `div_rem` already computed; fixed-width cells: a
  checking multiply).  For `i128` cells that adds a 256-bit verification
  multiply: `+3 %` on `rref/20`, `+29 %` on an `i128`-bound LP
  (`linprog/maximize/20x50`), `+3–4 %` on the certificate tree build.  An
  inexact division is now `ComputationFailed("internal invariant
violated…")` on the fallible operations and a logged fall-back to plain
  rational Gauss–Jordan on the infallible ones — never a wrong number.

## [0.19.0] - 2026-09-21

Cox proportional hazards (`stats::cox`), an exact fast path inside `Poly`
(5–50× on rational-coefficient arithmetic, byte-identical output), and the
last items from the verification passes: `fisher_exact` on large tables,
`usize` overflow in rank statistics, sticky sequential decisions.  LP pivot
paths and Lean certificates are byte-identical.

### Breaking

- **`Sprt` decisions are sticky**: once `AcceptH0`/`AcceptH1` is reached,
  `update`/`observe`/`decision` keep returning it (observations are still
  recorded); `reset()` clears.  New `is_decided()`, `stopped_at()`.
  Previously a later observation could pull the test back to `Continue`.
- **`fisher_exact` above `FISHER_EXACT_NUMERIC_THRESHOLD` (2 000 support
  points)** returns a numeric p-value (`ctx.from_f64`, dyadic-exact;
  `exp(ln p)` below `10⁻³⁰⁸` so `p_value_log10` stays informative) computed
  by an exact-ratio walk of the hypergeometric pmf from its mode; below the
  threshold the p-value is the exact rational as before.  Tables with cells
  in the `10⁶–10⁹` range that used to take minutes take `< 2 ms`; agreement
  with `scipy.stats.fisher_exact` is `≤ 10⁻⁹` relative (mpmath agrees with
  us to `10⁻¹³`; scipy's Boost CDF is the one `2.6·10⁻¹⁰` off on the
  million-count table).
- `mann_whitney_u`/`wilcoxon_signed_rank` exact frequency tables return
  `InvalidArgument` instead of overflowing when `n₁n₂ + 1` does not fit
  (`> 10¹⁸` observations — unreachable in practice, but now an error).

### Added

- **`stats::cox`** — `cox_ph(obs, x, &CoxOpts)` and
  `cox_ph_stratified(obs, x, strata, &CoxOpts)` (Newton–Raphson on the
  partial likelihood, `Ties::{Efron, Breslow}`, step-halving, monotone
  likelihood detected and named); `CoxModel` with `coefficients`,
  `hazard_ratios`, `standard_errors`, `z_values`, `p_values`, `conf_int` /
  `hazard_ratio_conf_int`, `log_likelihood`, `null_log_likelihood`,
  `llr_test`/`wald_test`/`score_test` (χ² `TestResult`s), `aic`,
  **`concordance`** (Harrell's C, exact rational over the usable pairs),
  `baseline_hazard` (Breslow), `predict_partial_hazard`,
  `linear_predictors`, `schoenfeld_residuals`, `martingale_residuals`,
  `cov_params`.  39 tests against `statsmodels.duration.PHReg` (Efron and
  Breslow, ties, censoring, strata, the Gehan–Freireich data); the score
  test of a single binary covariate equals the log-rank statistic.  Book:
  "Survival regression" in the statistics chapter.
- `hypothesis::tie_term`, `FISHER_EXACT_NUMERIC_THRESHOLD`;
  `KaplanMeier::{censoring_times, censored_at, quantile_strict}`;
  `Observation::{try_from_i64, try_from_q}` (the infallible `from_*` zip to
  the shorter slice, now documented).
- `Distribution::quantile_f64` on a lattice family without a closed CDF
  walks the pmf (`negative_binomial(3/2, 1/3).quantile_f64(0.9)`: 4 s →
  3 ms).

### Changed / performance

- **`Poly` exact fast path.**  When every coefficient is a rational
  literal, `Poly` now stores a `MultiPoly<Lex>` and runs `add`/`sub`/`mul`/
  `pow`/`derivative`/`eval`/`content_and_primitive`/`monic` on it through
  a common-denominator integer form, materialising the `Ex` view lazily;
  `Poly::new` reads expanded input and simple trees without the arena.
  Ordering, `Display` and every `terms()` result are unchanged (the
  Lex-not-GrevLex fact is pinned as a test).  Debug timings:
  `(x+y+z+1)^12` 45 ms → 7 ms, dense degree-30 product 43 ms → 3 ms,
  `eval` 30 ms → 0.6 ms, 1 000 `Poly::new` 50 ms → 4 ms.
- `fisher_exact`'s exact path stops recomputing two `O(x)` binomials per
  support point (2 000 points: 10 s → 25 ms, values identical).
- Tie terms (`t³ − t`, `n(n+1)(2n+1)`), `n₁n₂` products and
  `kappa_from_confusion`'s `row·col` are computed in `Q`, not `usize`.

## [0.18.0] - 2026-09-21

The statistics module gets one rule per sub-module for what lives where,
one rule for when a function takes a `Context`, one type for counts, one
wording for every level check — answering a user's "inconsistency in where
functions live and what types they expect".  Every moved item keeps a
documented re-export at its old path for this release.  Also: samplers
for the eight families that had none, and exact `RootOf` roots at degree
60 in seconds instead of `None`.  LP pivot paths and Lean certificates are
byte-identical.

### Breaking

*Where things live* (old path still works via a `pub use` marked "moved
in 0.18; kept for one release"):

| moved | to |
|---|---|
| `hypothesis::{anova_one_way, AnovaResult}` | `anova` |
| `hypothesis::confidence_interval_mean` | `estimation` |
| `reliability::{cohen_kappa_ci, kappa_ci_from_confusion, KappaCi, kappa_test, kappa_test_from_confusion, cohen_kappa_maximum, kappa_maximum_from_confusion, cochrans_q}` | `agreement` |
| `reliability::{pearson_test, pearson_t_statistic, compare_two_correlations, expected_counts, chi2_contributions, standardized_residuals, adjusted_residuals}` | `hypothesis` |
| `reliability::{pearson_ci, fisher_z}` | `estimation` |
| `reliability::{concordance_counts, ConcordanceCounts, goodman_kruskal_gamma, somers_d, Dependent, kendall_tau_c}` | `data` |
| `aggregation::{proportion_interval, IntervalMethod, proportion_interval_symbolic, proportion_interval_exact, z_for_confidence}` | `estimation` |

The rules, now in each module's docs: **`data`** describes a sample or the
association of two without inference; **`estimation`** estimates a
parameter (point or interval); **`hypothesis`** tests, effect sizes,
multiplicity, resampling, power, contingency-table tools; **`anova`** every
ANOVA and post-hoc; **`agreement`** every inter-rater statistic including
its inference; **`reliability`** scale reliability and item analysis only;
**`aggregation`** combines raters' labels or scores a rater.

*`ctx` iff the result contains an `Ex`* — dropped from
`confidence_interval_mean`, `confidence_interval_mean_z`,
`Ols::{conf_int, confidence_interval_mean_response, prediction_interval}`
(all return `Interval<f64>`) and from `reliability::spearman_brown(r, k)`
(uses `r.context()`).

*Counts are `usize`* — `estimation` used `u64`: `fit_binomial_p(ctx, n:
usize, …)`, `FamilyKind::Binomial { n: usize }`, `beta_binomial_posterior(
ctx, prior_alpha, prior_beta, successes: usize, failures: usize)`,
`posterior_predictive_beta_binomial(ctx, prior_alpha, prior_beta, n:
usize)`, `gamma_poisson_posterior`/`dirichlet_posterior_alphas`/
`dirichlet_multinomial_posterior(…, &[usize])`.  (The Beta shapes are named
`prior_alpha`/`prior_beta` so `alpha` means a level everywhere.)

*Parameters are borrowed* — `Sprt::bernoulli(p0: &Q, p1: &Q, …)`,
`Sprt::normal_mean(mu0: &Q, mu1: &Q, sigma: &Q, …)`, `Sprt::observe(x: &Q)`.

*Names* — `two_proportion_z_test` → `z_test_two_proportions` (deprecated
forwarding function kept).

*Errors* — `estimation`, `information`, `multivariate`, `sequential`,
`survival`, `data`, `markov` errors name the raising function (was a
module-wide `"stats::estimation"`); every level check says
"`confidence`/`alpha` must lie strictly between 0 and 1, got …".

*`RootOf` may now be reducible-squarefree*: when the ℤ-factorisation is
not certified within budget, `Ex::real_roots`/`root_of` name the root on
the square-free factor instead of returning `None`; evaluation is exact,
but two `RootOf`s of the same number may compare unequal (documented on
`real_roots`).

### Added

- **Samplers** for `Gamma` (Marsaglia–Tsang, with the `k < 1` boost),
  `ChiSquared`, `Beta` (gamma ratio), `StudentT`, `FDistribution`,
  `Poisson` (Knuth below `λ = 30`, Hörmann's PTRS above), `Geometric`,
  `NegativeBinomial` (Poisson–Gamma mixture, any rational `r`).  18 tests
  (`tests/v18/v18_samplers.rs`): moments, support, pmf at the mode, KS
  distance, reproducibility; a 400 000-draw χ² goodness-of-fit sweep found
  no bias.
- `hypothesis::counts_usize(&[Vec<usize>]) -> Vec<Vec<Q>>` so
  `confusion_matrix → chi_square_independence` composes.
- `stats::common` (crate-private): one copy each of `χ²`/`F`/`t`/normal
  tails, level checks, exact conversions — replacing three copies of
  `f_sf`, `chi_squared_sf`, `norm_isf`, `check_unit_open` across modules.

### Fixed / performance

- **`root_of` at degree ≥ 40 returned `None`** after 9 s: the Aberth
  iteration that indexes a `RootOf` started every guess on the Cauchy circle
  (radius `6·10⁷` for a binomial-tail polynomial whose roots lie in
  `|z| < 1.5`) and had not converged after 200 steps.  Starts are now
  Bini's Newton-polygon circles (MPSolve's initialisation); the Sturm chain
  and its sign evaluations run on integer-scaled polynomials (primitive
  PRS, integer Horner); Yun's square-free decomposition uses a gcd over
  ℤ.  Degree 40: `real_roots_isolate` 16.9 s → 0.1 s, `root_of` `None`
  → 1.1 s; degree 60: ~160 s → 3.4 s; random degree 30 `root_of` 6.0 s →
  0.25 s.  Values agree with `scipy.stats.beta.ppf` to 1e-16.
- `nroots` snaps a real part below the iteration's own tolerance to exactly
  `0.0` (`x² + 1` gives `±i`, not `−7.7·10⁻⁹³ + i`); genuinely tiny roots
  (`x² − 10⁻⁴⁰`) are untouched.
- `bigint_to_bigfloat` was lossy beyond `i128`; now exact.

## [0.17.2] - 2026-09-21

Two additions prompted by user feedback on the statistics API.  Additive.

### Added

- **Tiny p-values.**  A `χ²` of 12 800 has `p ≈ 2.3·10⁻²⁷⁸²`; `p_value_f64()`
  returned `0.0` (below `f64::MIN_POSITIVE`) although the exact expression
  `uppergamma(1/2, 6400)/Γ(1/2)` retained it.  New trait
  **`stats::PValue`** — `p_value_ex`, `p_value_f64`, **`p_value_log10`**
  (`−2781.636…` for that case), `p_value_ln`, `p_value_decimal(digits)`
  (`"2.3100265595063985852e-2782"`) — implemented for `TestResult`,
  `ChiSquareResult`, `AnovaResult`, `Mauchly`, `RepeatedMeasuresAnova`
  (plus `p_value_gg_log10`/`p_value_hf_log10`), with inherent methods on
  each and on `AnovaRow`; `Ols::p_values_log10`.  Evaluation runs in
  arbitrary precision internally, so the logarithm never underflows.  Book:
  "Tiny p-values" in the statistics chapter.
- **Exact intervals.**  `aggregation::z_for_confidence(ctx, &Q) -> Ex`
  (`√2·erfinv(c)`), `proportion_interval_symbolic(ctx, k, n, z: &Ex,
  method) -> Interval<Ex>` (Wald / Wilson / Agresti–Coull as closed forms
  in any `z`, unclipped) and **`proportion_interval_exact(ctx, k, n,
  confidence: &Q, method) -> Interval<Ex>`** — for Clopper–Pearson the
  endpoints are the roots in `(0, 1)` of the degree-`n` binomial-tail
  polynomials, certified unique by Sturm counting and returned as `RootOf`
  (a rational when it is one), evaluable to any precision
  (`eval_decimal(30)` agrees with mpmath to 25+ digits).  Documented limit:
  exact but `O(n)`-degree root isolation; practical up to `n ≈ 30`.
  `estimation::confidence_interval_mean_z_symbolic` / `_exact` likewise
  (`x̄ ± z·σ/√n` exact).  No exact Student-t quantile exists in the crate, so
  the t-based interval has no exact twin yet.  Book: "Exact intervals" in
  the response-analysis chapter.

## [0.17.1] - 2026-09-21

An independent verification pass over the whole of `symplex::stats`: 200 new
tests on fresh data with every reference value from scipy, statsmodels,
pingouin, `krippendorff` or `Fraction` arithmetic (`tests/v17/v17_audit_*.rs`),
re-running the oracle behind ~200 quoted doc numbers, and probing every
documented edge case.  Twenty bugs found and fixed; no API changed.

### Fixed

*Wrong values (highest severity first):*

- **`Truncated` of a lattice family** (Die, Poisson, Geometric, Bernoulli
  with a closed CDF) excluded the atom at the lower end: `die(6)` truncated
  to `[3, ∞)` had `cdf(3) = 0`, `quantile(1/4) = 4`, and its **sampler never
  drew a 3** (sample mean 5.49 vs 4.5); zero-truncated Poisson `cdf(2)` was
  half its value.  `mass_below` now subtracts `F(lo − 1)`.
- **`Transformed` by an even power** summed the `f_X(−√y)` branch even when
  `−√y` lies outside the support: `exponential(2)` squared had
  `P(Y < 1) = e² − e⁻² > 1`; `uniform(1, 3)²` had a doubled density.  One
  branch on a one-sided support, both on a symmetric one, `NotImplemented`
  for an asymmetric straddling support.
- **Decreasing `Affine` of a lattice family**: `cdf` used `1 − F(x − 1)`
  instead of `1 − F(⌈x⌉ − 1)` (`die(6).affine(−1, 7).cdf(7/2)` was `2/3`, not
  `1/2`); the reflected `quantile` was off by one lattice step where `F`
  hits `1 − p` exactly (now `None`, so the numeric route decides).
- **`Support::intersect` of a `Finite` table** lattice-normalised the region
  before testing listed values: `P(1 < X ≤ 5/2)` on `{1, 5/2, 3}` was `0`,
  not `1/3`.  Points are now tested against the raw piece (openness
  semantics unchanged).
- **Yates' continuity correction** (`chi_square_independence(…, true)`)
  shifted `|O − E|` by ½ even when `|O − E| < ½`, so `[[3, 3], [3, 4]]` gave
  `13/144` where scipy ≥ 1.7 and R give `0`; the shift is now
  `min(½, |O − E|)` and the doc no longer claims otherwise.
- **`operating_characteristic_bernoulli` / `expected_sample_size_bernoulli`
  at `p ∈ {0, 1}`** returned `NaN` (Wald's `h` root is at `±∞` there; the
  bracketing loop overflowed).  Both now return the limits, continuous with
  `p = 1 − 10⁻⁹`.
- **`studentized_range_cdf` for huge `df`** lost accuracy from `df ≈ 10⁸`
  (`1.2·10⁻⁷`) to garbage at `10¹⁵` (`1.0`) through catastrophic
  cancellation of three `O(ν)` terms; they are now cancelled analytically.
  Worst error over a 270-point scipy grid: `5·10⁻¹¹`.  Tukey p-values with
  very large `N` were affected.
- **Clopper–Pearson upper limit** at small `α` (`0.999` confidence) was off
  by `4·10⁻¹²`: `P(X ≤ k)` was formed as `1 − P(X ≥ k+1)`; the lower tail is
  now summed directly.
- **`Triangular` with the mode at an endpoint** (`c = a` or `c = b`,
  documented as allowed) divided by zero in the density, CDF, quantile and
  MGF; degenerate-mode branches added, `raw_moment` falls back to exact
  integration.
- **`log_normal(0, 1).cdf(0)`** (and `P(X ≤ 0)`, and `Truncated` CDFs at the
  support's own lower end) returned an unevaluable `erf(√2·ln 0)`; the
  closed forms are no longer called *at* the lower end.
- **`Mixture` quantiles**: two normals gave "unsupported support shape"
  (`ℝ ∪ ℝ`); two tables sharing an atom double-counted it
  (`quantile_f64(0.9) = 2`, want `3`).
- **`quantile_f64` on a lattice with `F(lo) ≥ p`** (`poisson(2).quantile_f64
  (0.1)`) failed Brent's sign test; returns `lo`.
- **`data::to_f64`** returned `NaN` when numerator and denominator each
  exceeded `f64::MAX` (`inf/inf`); uses `Ratio::to_f64`.
- **`maximum_of(exponential(λ), 2).mean()`** stayed an unevaluated
  `Integral`; `integrate_over` retries with the expanded integrand.

*Panics in library code (the crate promises none):*

- **`phi_coefficient`** and **`odds_ratio` / `fisher_exact`** multiplied
  table margins in `usize` — overflow (debug panic, release wrap) from
  margins around `2·10⁵` / cells around `5·10⁹`.  Products are now `Q`.

*Validation and small fixes:*

- `binomial(5, 1/3).affine(1, 1/2)` was accepted (support `ℤ + ½`); a
  non-integer numeric intercept on a lattice family is `InvalidArgument`.
- `die(6).transformed(x, 2x)` refused the affine route without trying the
  finite enumeration; it now falls through.
- `transformed(x, x³)` (documented as recognised) was refused because
  `solve` listed the complex cube roots; branches containing `I` are dropped.
- Doc citations corrected: `quantile_f64` quoted `t.ppf(0.975, 5)` with a
  wrong 11th digit; `KaplanMeier::quantile` cited statsmodels' strict-`<`
  quantile while implementing R's `≤` (now stated).

### Known limits found (not changed)

- `fisher_exact` enumerates the hypergeometric support with `BigInt`
  binomials: cells in the `10⁶–10⁹` range do not error, they take minutes.
- `kruskal_wallis`/`friedman`/`wilcoxon` tie terms and `kappa_from_confusion`
  products are still `usize` — safe below ~2.6·10⁶ observations.
- `Sprt` decisions are not sticky: `update` after `AcceptH1` may return
  `Continue`.  `LifeTableRow.censored` records only censorings that
  coincide with an event time.  `quantile_f64` on `NegativeBinomial` with a
  rational `r` takes ~4 s (Brent on a symbolic `Sum`).  No samplers for
  Gamma/Beta/χ²/t/F/Poisson/Geometric/NegBin.  "Clopper–Pearson contains
  Wilson" is not an invariant at 99 %.

## [0.17.0] - 2026-09-21

Factorial and repeated-measures ANOVA with post-hoc tests (`stats::anova`),
complex `f64` values as `num_complex::Complex64` instead of `(re, im)`
pairs, one `Extended<T>` for "a value or `±∞`", and two `simplify` fixes
the new work exposed: a multiple-angle expansion that was exponential in
`n`, and a Fu transform that produced a *wrong value* on a rotation-matrix
entry.  LP pivot paths and Lean certificates are byte-identical.

### Breaking

- **Complex `f64` values are `Complex64`** (`num_complex`, re-exported at
  the crate root and as `prelude::Complex64`): `Ex::eval_complex64 ->
  Result<Complex64, _>`, `Ex::nroots` and `Poly::nroots -> Result<Vec<Complex64>,
  _>` (were `(f64, f64)` pairs).  `.re`/`.im` replace `.0`/`.1`; you also
  get `.norm()`, `.arg()` and arithmetic.  `Ex::polar -> Polar { modulus,
  argument }` (was `(Ex, Ex)`).  `as_real_imag -> (Ex, Ex)` is unchanged
  (symbolic parts).
- New dependency `num-complex 0.4` (pure Rust, `MIT OR Apache-2.0`, part of
  the `num` family already used; builds for `wasm32`).

### Added

- **`stats::anova`** — `anova_two_way` / `anova_two_way_with(ss_type)` on a
  `TwoWayData` (`from_cells`, `from_i64`, `from_long(&[Observation { a, b,
  y }])`): rows for factor A, factor B, interaction, residual and total
  (`AnovaRow { source, ss, df, ms, f, p_value, eta_squared,
  partial_eta_squared }`), exact sums of squares for balanced and
  unbalanced designs with **Type I, II and III** (sum-to-zero contrasts)
  sums of squares matching `statsmodels.anova_lm(typ=…)`;
  `anova_repeated_measures(subjects_by_condition)` with exact
  `F`, **Greenhouse–Geisser and Huynh–Feldt ε** (exact rationals from the
  double-centred covariance), corrected p-values and **Mauchly's W** (exact,
  with Box's χ² approximation); `studentized_range_cdf/sf/quantile`
  (numerical, to `scipy.stats.studentized_range` at ~1e–14);
  **`tukey_hsd`** (`PairwiseComparison { i, j, diff, se, statistic, p_adj,
  ci: Interval<f64> }`) and `pairwise_t_tests` with `Adjustment::{Bonferroni,
  Holm}`.  36 oracle-cited tests (`tests/v17/`); the book's statistics
  chapter gained both examples.
- **`Extended<T>`** (`base::extended`, crate root and prelude): `NegInf |
  Finite(T) | PosInf` with the right `PartialOrd`/`Ord`, `is_finite`,
  `finite`, `into_finite`, `map`, `as_ref`, `Neg`, `from_f64`, `Display`
  (`-∞`/`∞`).  `Interval<Extended<T>>` is the honest spelling of an
  unbounded interval (`Interval::right_open(Finite(0), PosInf).contains(&…)`
  is correct where `Interval<Option<T>>` was not); `is_bounded()` on it.
  Replaces the private `Endpoint`, `Bound` and `EndVal` enums.
- `expr_complex::Polar { modulus, argument }`.

### Fixed

- **`simplify` returned a wrong value.**  Fu's TR10i (the inverse addition
  formulas) picked two trig factors out of a *longer* product and dropped
  the rest: `sin(c)·cos(a)·cos(b) + sin(a)·sin(b)` became `cos(a − b)`.  A
  numeric Euler rotation's `RᵀR` entry simplified to `0.78`.  The transform
  now requires the term to be exactly `coeff·trig·trig`.  (Latent since Fu
  was added; it surfaced because the measure fix below made that candidate
  win.)
- **`simplify(sin(n·x))` was exponential in `n`.**  `expand_trig` expanded
  `sin(nx)` by the addition formula recursively without collecting — `2ⁿ`
  terms, a 143 KB expression for `sin(14x)` and minutes for `sin(20x)`; the
  `simplify_idempotent` property test found it.  It now uses the De Moivre
  closed form (`⌈n/2⌉` terms): `simplify(sin(20x))` takes 44 ms instead
  of minutes.
- Fu's `L` measure counted trig *nodes* in the shared-DAG arena rather than
  *occurrences*, so `16cos⁷x − 24cos⁵x + 10cos³x − cos x` scored as one trig
  function; it now counts with multiplicity (SymPy's definition) and Morrie's
  law wins again.

### Changed

- `CONTRIBUTING.md`: `(re, im)` stays a convention for *symbolic* parts
  only; `f64` complex values are `Complex64`.  The interval table lists
  `Extended<T>`.

## [0.16.0] - 2026-09-21

The second half of "named endpoints everywhere": the algebra surfaces that
0.15.0 deferred.  Matrix decompositions return structs that state their
identity (`Qr { q, r }`: `A = Q·R`), the three extended-gcd routines that
disagreed on where the gcd sat now share `num_integer::ExtendedGcd`,
Denavit–Hartenberg links and generalised coordinates are structs, and
`Interval<T>` gains the set operations and `f64` corner-case handling that
a general interval type needs.  Also fixes the `wasm32` build (red in CI
since 0.13.0) and one silent coefficient-order inconsistency.  No numeric
result changed; the LP pivot-path and Lean-certificate baselines are
byte-identical.

### Breaking

*Matrix decompositions* — new module **`decompositions`** (crate root and
prelude) with generic result structs, each documenting the identity it
satisfies:

- `Matrix::qr -> Qr<Matrix> { q, r }` (`A = Q·R`), `ldl -> Ldl { l, d }`
  (`A = L·D·Lᵀ`), `lu -> Lu { l, u, perm }` (`P·A = L·U`),
  `diagonalize -> Diagonalization { p, d }` (`A = P·D·P⁻¹`),
  `jordan_form -> JordanForm { p, j }`, `hessenberg -> Hessenberg { h, p }`
  (`H = P⁻¹·A·P`), `rank_decomposition -> RankDecomposition { c, f }`
  (`A = C·F`); `QMatrix::{rank_decomposition, hessenberg}` likewise.
- `ZMatrix::hermite_normal_form_with_transform -> HermiteNormalForm { h, u }`
  (`H = U·A`), `smith_normal_form_with_transforms -> SmithNormalForm { s, u,
  v }` (`S = U·A·V`), `lll_with_transform -> LllReduction { reduced,
  transform }`; the `normalforms::*` functions on `Matrix` likewise.
- LLL's `delta: (i64, i64)` is `delta: num_rational::Rational64` in
  `Matrix::lll`, `ZMatrix::lll`, `ZMatrix::lll_with_transform`,
  `normalforms::{lll, lll_with_transform}`; `LLL_DEFAULT_DELTA` is
  `Ratio::new_raw(3, 4)`.

*Extended gcd* — one type, one field order:

- `ntheory::gcdex -> num_integer::ExtendedGcd<BigInt> { gcd, x, y }`
  (`a·x + b·y = gcd`; was `(g, x, y)`); it now delegates to
  `Integer::extended_gcd`, verified identical on `[−40, 40]²`.
- `GenPoly::extended_gcd -> ExtendedGcd<Self>` and
  `Ex::poly_gcdex -> Option<ExtendedGcd<Ex>>` with `x = s`, `y = t`
  (were `(s, t, g)` — the gcd *last*).

*Number theory, ODEs:*

- `diophantine::linear_diophantine -> Option<LinearDiophantine { x, y,
  x_step, y_step }>` (general solution `(x + k·x_step, y + k·y_step)`).
- `ntheory::continued_fraction_periodic -> Option<PeriodicContinuedFraction
  { pre_period, period }>`; `continued_fraction_reduce_periodic ->
  Option<QuadraticSurd { p, q, d }>` (the value `(p + √d)/q`).
- `Ex::solve_ode_ivp(…, ics: &[InitialCondition { order, x, value }])`
  (`y^{(order)}(x) = value`; was `&[(usize, Ex, Ex)]`).  `InitialCondition`
  is in the prelude.

*Robotics and dynamics:*

- `robotics::DhParams<'a>` is a struct `{ theta, d, a, alpha }` of unit-typed
  references (was a 4-tuple alias with two `Length`s adjacent);
  `fk_chain`, `fk_position`, `fk_rotation` take `&[DhLink<'_> { theta, d, a,
  alpha }]` of `&Ex` (was `&[(&Ex, &Ex, &Ex, &Ex)]`).  `From<DhParams> for
  DhLink` erases the units.
- `dynamics::total_time_derivative(expr, coords: &[GeneralizedCoordinate {
  q, q_dot, q_ddot }]) -> Ex` and `euler_lagrange(t, v, coords) -> Vec<Ex>`:
  the `(q, q̇)` pairs and the parallel `accels` slice are one struct per
  coordinate, and the only error (`coords.len() != accels.len()`) is
  unrepresentable, so both are **infallible** (no `Result`).
- `dynamics::manipulator_equation -> ManipulatorEquation { mass, coriolis,
  gravity }` (`M(q)·q̈ + C(q, q̇)·q̇ + G(q) = τ`; was `(M, C, G)`).

*Coefficient order:*

- `stats::regression::polyfit` returns coefficients **ascending**
  (`c[i]` multiplies `xⁱ`), the convention of `optimize::poly_fit`,
  `eval_poly`, `Ex::coeffs` and `control::from_coeffs`; it was the only
  routine returning numpy's highest-first order, so `eval_poly(&polyfit(..))`
  silently evaluated the reversed polynomial.  (`Poly::all_coeffs` stays
  highest-first: it is SymPy's `all_coeffs` by name.)

### Added

- `Interval<T>`: `intersect` (open wins at a shared endpoint), `hull`
  (closed wins), `contains_interval`, `clamp_to_closure`; `is_point` now
  needs only `PartialEq`, so it works for `Interval<Ex>`.
  `Interval<f64>::{is_finite, with_infinite_ends_open}` — `±∞` is not a
  real number, so an infinite end should be open, as `stats::Support` and
  the set layer already insist.  `Interval<Ex>::{contains, is_empty} ->
  Option<bool>` through the set layer.  The module docs list the corner
  cases per endpoint type (NaN, `±∞`, `-0.0`, discrete emptiness, `Ex`).
- `IntervalKind::{with_lower_open, with_upper_open, reversed}`.

### Fixed

- **`wasm32` build** (CI red since 0.13.0): `smallest_n_with_power` used
  `1 << 40` as a `usize` constant, which overflows on 32-bit targets; the
  cap is now `usize::MAX / 2` there.  `scripts/gate.sh subcrates` now runs
  the `wasm32-unknown-unknown` check and the fuzz-target check that CI runs.
- `proportion_interval` clips through `Interval::clamp_to_closure` instead
  of a hand `clamp`.
- **CI's `Test` job took two hours** because `cargo test --benches` runs
  every criterion bench once in debug mode and `qmatrix/hnf/40` (a 40×40
  random-entry Hermite normal form, exponential coefficient growth) took
  6,996 s of it.  The bench now stops at 20×20 for HNF; `scripts/gate.sh`
  gained a `benches` stage (23 s) that mirrors CI.

### Changed

- README: design principle 9 ("named positions, not tuples") and an
  "Intervals" paragraph in the API model; the SymPy comparison column is
  labelled 0.16.
- The homogeneous-tuple ratchet flags *any repeated element type* in a
  tuple (`(&Angle, &Length, &Length, &Angle)`), not only fully homogeneous
  ones; its allowlist now holds only justified conventions.

## [0.15.0] - 2026-09-21

Named endpoints everywhere.  A tuple whose positions share a type —
`(f64, f64)`, `(&Q, &Q)`, `(Ex, Ex, bool, bool)` — lets a `(lower, upper)`
become an `(upper, lower)`, a `(shape, scale)` a `(shape, rate)`, without a
compiler word; this release replaces every such tuple on the public surface
with a struct whose fields say what they are, at no runtime cost, and adds a
ratchet so none come back.  It also gives the crate one interval
vocabulary: `Interval<T>` carries its *kind* (`[a, b]`, `(a, b)`, `(a, b]`,
`[a, b)`), so a root isolator can return `(lo, hi]` cells beside an exact
`[r, r]` hit, a sequential test's continuation region is the open `(A, B)`
it actually is, and the symbolic-set and distribution-support layers speak
the same type.  No numeric result, LP pivot path or Lean certificate text
changed (the 4,000-LP path baseline and the Mathlib-compiled certificate
reference are byte-identical to 0.14.0).

### Breaking

New shared types (crate root and prelude): **`Interval<T> { lower, upper,
kind }`** with `IntervalKind::{Closed, Open, LeftOpen, RightOpen}` and
**`Bounds<T> { lower: Option<T>, upper: Option<T> }`** (a closed constraint
side that may be absent — `Interval<Option<T>>` is *not* the way to spell
an unbounded end, since `None < Some` makes its `contains` wrong).

*Intervals and bounds (`(lower, upper)` → `Interval<f64>` unless noted):*

- `stats`: `proportion_interval`, `credible_interval`,
  `confidence_interval_mean`, `confidence_interval_mean_z`, `bootstrap_ci`,
  `pearson_ci`, `KaplanMeier::confidence_interval`,
  `Ols::{confidence_interval_mean_response, prediction_interval}` return
  `Interval<f64>`; `Ols::conf_int` and `Logit::conf_int` return
  `Vec<Interval<f64>>`; `RatioEstimate.ci` and the new `KappaCi.ci` (replacing
  its `lower`/`upper` fields) are `Interval<f64>`; `min_max` returns
  `Interval<Q>`; `wald_boundaries` and `Sprt::boundaries` return the **open**
  continuation region `Interval::open(A, B)` (`contains(&llr)` is exactly
  "continue"; previously a closed pair).
- `optimize`: `differential_evolution` and `Ex::minimize_global_numeric`
  take `bounds: &[Interval<f64>]` (closed; another kind is
  `InvalidArgument`).
- Root isolation: `Ex::real_roots_isolate` and `Poly::real_roots_isolate`
  return `Vec<Interval<Ex>>` whose kinds are honest — `(lo, hi]` cells are
  `LeftOpen`, an exact hit is `Interval::point(r)`; test `kind ==
  IntervalKind::Closed` where you compared `lo == hi`.
- `SetEx::as_intervals` returns `Option<Vec<Interval<Ex>>>` (points as
  `Interval::point(p)`); `Context::interval(start, end, left_open,
  right_open)` is `Context::interval(start, end, kind: IntervalKind)`;
  `Interval<Ex>::to_set()` goes the other way.
- `stats::Support`: `Piece::Interval { lo, hi, lo_open, hi_open }` is
  `Piece::Interval(Interval<Ex>)`; `Support::as_interval` returns
  `Option<&Interval<Ex>>`.  `Support::from_pieces` now normalises an infinite
  end to open, as `Support::interval`/`integers` always did.
- `linprog`: `LpProblem::bounds(var, lo, hi)` is `bounds(var, Bounds<Q>)`
  (`Bounds::closed(lo, hi)`, `at_least`, `at_most`, `free`); `linprog(…,
  bounds: &[Bounds<Q>])`.  `polytope::BoundingBox` is `Vec<Bounds<Q>>`.

*Other pairs → structs:*

- `optimize::{minimize_scalar, golden_section}` and
  `Ex::minimize_scalar_numeric` return **`ScalarMinimum { x, value }`**;
  `linear_fit` returns **`LinearFit { slope, intercept }`**.
- `definite::quadrature` and `Ex::integrate_numeric_with` return
  **`QuadResult { value, error }`** (prelude, beside `QuadOpts`).
- `stats::information::marginals` returns **`Marginals { rows, cols }`**;
  `stats::aggregation::wins_matrix` takes `&[PairwiseOutcome { winner,
  loser }]`.
- Conjugate priors take named parameters instead of a `(&Q, &Q)` pair:
  `beta_binomial_posterior(ctx, alpha, beta, …)`,
  `gamma_poisson_posterior(ctx, shape, scale, …)` (scale, i.e. `1/rate`),
  `normal_known_variance_posterior(ctx, prior_mean, prior_sd, sigma, data)`.
- `polytope::Polytope::split` returns **`Split { nonnegative, nonpositive }`**
  (the former `.0`/`.1`, in that order).
- `certificates`: `prove_nonnegative_on_box`, `is_nonnegative_on_box` and
  `Ex::prove_nonnegative_on_box` take `&[BoxBound { var, lo, hi }]` (the
  struct existed) instead of `&[(Ex, Ex, Ex)]`; the polyhedron parameter
  `Option<(&Ex, &Ex)>` is `Option<&ParamBound { var, lower }>` in
  `PolyhedronProver::new`, `prove_nonnegative_on_polyhedron`,
  `prove_polyhedron_empty`, and `parameter()` returns
  `Option<ParamBound>`; every certificate's `identity()` returns an
  **`Equation`** (`lhs = rhs`) instead of `(Ex, Ex)`.
- **Certificate JSON (wire format):** `BoxCertificateData.bounds` entries are
  objects `{var, lo, hi}` (`BoxBoundTree`), its `terms` are
  `{lower_powers, upper_powers, weight}` (`HandelmanTermData`);
  `PolyhedronCertificateData.param` is `{var, lower}` (`ParamBoundTree`) and
  its `terms` are `{hyps, var_power, shift_power, weight}`
  (`PolyhedronTermData`).  Files written by 0.14 do not deserialise.

### Added

- **`Interval<T>`** (`src/base/interval.rs`): `closed/open/left_open/
  right_open/point` constructors, `contains`, `is_empty`, `is_point`,
  `is_ordered`, `width`, `map`, `as_ref`/`cloned`, `with_kind`, `reversed`
  (what a decreasing map does to an interval), `into_pair`; `From<a..=b>`
  (closed) and `From<a..b>` (`[a, b)`); `RangeBounds<T>` so it works with
  `BTreeMap::range` and friends; `Display` prints `[a, b]`, `(a, b]`, …
  `IntervalKind::{from_open_ends, lower_open, upper_open, with_lower_open,
  with_upper_open, reversed}`.
- **`Bounds<T>`**: `closed/at_least/at_most/free`, `is_bounded`, `contains`,
  `is_empty`, `map`, `into_interval`, `From<Interval<T>>` (the closure),
  `Display` (`[0, ∞)`).
- `Interval<Ex>::to_set() -> SetEx`.

### Deferred to 0.16.0 (allowlisted in the ratchet with that note)

`poly_gcdex` / `ntheory::gcdex` / `GenPoly::extended_gcd` (which today
disagree on the position of the gcd), the matrix decompositions
(`qr`, `ldl`, `diagonalize`, `jordan_form`, `hessenberg`,
`rank_decomposition`, `lu`, Hermite/Smith/LLL `*_with_transform`), LLL's
`delta: (i64, i64)`, `linear_diophantine`, the continued-fraction pairs,
robotics DH parameters and `fk_*`, `dynamics` coordinate pairs and
`manipulator_equation`, `solve_ode_ivp` initial conditions.

### Changed

- **Policy and ratchet.** `CONTRIBUTING.md` §"Tuples versus structs" states
  the rule and the conventions that stay (`(x, y)` points, `(re, im)`,
  `(numer, denom)`, `(quotient, remainder)`, key → value pairs, `shape() ->
  (rows, cols)`, symmetric pairs, enum tuple variants).
  `tests/unit/test_homogeneous_tuples.rs` parses `src/` with `syn` and fails
  when a file's public surface gains a tuple with a repeated element type
  beyond its allowlisted count, or loses one without the allowlist being
  tightened; each entry names its kept sites.
- Root-isolation documentation now says one thing: cells are `(lo, hi]`,
  exact hits are `[r, r]` (previously described four different ways).
- `SetEx` and `Support` print intervals identically to `Interval`'s
  `Display`.
- `CONTRIBUTING.md` §"Timeouts and granularity": sub-agents run in parallel
  only when spawned in one tool block.

### Fixed

- `Support::from_pieces` accepted a closed infinite end that `Support::
  interval` would have opened; it now normalises, and `Truncated`'s
  decreasing-map transform uses `Interval::reversed` instead of a hand swap.

## [0.14.0] - 2026-09-20

The second chunk of statistics on data: the questionnaire itself
(reliability and item analysis), models (exact least squares, logistic
regression), screening as answers arrive (SPRT), how label distributions
differ (information measures), time to completion or attrition (survival
analysis), and several measures at once (multivariate normal, PCA, order
statistics).  Additive over 0.13.0; 160 new oracle-cited tests
(`tests/v14/`).

### Added

- **`stats::reliability`** — exact `cronbach_alpha` / `cronbach_alpha_complete`,
  `standardized_alpha`, `kr20`, `guttman_lambda2`, `alpha_if_deleted`,
  `average_inter_item_correlation`, `split_half` / `split_half_correlation`
  (`SplitHalf::{OddEven, FirstLast, Custom}`) with `spearman_brown`; item
  analysis `total_scores`, `item_difficulty`, `item_discrimination_index`,
  `point_biserial`, `item_total_correlation`,
  `corrected_item_total_correlation`, `item_response_summary`
  (`ItemSummary`); agreement inference `cohen_kappa_ci` (`KappaCi`,
  Fleiss–Cohen–Everitt variance, exact), `kappa_test`,
  `cohen_kappa_maximum`, `cochrans_q`; ordinal association
  `goodman_kruskal_gamma`, `somers_d` (`Dependent::{Y, X, Symmetric}`),
  `kendall_tau_c`, `concordance_counts`; contingency diagnostics
  `expected_counts`, `chi2_contributions`, `standardized_residuals`,
  `adjusted_residuals`; correlation inference `pearson_test`,
  `pearson_t_statistic`, `pearson_ci`, `fisher_z`,
  `compare_two_correlations`.
- **`stats::regression`** — `ols(y, x, add_intercept)`, `wls`,
  `simple_linear_regression`, `polyfit`, the `Design` builder; `Ols` with
  exact `coefficients`, `fitted`, `residuals`, `ssr`/`ess`/`tss`,
  `r_squared`, `adjusted_r_squared`, `mse_resid`, `cov_params`, and
  `standard_errors`, `t_statistics`, `p_values`, `coefficient_tests`,
  `f_statistic` / `f_test`, `anova_table`, `conf_int`, `predict`,
  `confidence_interval_mean_response`, `prediction_interval`,
  `hat_matrix`, `leverage`, `cooks_distance`, `durbin_watson`,
  `log_likelihood` / `aic` / `bic`, `residual_standard_error`; `vif`;
  `logit` (IRLS, `LogitOpts`) with `Logit { coefficients, standard_errors,
  z_values, p_values, log_likelihood, null_log_likelihood,
  pseudo_r_squared, deviance, iterations, converged, … }`,
  `predict_proba`, `odds_ratios`, `conf_int`, `llr`, `aic`, `bic` —
  perfect separation is an error; `r_squared_from_correlation`,
  `slope_from_correlation`.
- **`stats::survival`** — `Observation`, `KaplanMeier::fit` with an exact
  life table (`LifeTableRow { time, at_risk, events, censored, survival,
  variance, cumulative_hazard }`), `survival_at`, `variance_at`
  (Greenwood), `cumulative_hazard_at` (Nelson–Aalen), `quantile` /
  `median`, `confidence_interval` (`CiMethod::{Linear, LogLog}`),
  `restricted_mean`; `log_rank_test` for `k` groups (exact rational
  statistic, `χ²(k − 1)` p-value); `exponential_rate`, `mean_event_time`,
  `survival_function`, `hazard_function`.
- **`stats::sequential`** — Wald's SPRT: `Sprt::bernoulli`,
  `Sprt::normal_mean`, `update` → `Decision::{Continue, AcceptH0,
  AcceptH1}`, `observe`, exact `log_likelihood_ratio`, `boundaries` /
  `wald_boundaries`, `operating_characteristic_bernoulli`,
  `expected_sample_size_bernoulli`.
- **`stats::information`** — exact `entropy` (`Base::{Nats, Bits}`),
  `perplexity`, `probability_vector`, `kl_divergence`, `cross_entropy`,
  `js_divergence`, `total_variation`, `bhattacharyya_coefficient` /
  `_distance`, `hellinger`, `joint_from_counts`, `marginals`,
  `joint_entropy`, `mutual_information` / `information_gain`,
  `conditional_entropy` (`Given::{Row, Column}`),
  `normalized_mutual_information` (`Norm::{Arithmetic, Geometric, Min,
  Max}`).  Logarithms are kept canonical over prime factors, so
  `H(½, ¼, ¼) = 3/2` bits exactly.
- **`stats::multivariate`** — `MultivariateNormal { mean, cov }` with
  `try_new`, `density`, `mahalanobis`, `entropy`, `marginal`,
  `marginal_1d`, `conditional` (Schur complement, exact), `affine`,
  `sample`; `covariance_matrix` / `correlation_matrix` from data; `pca`
  (exact, through `Matrix::eigenvects`; `RootOf` eigenvalues where the
  characteristic polynomial does not factor) and `pca_f64` (Jacobi).
- **`stats::order`** — `OrderStatistic` as a `Family`: `order_statistic(dist,
  n, k)`, `minimum_of`, `maximum_of` — density `k·C(n,k)·F^{k−1}(1−F)^{n−k}·f`,
  CDF through `betainc_regularized`, exact `Finite` tables for finite
  parents, sampling.

### Infrastructure

- `symplex` and `symplex-build` at 0.14.0; `symplex-macros` unchanged at
  0.3.3.  New test group `tests/v14/`.  Book: the response-analysis guide
  gains sections on reliability, regression, screening, information,
  survival and multivariate analysis.

## [0.13.0] - 2026-09-20

Statistics **on data**: the methods used to analyse many raters' answers
to many items — agreement, aggregation, rater quality, group comparisons,
screening under multiple comparisons — exact wherever the quantity is a
rational function of the data.  Additive over 0.12.0.  Every reference
value in `tests/v13/` (183 tests) is cited from statsmodels 0.15, scipy
1.18, the `krippendorff` package, SymPy 1.14 or Python `Fraction`
arithmetic; rationals are asserted exactly.  Book: "Analysing Rater and
Response Data" (a walk-through that is itself a test).

### Added

- **`stats::data`** — exact descriptive statistics on `&[Q]`
  (`Q = Ratio<BigInt>`): `mean`, `variance` / `std` / `covariance` with
  `Ddof::{Population, Sample}`, `pearson`, `median`, `quantile` /
  `quantiles` / `iqr` with `QuantileMethod::{Exclusive, Inclusive}`,
  `min_max`, `modes`, `frequencies`, `ranks` (average ranks) and
  `tie_sizes`, `spearman`, `kendall_tau` (τ-b), `skewness`, `kurtosis`,
  `central_moment`, `median_abs_deviation`, `zscores`, `geometric_mean`,
  `harmonic_mean`, `trimmed_mean`, `iqr_outliers`, `mad_outliers`,
  `from_i64` / `from_f64` (exact) / `to_f64`, `binomial_q`.
- **`stats::agreement`** — `RatingTable` (items × raters, missing cells)
  and, all exact rationals: `percent_agreement`,
  `pairwise_percent_agreement`, `cohen_kappa` (`KappaResult { kappa,
  observed, expected }`), `weighted_kappa` (`Weights::{Unweighted, Linear,
  Quadratic, Custom}`), `kappa_from_confusion`, `confusion_matrix`,
  `category_frequencies`, `scott_pi`, `fleiss_kappa` /
  `fleiss_kappa_ratings`, `krippendorff_alpha` (`Level::{Nominal, Ordinal,
  Interval, Ratio}`, missing data), `gwet_ac1`, `icc` / `icc_anova`
  (`IccForm::{Icc1, Icc1Average, Icc2Single, Icc2Average, Icc3Single,
  Icc3Average}`, Shrout–Fleiss), `kendall_w` (tie-corrected).
- **`stats::aggregation`** — `LabelTable`; exact `majority_vote` /
  `majority_votes` (`Vote { winner, tied, counts }`), `plurality`,
  `weighted_vote`, `worker_accuracy` (`Accuracy`), `category_metrics`
  (precision / recall / F₁), `gold_screening`; `dawid_skene` /
  `dawid_skene_counts` (EM, `DawidSkeneOpts`, posteriors, per-rater
  confusion matrices, priors, convergence), `bradley_terry` (Hunter's MM)
  and `wins_matrix`; `proportion_interval` with
  `IntervalMethod::{Wilson, ClopperPearson, AgrestiCoull, Wald}`.
- **`stats::hypothesis`** — `TestResult { statistic: Ex, p_value: Ex, df,
  alternative }` with `p_value_f64`, `statistic_f64`, `p_value_exact`;
  `Alternative::{TwoSided, Less, Greater}`.  Exact discrete tests
  (`binomial_test`, `fisher_exact`, `mcnemar_test`, `sign_test`;
  p-values as rationals); `chi_square_independence` (Yates optional),
  `chi_square_goodness_of_fit`, `g_test`; `t_test_one_sample`,
  `t_test_two_sample` (Student / Welch with exact Welch–Satterthwaite df),
  `t_test_paired`, `z_test_proportion`, `two_proportion_z_test`,
  `anova_one_way` (`AnovaResult`), `confidence_interval_mean`;
  `mann_whitney_u` (`RankMethod::{Exact, Asymptotic { continuity }}` — the
  exact null distribution of `U` by counting), `wilcoxon_signed_rank`,
  `kruskal_wallis`, `friedman`, `spearman_test`, `kendall_test`,
  `ks_one_sample`; effect sizes `cohens_d`, `hedges_g`, `glass_delta`,
  `rank_biserial`, `eta_squared`, `cliffs_delta`, `cramers_v`,
  `phi_coefficient`, `odds_ratio`, `relative_risk`, `cohens_h`;
  `bonferroni`, `holm`, `benjamini_hochberg`, `benjamini_yekutieli`
  (`Adjusted { p_adjusted, reject }`); `bootstrap_ci`
  (`BootstrapMethod::{Percentile, Basic}`) and `permutation_test` on
  `stats::Rng`; `sample_size_for_proportion`, `power_two_proportions`,
  `sample_size_two_proportions`, `power_t_test_two_sample` (noncentral t
  by quadrature), `sample_size_t_test_two_sample`.  Statistics are exact
  expressions; p-values are exact expressions through the symbolic
  StudentT / χ² / F CDFs (`betainc_regularized`, `uppergamma`, `erfc`).
- **`stats::estimation`** — maximum likelihood `fit_normal`,
  `fit_exponential`, `fit_poisson`, `fit_bernoulli`, `fit_binomial_p`,
  `fit_geometric`, `fit_uniform`, `fit_log_normal`; method of moments
  `fit_gamma_moments`, `fit_beta_moments`, `fit_negative_binomial_moments`,
  `fit_uniform_moments`, `fit_log_normal_moments`; `fit(FamilyKind, data)`
  and `method_of_moments`; `log_likelihood`, `aic`, `bic`; conjugate
  posteriors `beta_binomial_posterior`, `gamma_poisson_posterior`,
  `normal_known_variance_posterior`, `dirichlet_posterior_alphas`,
  `dirichlet_multinomial_posterior`, `credible_interval`,
  `posterior_predictive_beta_binomial` (exact `Finite` table);
  `standard_error_mean`, `confidence_interval_mean_z`.  Fits return
  `Distribution`s.
- **`stats::markov`** — `MarkovChain` on an exact `QMatrix`: `n_step`,
  `distribution_after`, `communication_classes` / `closed_classes` /
  `transient_states`, `is_irreducible`, `period_of` / `is_aperiodic`,
  `is_ergodic`, `is_regular`, `stationary_distributions` /
  `stationary_distribution`, `absorbing_states`, `is_absorbing_chain`,
  `fundamental_matrix`, `absorption_probabilities`,
  `expected_steps_to_absorption`, `hitting_probability`,
  `expected_hitting_time`, `fundamental_matrix_ergodic`,
  `mean_first_passage_times`, `mean_recurrence_times`, `sample_path`.
- `Distribution::quantile_f64(p)`: the numeric inverse CDF for every
  family — the closed form when there is one, else Brent's method on the
  CDF (compiled when possible, evaluated exactly otherwise), the smallest
  lattice point with `F(x) ≥ p` for a discrete family.

### Infrastructure

- `symplex` and `symplex-build` at 0.13.0; `symplex-macros` unchanged at
  0.3.3.  New test group `tests/v13/`.  The Python oracle environment
  gains scipy, statsmodels and `krippendorff`.

## [0.12.0] - 2026-09-20

### Breaking (all in `symplex::stats`; see `book/src/reference/migrating-0.12.md`)

- **`Distribution` is an opaque struct, not an enum.**  `ContinuousFamily`
  and `DiscreteFamily` are gone; each family is a struct (`Normal`,
  `Binomial`, `Finite`, …) implementing the new **`Family` trait**, and a
  `Distribution` is a shared handle to one.  `Distribution::downcast_ref::<Normal>()`
  recovers the struct; `Distribution::family()` exposes the closed forms
  (`mean`, `variance`, `raw_moment`, `cdf`, `mgf`, `quantile`, `entropy`
  as `Option<Ex>`, no `&ctx` argument), while `Distribution::{mean,
  variance, moment, cdf, mgf, entropy, …}` return `Ex` through the generic
  route when a closed form is missing.  `Distribution::from_family` admits
  user-defined families.
- **`Support` is a typed region**: a struct with a `Kind` (`Continuous` /
  `Discrete`) and `Piece`s (`Interval { lo, hi, lo_open, hi_open }` with
  `±∞` as expressions, `Point`), built with `Support::{reals, interval,
  half_line, integers, points, from_pieces}` and read with `as_interval`,
  `as_points`, `pieces`, `contains`, `intersect`, `to_set` / `from_set`.
  The variants `Continuous { lo, hi }`, `Discrete { lo, hi }` and
  `Finite(values)` no longer exist.
- `Distribution::finite` / `try_finite` take the context first.
- **`cdf` is clamped to the support** (SymPy's `cdf(X)(x)`): `0` below,
  the closed form on it, `1` above — `Uniform(0, 1).cdf(3)` is `1` (was
  `3`), `Geometric(p).cdf(k)` is a `Piecewise`.  The closed form on the
  support is `distribution().family().cdf(&x)`.

### Added

- **Conditioning, transformations and mixtures of distributions.**
  `RandomVariable::given(&event)` / `Distribution::truncated(&region)`
  (SymPy `given`): `E[N | N > 0] = √(2/π)`, `E[B | B ≥ 2] = 325/131` for
  `Binomial(5, ⅓)`, with the CDF and quantile transported when the inner
  family has them.  `RandomVariable::transform(name, &g)` /
  `Distribution::transformed(&x, &g)`: an affine `aX + b` transports every
  closed form exactly (`Affine`: `2N + 1 ~ Normal(1, 2)` with its mgf,
  quantile, moments, entropy); a strictly monotone `g` on the support
  (`eˣ`, `1/x`, `e^{−x}`, …) and the even shapes `X²`, `|X|`, `X^{2k}` go
  through the change-of-variables formula (`Transformed`: `N²` has the
  χ²(1) density `e^{−y/2}/√(2πy)`; `E[eᴺ] = √e` by LOTUS); a finite table
  or finite integer range has its values mapped and merged (`Die²`).
  `Distribution::mixture(&[(w, F), …])` (`Mixture`): every query is the
  weighted sum of the components'.  All sample (`Sampler`).
- **Events through the set machinery**: with numeric bounds any boolean
  combination of relations in the variable is accepted (`P(N² < 1)`,
  `P(N < −1 ∨ N > 1)`, `E[X | X² > 1]`), through `reduce_inequalities`;
  symbolic bounds keep the linear fast path (`P(X > a)`, `P(a < X < b)`).
  `RandomVariable::event_region` exposes the region.
- `FDistribution(d₁, d₂)` with mean, variance, raw moments and CDF.
- `betainc(a, b, x₁, x₂)` and `betainc_regularized(a, b, x₁, x₂)` (SymPy's
  4-argument form; methods `x2.betainc(&a, &b, &x1)`): exact polynomial
  folds for integer `a, b` (`cdf(Beta(2, 3)) = 3x⁴ − 8x³ + 6x²`), `∂x₁`/`∂x₂`
  derivatives, arbitrary-precision evaluation by Lentz's continued
  fraction (50 digits against mpmath), LaTeX / parse / `expr!`.  The
  `Beta` and `StudentT` CDFs are closed forms through it.
- `erfinv` / `erfcinv` in the `f64` runtime (≤ 3·10⁻¹⁶ relative), in
  `Ex::compile` and in Rust codegen — so `Normal` / `LogNormal` sample.
- Summation closes `Σ C(k+c, k) xᵏ` (and with `k`, `k²` factors), the
  binomial theorem with symbolic `n` **and** `p`, and finite hypergeometric
  sums with `C(n(k), m(k))` through Gosper; `C(n, k) = 0` for `0 ≤ n < k`
  in `eval` and `evalf`.  `NegativeBinomial` uses its true pmf.
- `RandomVariable::try_new` reports a distribution from another context
  as an error (`new` raises the crate's cross-context guard at
  construction instead of deep inside a query).

### Fixed

- `P(X > 1 ∧ X ≥ 2)` for a discrete variable took the *strict* bound's
  strictness with the *larger* bound (`17/81` for `Binomial(5, ⅓)`; correct
  `131/243`).  `P(X = 3 ∧ X > 5)` ignored the inequality (`40/243`; correct
  `0`).  `P(X = ½)`, `P(X = −1)` for integer-valued variables returned
  `C(5, ½)`-style expressions and Γ poles instead of `0`.
- Internal bound variables (`_t_cdf`, `_sample_p`, …) were interned by
  fixed name and could collide with a user's symbol; they are now chosen
  fresh against the expressions in play.

### Infrastructure

- `symplex` and `symplex-build` at 0.12.0; **`symplex-macros` at 0.3.3**
  (`expr!` knows `betainc` / `betainc_regularized`).  New test group
  `tests/v12/`.  Book: "What's New in 0.12", "Migrating from 0.11 to
  0.12", the statistics guide rewritten for the trait design.

## [0.11.2] - 2026-09-20

A **structure** release: the second pass of the review, consolidating the
plumbing the first pass left in place.  Additive over 0.11.1; byte-identical
on the pinned fixtures, the 4,000-LP pivot-path check and the downstream
generator's Mathlib-compiled output.

### Added

- `SosUnknown::budget_exhausted: Option<BudgetHit>` — the typed budget leaf
  `PolyhedronUnknown` already had, so all four provers report a spent
  budget the same way (`reason` still starts `budget exhausted: deadline`).
- `SymplexError::invalid_argument(operation, reason)` and
  `SymplexError::computation_failed(operation, reason)`: the two
  constructors seventeen private per-module helpers were re-implementing.
- `numeric::{Q, q, qi}`: the exact rational type and its literal
  constructors now live in `base::numeric` and are re-exported from
  `linprog` (their documented paths and the prelude's `Q` are unchanged).
  The exact-matrix, polytope and certificate modules no longer import
  `linprog` for a type alias.
- `GenPoly::try_div_rem` (internal) observes a zero divisor.

### Changed

- **One deadline rule, one LP meter.**  `linprog::{deadline_from,
  deadline_passed, LpMeter, Stop}` (crate-internal) replace the three
  copies of "earlier of the absolute deadline and now + time limit" and
  "has the deadline passed" in `linprog`, `polyhedron` and `sos`; the
  polyhedron prover's per-call pivot meter is the shared `LpMeter`.
- **`BigInt` tableau cells check their divisions.**  The fraction-free
  update is exact by Sylvester's identity; the fixed-width cells verify
  each quotient (Jebelean's multiplication, or the high-half bound for
  `i128`) and now the `BigInt` cells — whose division computes the
  remainder anyway — return `None` on a non-zero remainder, so a violated
  invariant surfaces as `ComputationFailed` in release builds instead of a
  truncated tableau.  Pivot paths are unchanged.
- **Layering made honest and enforced.**  CONTRIBUTING's dependency
  diagram now shows the two hubs (`base::{node, arena}` and
  `api::{expr, context}`), the ordered algorithm layers, and `output`
  *below* `domains`; `tests/unit/test_layering.rs` is a ratchet over the
  upward `crate::<layer>` edges of every file (each allowlisted with its
  reason) that fails when a file gains a new one.  Two moves that the
  ratchet made obvious: the `Sum`/`Product` evaluation shim
  (`sum_eval`) lives in `calculus` next to the engine it wraps, and the
  arbitrary-precision complex field operations (`base::bigcomplex`) are
  shared by `evalf`, the root finders and algebraic-number verification
  instead of imported upward from `evalf`.
- Dedup: `Arena::num_ratio` replaces eight identical
  `rational_to_expr`/`num_expr` helpers; one `describe()` serves the
  MathML and Python printers; the Rust printer's named constants come from
  the shared numeric runtime.

### Infrastructure

- **`scripts/gate.sh`**: the release gate one bounded stage at a time,
  every stage under `timeout` with its full output in a log and a one-line
  summary, so a failing test is named by `grep` on a log that already
  exists.  CONTRIBUTING: how to localise a slow test (smallest unit, 60 s
  cap, `--test-threads=1`), and the signature of rustdoc's silent fallback
  from the merged doctest binary (one broken doc example turns a 1-second
  stage into twenty minutes of standalone compiles).
- `.cargo/config.toml` caps every property-test case at 5 s
  (`PROPTEST_TIMEOUT`) and shrinking at 30 s: a rare expensive draw fails
  with its shrunk expression instead of stretching one test to minutes.
- `symplex` and `symplex-build` at 0.11.2; `symplex-macros` unchanged at
  0.3.2.

## [0.11.1] - 2026-09-20

A **correctness** release: the first pass of a line-by-line review of the
0.9–0.11 modules.  Additive over 0.11.0 (no signature changes); every
fix below was reproduced before it was made, and every new reference value
is cited from SymPy 1.14 / mpmath 1.3.  Byte-identical on the pinned Lean
fixtures, the 4,000-LP pivot-path check and a downstream generator's
Mathlib-compiled output.

### Fixed

- **Function analysis** (`calculus.util` on `Ex`): `is_increasing` /
  `is_decreasing` / `is_strictly_*` / `is_monotonic` / `is_convex` ignored
  poles strictly inside the domain on the assumption and inequality-solver
  routes — `(1/x).is_decreasing(&x, [−1, 1])` and `tan(x).is_increasing(&x,
  [0, π])` were `Some(true)` for a `Real` symbol.  An interior singularity
  with an infinite one-sided limit now refutes monotonicity (`Some(false)`;
  a monotone function has finite one-sided limits), a removable one lets
  the derivative analysis proceed, and an undecidable family is `None`.
  The documented `abs` support in `maximum` / `minimum` / `function_range`
  / `stationary_points` was unreachable (`|u|.maximum` errored on the zeros
  of `sign(u)`); kinks are now candidates and `f′` is solved with each
  `sign(gᵢ)` fixed to ±1 over all patterns (up to four factors), keeping a
  solution only where the sign agrees — `|u|.maximum(&u, [−1, 2]) = 2`,
  `(|u − 1| + u²).minimum = 3/4`, `function_range(|x|, [−1, 2]) = [0, 2]`,
  `stationary_points(|x| + x) = [−1, 0)`, all as SymPy.  "Could not
  decide" is reported as `ComputationFailed { operation, reason }` (was
  `NotImplemented`, the missing-feature variant).  Docs: `periodicity`
  returns *a* period (`sin²x·cos²x → π`), not necessarily the fundamental
  one; the three numeric steps in the extremum search are named; the
  `singularities` error contract is stated as it is.
- **Algebraic numbers**: `minimal_polynomial` returned an unverified
  factor — chosen by an `f64` evaluation, or the *smallest-degree* factor
  when that failed, and possibly reducible when Zassenhaus' recombination
  budget ran out.  The factorisation now reports completeness, the
  candidate is verified at 320 bits against a 2⁻¹²⁸ residual bound, and
  the result is `None` unless exactly one factor verifies.  `real_roots` /
  `root_of` derived the `RootOf` index from an `f64` sort while the
  evaluator uses a BigFloat sort; one shared definition
  (`poly::roots::rootof_roots`) now serves both, and the emitted index is
  checked against the Sturm isolating interval.  `minimal_polynomial`,
  `gcd_all` / `lcm_all`, `groebner`, `reduce_modulo`, `real_roots` and
  `factor_mod` no longer hold the arena write lock while they compute.
- **Special functions**: `uppergamma(s, 0)` and `lowergamma(s, 0)` folded
  to `Γ(s)` / `0` for numeric `s ≤ 0`, where the integrals diverge; they
  stay unevaluated.  `jacobi`, `gegenbauer` and `assoc_laguerre` with
  *symbolic* parameters expanded through a 1000-degree bound with a full
  `expand` per step (`jacobi(14, a, b, x).eval()` > 60 s); the bound is 16
  for symbolic parameters and the Jacobi sum is built incrementally
  (`jacobi(14, a, b, x)` in 67 ms release; higher degrees stay
  unevaluated).  `dirichlet_eta(n)` for large negative integers allocated
  `|n|` bits (`η(−10⁶)` 100 s → instant).
- **Arbitrary-precision evaluation**: `erf` / `erfc` used a Taylor series
  with 32 guard bits where the terms peak near `e^{x²}` — `erfc(7)` at 16
  digits was `−3.7·10⁻¹⁵` (mpmath `4.18·10⁻²³`), `erf(10)` at 50 digits
  was `−7.7·10¹⁶`, and through the `Γ(½ + k, x)` fold
  `uppergamma(1/2, 49).eval_f64()` was **negative**.  The Taylor branch
  carries `x²·log₂e + 8` guard bits, the asymptotic series is used when it
  applies, and the `Erfc` node evaluates through `arb_erfc`.
  `polylog(s, z)` near `z = 1` tested the wrong term for convergence
  (`polylog(2, 3/4)` wrong from digit ~150 of 200; now all 200 agree with
  mpmath) and for `s < 0` could return a partial sum silently; every series
  loop that can exhaust its term budget now returns `ComputationFailed`
  instead of a partial sum.  `dirichlet_eta` and `polylog(s, −1)` go
  through a native Borwein `η` (`η(1 + 10⁻²⁰)` no longer reports "zeta(1)
  is a pole"; `Li_s(−1) = −η(s)` for all real `s`).  `airyaiprime` /
  `airybiprime` at exactly `0` no longer divide by zero on the direct
  numeric path.
- **Code generation**: the Rust printer emitted a negative receiver before
  a method call — `(−2)^x` → `-2_f64.powf(x)` (= `−(2ˣ)`), `exp(−xy)` →
  `-(x * y).exp()`, `−2xy + z` → `-2_f64.mul_add(…)`, `min(−2, x)` →
  `-2_f64.min(x)` — all silently wrong; every `Std` method emission now
  parenthesises a receiver that starts with `-`.  The Python / NumPy /
  Julia printers emitted `x**(1/3)` and `x**(3/5)`, which are complex (or
  `NaN`) for negative `x` while Rust, C and `compile()` take the real root;
  they now emit `math.copysign(abs(x)**(1/3), x)`, `numpy.cbrt(x)`,
  `cbrt(x)` and the `copysign` idiom for odd denominators.  Python's
  `Factorial` is `math.gamma(x + 1)` (`math.factorial` rejects floats),
  empty `Min` / `Max` are `math.inf` / `-math.inf` like the other targets,
  and a lone `Mul` factor keeps its precedence as a `Pow` base.
- **Lean proofs** (`lean::{Block, Tactic, Decl}`): `Tactic::apply`'s
  arguments could still be split inside by the width-wrapping pass;
  Apply lines are now exempt.  An empty `by` block (in a `have` or a
  `Decl` body) rendered no tactic — a parse error; it renders `skip`.  A
  doc comment containing `-/` or `/-` is escaped.  The `Tactic::raw`
  docstring describes the actual placement of continuation lines.
- **MathML**: `to_mathml` kept every node's markup in its cache, so a
  5,000-deep expression took 1.0 GB (20,000: 15.5 GB); cached strings are
  released when their last reader has consumed them (14 MB / 137 MB).
  `E` and `I` render as `ⅇ` / `ⅈ` (SymPy's entities) and a `Piecewise`
  default branch as "otherwise".
- **Sums of squares**: a `SosOpts` time limit was measured only *after*
  the Newton-polytope pruning, whose one-LP-per-monomial stage ran
  unbudgeted; the deadline is now fixed at the start of `prove_sos`, the
  pruning LPs carry it, and exhaustion during pruning or before the SDP is
  assembled is `Unknown` with a reason saying where.  (The cheap
  refutation search stays unbudgeted: a counterexample is decisive.)
- **NTT**: `ntt` / `intt` / `convolution_ntt` validated the prime and
  re-derived the primitive root (three factorisations) once *per
  transform*; a convolution now plans once.  `convolution_ntt` with an
  empty operand validates its modulus like `ntt` does.
- **No-panics ratchet**: `tests/unit/test_no_panics.rs` stopped scanning a
  file at its first `#[cfg(test)]` *line*, so a test-only helper `fn` in
  the middle of a file hid everything after it — twelve library panic
  sites in `codegen.rs`, `gruntz.rs` and `factor_zassenhaus.rs`.  The
  ratchet now stops only at the `#[cfg(test)] mod` and all twelve sites
  are gone (non-panicking `let … else` paths and `ComputationFailed`
  invariants).  `GenPoly::div_rem` no longer `assert!`s on a zero divisor
  (`try_div_rem` observes it).

### Infrastructure

- `symplex` and `symplex-build` at 0.11.1; `symplex-macros` unchanged at
  0.3.2.  New test group `tests/v11/` (one module per review track, 44
  tests).  README refreshed for 0.11.

## [0.11.0] - 2026-09-19

### Added

- **`symplex::stats` — symbolic probability and statistics** (the
  counterpart of `sympy.stats`).  A `RandomVariable` is a symbol with a
  `Distribution`; the queries are exact wherever the parameters are:
  `mean`, `variance`, `std`, `moment(n)`, `central_moment`, `skewness`,
  `kurtosis`, `expectation(&g)` (polynomial `g` through closed-form raw
  moments — `E[X² + 3X] = 1` for a standard normal — else exact
  integration / summation over the support), `probability(&event)` for
  relations and their conjunctions (`P(Y > 2) = 17/81` for
  `Binomial(5, 1/3)`; the closed-form CDF is used before integration),
  `density`, `cdf`, `mgf`, `characteristic_function`, `quantile`,
  `median`, `entropy`, and seeded `sample` (`stats::Rng`, SplitMix64;
  inverse transform or cumulative sums).
  - Continuous families (each with support, density, closed-form
    moments where they exist, CDF, MGF, quantile and entropy, textbook
    formulas cited): `Normal`, `Uniform`, `Exponential`, `Gamma`,
    `ChiSquared`, `Beta`, `Cauchy` (moments honestly divergent),
    `Laplace`, `Logistic`, `LogNormal`, `StudentT`, `Weibull`, `Pareto`,
    `Triangular`.
  - Discrete families: `Bernoulli`, `Binomial` (all raw moments via
    Stirling numbers), `Poisson` (Touchard polynomials, CDF through the
    upper incomplete gamma), `Geometric`, `NegativeBinomial`,
    `Hypergeometric`, `DiscreteUniform`, `Die`, and **`Finite`** tables
    with arbitrary (non-integer) values (SymPy `FiniteRV`).
  - Several variables under independence: `stats::{expectation,
    variance, covariance, correlation}` over polynomials in the symbols,
    `stats::probability` on rectangles and on `X < Y` for two normals
    (`1/2` exactly), `sum_distribution` (Normal, Binomial, Poisson,
    NegativeBinomial, Gamma/Exponential/χ² closures),
    `conditional_expectation` / `conditional_probability`
    (`E[X | X > 0] = √(2/π)`), `entropy`.
  - Every constructor has a `try_` twin validating numeric parameters;
    `Support` and the family enums are `#[non_exhaustive]`.  All
    reference values in `tests/v10/` come from SymPy 1.14 (~130 tests).
- `Context::bool_true()` / `bool_false()` (SymPy `S.true`/`S.false`): the
  catch-all branch of a `piecewise`.

### Infrastructure

- `symplex` and `symplex-build` at 0.11.0; `symplex-macros` unchanged at
  0.3.2.  New test group `tests/v10/`.  Book: "Probability and
  Statistics" guide page.

## [0.10.1] - 2026-09-19

### Added

- **`Polytope::clip(&h) -> Clip`** (a downstream generator's request):
  the vertex sets of `P ∩ {h ≥ 0}` and `P ∩ {h ≤ 0}` from the cached
  vertices and their **tight sets**, without re-enumerating — crossings
  are computed on the edges, and adjacency is decided by the exact rank
  of the shared tight normals, which is correct for degenerate vertices
  too (verified against full enumeration on random 2–4-D cells including
  cubes cut through vertices, a pyramid with a degenerate apex and the
  4-D cross-polytope).  `Clip::{pos, neg, on}`, `pos_is_full_dimensional`
  / `neg_is_full_dimensional` (exact rank, no LP), and
  `pos_polytope` / `neg_polytope` returning the halves with their vertex
  cache **pre-filled** so a following `volume()` enumerates nothing.
  Also `Polytope::vertices_with_tight()` (`TightVertex = (point, tight
  indices)`) and `is_full_dimensional_from_vertices()`.  Per-candidate cut
  geometry in the generator: 0.372 s → 0.034 s (11×), identical output.

### Changed

- **The exact simplex is faster again, with unchanged pivot paths.**
  Profiling the certificate pipeline showed arithmetic *width*, not pivot
  count, was the cost: 97% of certificate LPs outgrow `i64` and the 4% that
  outgrew `i128` (peaks of 130–190 bits) took half the simplex time on
  `BigInt`.  Now: Jebelean exact division for `i64` cells (inverse
  computed once per pivot, verified by one exact multiply), hoisted
  divisor inverses for `i128`, a new **256-bit fixed-width cell** (`W256`,
  4×64-bit limbs with 512-bit intermediates) in the chain `i64 → i128 →
  W256 → BigInt`, heap-free scaling of small rationals, and lazily built
  stage bases in `PolyhedronProver` (651 ms → 45 ms per prover; only the
  stages a goal reaches are built).  Certificate pipeline on the n = 5
  floor generator: 3.83 s → 1.66 s; `poly_cert_bench` 2.3–7.4 ms → 0.3–0.5
  ms per goal.  Byte-identical on 4,000 random LPs and on the generator's
  Mathlib-compiled output.  A warm-started (dual simplex) design was
  measured and set aside: it could only serve the `λ = 1` stages and
  would land on different degenerate-optimal vertices, changing
  certificates.
- `tracing::debug!` events `linprog attempt` (cell type, overflow, µs),
  `stage basis built`, `refutation`, `certificate re-verified`, and
  `build_micros` on `polyhedron stage LP`.

## [0.10.0] - 2026-09-19

### Breaking

- `linprog::LpStatus` gained the variant **`BudgetExhausted`** (an LP
  stopped by a [`Budget`](#budget) — deadline or pivot cap — reports it as
  a status, not an error); exhaustive matches need an arm.
- `lean::Tactic` gained the variant **`Apply { head, args }`**
  (`Tactic::apply(head, args)`: an application whose argument list the
  renderer wraps, never splitting an argument); exhaustive matches need an
  arm.
- `lean::Decl` gained the field **`preamble: Vec<String>`** (lines such
  as `set_option maxHeartbeats 400000 in` and a comment emitted before
  the doc comment); 0.8 struct literals need the field — or use the new
  `Decl::new(kind, name, statement, body)` with `with_binders`,
  `with_doc`, `with_preamble`.

### Added

- **A budget on a single prover call** (a downstream generator's request:
  a deep cell at the degree-3 pairwise stage could run for minutes with
  nothing able to stop it).  `linprog::Budget { deadline, max_pivots }`
  (`#[non_exhaustive]`; `Budget::within(Duration)`, `::deadline(Instant)`,
  `::max_pivots(n)`), `LpProblem::with_budget`; the deadline is checked at
  every pivot and the pivot count spans all stages and the `i64 → i128 →
  BigInt` fallback chain.  `PolyhedronOpts::{with_time_limit(Duration),
  with_deadline(Instant), with_max_pivots(n)}` — a time limit is converted
  to a deadline when each `prove`/`prove_empty` starts, so one prover can
  be reused with a fresh per-call budget; on exhaustion the outcome is
  `Unknown(PolyhedronUnknown { budget_exhausted: Some(BudgetHit::Deadline
  | MaxPivots), .. })` and its `Display` says so.  `SosOpts::{with_time_limit,
  with_deadline}` for the interior-point and facial-reduction loops.
  Measured: a 50 ms limit returns at 50.0 ms; without a budget every pivot
  path is byte-identical (4,000-LP check).
- `PolyhedronProver::prove_poly` accepts a goal whose generator list has
  **unused** extra generators (exponent 0 in every term — a parameter
  carried on a row where it does not occur); only a foreign generator
  that actually occurs is an `InvalidArgument`.
- **Number theory** (`ntheory`): `nthroot_mod` for **any** modulus
  (Johnston's generalised root algorithm per prime, Hensel lifting, CRT),
  `quadratic_residues`, `is_nthpow_residue`, `polynomial_congruence`
  (roots of an integer polynomial mod `m`), `multiplicity`, `primenu`,
  `primeomega`, `primorial` / `primorial_up_to`,
  `continued_fraction_reduce` (+ `_periodic`, `_periodic_ex` → the
  quadratic surd), `is_carmichael`, `is_amicable`,
  `binomial_coefficients` / `_list`.
- **Discrete transforms** (`discrete`, exact over `Ratio<BigInt>`):
  `convolution` (linear, `_cyclic`, `_subset`, `_ex` over `Ex`), `ntt` /
  `intt` / `convolution_ntt` (number-theoretic transform for a prime with
  `len | p − 1`), `fwht` / `ifwht`, `mobius_transform` /
  `inverse_mobius_transform` (+ superset variants).  No floating-point
  FFT, by design.
- **Parsing**: `Context::parse_bool` (relations `< <= > >= == !=`,
  `and`/`&`, `or`/`|`, `not`/`~`, `True`/`False`, SymPy's `Eq(…)`/`And(…)`
  forms) and `Context::parse_implicit` (`sin x`, `2 sin x`, `sin 2x`,
  `x(x + 1)`; the ambiguity rules are in the docs).
- **Interchange and code generation**: `Ex::to_mathml` (Presentation
  MathML mirroring the LaTeX printer's parenthesisation; byte-identical to
  SymPy's on the checked cases), `Ex::to_srepr` and `Ex::to_dot`
  (SymPy `srepr` / `dotprint`, total, derived from `ExprTree`),
  `Ex::{to_python, to_numpy, to_julia}` and `{to_python_fn, to_numpy_fn,
  to_julia_fn}` (one table-driven printer with shared CSE; generated
  Python is executed against `eval_f64` in the tests; functions a target
  lacks are `NotImplemented`, never a guess).

### Infrastructure

- `symplex` and `symplex-build` at 0.10.0; `symplex-macros` unchanged at
  0.3.2.  `tests/v09/` complete (`ntheory_discrete`, `output`).

## [0.9.0] - 2026-09-19

A **comprehensiveness** release: the first pass over the gaps a SymPy user
hits in the first hour, taken from a module-by-module survey against
SymPy 1.14 (reference values from that SymPy are cited in the tests).
Additive over 0.8.2.

### Added

- **Algebraic numbers and polynomial algebra on `Ex`**
  (`api::expr_algebraic_ext`): `minimal_polynomial(&var)` (`√2 + √3` →
  `x⁴ − 10x² + 1`; `∛2`, `(1 + √2)⁻¹`, `√(3 + 2√2)`, the golden ratio),
  `gcd_all` / `lcm_all` (multivariate over ℚ, no variable named),
  `Ex::groebner(&polys, &vars, order)` and `reduce_modulo` with
  `MonomialOrder::{Lex, GrevLex}` (in the prelude), `real_roots(&var)` /
  `root_of(&var, k)` (rational roots exact, the others as ordered
  `RootOf` nodes), `factor_mod(&var, p)` (factorisation over GF(p), odd
  prime `p`), and `resultant_symbolic` / `discriminant_symbolic` for
  polynomials whose other coefficients are symbolic (Sylvester
  determinant: `disc(ax² + bx + c) = b² − 4ac`).
- **24 special functions**, each with constructor, exact special values,
  derivative, arbitrary-precision `evalf` (verified at 40 digits against
  mpmath on every branch), `Display`, LaTeX and `parse` support:
  `erfi`, `erfinv`, `erfcinv`, `expint(n, x)` / `E1`, `Shi`, `Chi`,
  `fresnels`, `fresnelc`, `lowergamma`, `uppergamma`, `polylog` (with
  `Li₂(½)` and the `s ≤ 0` rational values), `dirichlet_eta`, `airyai`,
  `airybi`, `airyaiprime`, `airybiprime`, `elliptic_k`, `elliptic_e`,
  `elliptic_f`, `elliptic_pi` (Carlson forms), `gegenbauer`, `jacobi`,
  `assoc_legendre`, `assoc_laguerre` (polynomial expansion for integer
  degree).  `integrate` now reaches `∫e^{ax²+bx+c}` for `a > 0` (`erfi`),
  `∫sinh(x)/x = Shi(x)` and `∫cosh(x)/x = Chi(x)`.  `expr!` accepts all
  of them (multi-argument ones in SymPy's `f(params…, x)` order).  Lean
  rendering of these is `NotImplemented` (no Mathlib spelling); codegen
  likewise.
- **Function analysis on `Ex`** (`api::expr_calculus_util_ext`, SymPy's
  `calculus.util`): `singularities`, `stationary_points`, `maximum` /
  `minimum` on a union of intervals (stationary points, endpoints,
  one-sided limits; `±∞` allowed), `is_increasing` / `is_decreasing` /
  `is_strictly_*` / `is_monotonic` / `is_convex` (exact Sturm route for
  polynomial and rational derivatives; three-valued, never a guess),
  `periodicity` (`sin(2x) + cos(3x)` → `2π`), `function_range`.
- **Matrices**: `singular_values`, `condition_number`, `rank_decomposition`
  (`A = C·F`), `hessenberg` (`(H, P)` by Gaussian similarity, exact over
  ℚ), `companion`, `jordan_block`, `permanent` (Ryser / subset DP),
  `row_insert` / `col_insert` / `row_del` / `col_del` / `permute_rows` /
  `permute_cols`, `inv_mod`, `matrix_log` (Jordan form, defective blocks
  included), `casoratian`; `ZMatrix::{lll, lll_default,
  lll_with_transform}` with exact rational Gram–Schmidt
  (`normalforms::lll`), `QMatrix::{rank_decomposition, pinv, hessenberg}`,
  `ExactMatrix::permanent`.

### Changed

- `Matrix::pinv` is defined for **every** matrix: a rank-deficient input
  goes through the full-rank factorisation `Fᵀ(FFᵀ)⁻¹(CᵀC)⁻¹Cᵀ` (SymPy:
  `[[1,2],[2,4]].pinv() = (1/25)·[[1,2],[2,4]]`) instead of returning
  `ComputationFailed`.
- `∫e^{x²}` and friends are no longer unevaluated `Integral` nodes (see
  `erfi` above).

### Fixed

- A random-LP property test boxed the variables at a fixed `±50`, which
  one seed showed can exclude the whole feasible region (`x₃ ≥ 52`); the
  box is now placed around a feasible vertex.  The solver's verdicts were
  correct.

### Infrastructure

- `symplex` and `symplex-build` at 0.9.0; `symplex-macros` at 0.3.2
  (new function names for `expr!`; the unreachable arm is a compile
  error).  New test group `tests/v09/` (algebraic, calculus_util, matrix,
  special; `ntheory_discrete` and `output` reserved for the next pass).

## [0.8.2] - 2026-09-19

### Changed

- `prove_sos` prunes its Gram basis by the **Newton polytope**: a monomial
  is kept only if its doubled exponent lies in the convex hull of the
  goal's support (one small exact LP per candidate), which is exactly the
  set of monomials that can occur in a sum-of-squares decomposition
  (Reznick) — so nothing provable is lost, and sparse goals fit the
  `max_basis` budget: `x⁸ + y⁸ + 1` needs 6 basis monomials instead of 45.
  Dense goals are unchanged (the eight pinned Mathlib shapes are
  byte-identical; the 120-case random stress is still 119 proved, the
  same one unknown).

## [0.8.1] - 2026-09-19

### Changed

- **`symplex-macros` 0.3.1.**  `syn` is now depended on with an explicit,
  minimal feature set (`parsing`, `printing`, `proc-macro`, `derive`,
  `full`; `default-features = false`): `full` — which the `rule!` macro's
  `if <closure>` condition needs — was previously enabled only
  transitively through `tracing-attributes`, and `extra-traits` /
  `clone-impls` were unused.  `matrix!` rejects an empty literal at
  compile time (a ragged one already was) and its expansion no longer
  contains an `.expect(...)`: the shape is checked by the parser, so the
  matrix is built infallibly.  The doc examples of `expr!`, `matrix!` and
  `eq!` show the actual `ctx,` first argument.  Two new `trybuild`
  snapshots (`tests/ui/matrix_{empty,ragged}.rs`).

## [0.8.0] - 2026-09-19

### Added

- **Structured Lean proofs: `lean::{Block, Tactic, Proof, Decl,
  DeclKind}`.**  A small model of a tactic proof — `Tactic::have(name,
  ty, Proof::term(…) | Proof::by(block))`, `Tactic::bullet(block)`,
  `Tactic::raw(text)` — whose `Block::render(indent)` places every line
  from its *tactic column* (a `· ` bullet moves it by two; a `by` block
  sits two further in) and wraps long lines past it, so a generator that
  stitches many certificates into one lemma no longer counts spaces or
  risks a tactic silently joining the wrong block.  `Decl` renders a
  `theorem`/`lemma`/`example` header in Mathlib's style (binders packed,
  ` :` closing the binder lines, statement on its own line, ` := by`) with
  an optional doc comment.  `PolyhedronLeanSteps::block()` returns a
  certificate's closing steps as a `Block` (its `have hg : … := by` with
  the `linarith` inside the `by`), and `to_block` is now that block
  rendered — byte-identical to before.  The renderer's output for a
  downstream generator's leaf shape (a `refine … ?_` call, bullets of
  wrapped `have hg` certificates) is pinned to text that compiled against
  Mathlib.
- `lean::lean_ident` is public: a plain identifier when the name is one,
  `«…»`-quoted otherwise.
- `Tactic::introduced_names()`: the `have` names a tactic introduces,
  recursively.

### Infrastructure

- `symplex` and `symplex-build` at 0.8.0; `symplex-macros` unchanged at
  0.3.0.  Additive over 0.7.2.

## [0.7.2] - 2026-09-19

### Changed

- `PolyhedronProver` runs its cheapest LP stage **before** the exact
  refutation (ten sampled parameter values, one small LP each), so the
  majority of goals — true ones certified at the first stage — never pay
  for refutation; a certified goal has no counterexample, so outcomes are
  exactly those of "refute first".  Refutation itself now evaluates the
  goal and hypotheses through exact `MultiPoly` arithmetic instead of the
  expression arena.  n = 5 floor generator: 25 s → 21 s, output identical
  to the Mathlib-compiled 0.7.1 file (cumulative since 0.6.0: 103 s →
  21 s).

## [0.7.1] - 2026-09-19

### Changed

- **Hybrid arithmetic in the exact simplex.**  The fraction-free tableau
  is generic over its cell type and runs on `i64` cells first, then `i128`
  cells with exact 256-bit intermediates (a hand-rolled 128×128→256
  multiply, Jebelean exact division by the modular inverse, 256-bit
  comparison), and only on the first value that does not fit does it
  solve the problem again on `BigInt` cells.  Every decision is a sign
  test or an exact comparison of products, so all three take the same
  pivot path and give the same answer — verified byte-for-byte on 4,000
  random LPs and on the pinned Mathlib fixtures.  Measured on a
  downstream generator: the entries of its final tableaux have median
  67 bits and p90 99, so `i64` alone fit 38% of its 18,000 LPs and `i128`
  fits 99%; certificate LP time 8.3 s → 2.3 s, the whole run 33 s → 25 s.
- **Anti-cycling policy.**  Bland's rule used to take over permanently
  after the *first* degenerate pivot; the certificate LPs are degenerate
  from the start (zero right-hand sides), so they walked Bland's slow
  path throughout.  Dantzig's rule now stays in force until twelve
  consecutive degenerate pivots, then Bland's rule runs until the next
  improving pivot — still provably finite.  Handelman degree 8 on a
  2-variable box: 34,763 pivots / 92 s → 3,683 pivots / 11 s.  Optimal
  objectives and statuses are unchanged on the 4,000-LP check; 24 of them
  now report a different (equally optimal) vertex or a different (equally
  valid) Farkas vector, and one facet of the n = 5 floor generator's
  output uses a different hypothesis set — the generated file compiles
  against Mathlib.
- `PolyhedronProver` emits a `tracing::debug!` event per stage LP
  (`symplex::certificates::polyhedron`: degree, rows, cols, status,
  microseconds); `linprog` reports fallbacks to `BigInt` at `debug` and
  final tableau growth at `trace` under `symplex::linprog::growth`.

## [0.7.0] - 2026-09-19

### Breaking

- **One `certificates::Outcome<C, U>` for every prover.**  `BoxOutcome`,
  `HalfLineOutcome`, `PolyhedronOutcome` and `SosOutcome` are now type
  aliases of it (`Proved(C)` / `Refuted { point, value, param_value }` /
  `Unknown(U)`), so `PolyhedronOutcome::Proved(c)` still reads as before.
  What changes: `Refuted.point` is `Vec<(Ex, Q)>` everywhere (was
  `Vec<Q>` for boxes and `Q` for half-lines) and the variant is
  `#[non_exhaustive]` — patterns need `..`; the `Unknown` payloads are the
  structs `BoxUnknown { farkas, degree }`, `HalfLineUnknown {
  max_polya_power }`, `PolyhedronUnknown { degree, lambda_degree, pairwise
  }`, `SosUnknown { reason }` (all `#[non_exhaustive]`, all `Display`) —
  patterns become `Unknown(u)`.
- The Handelman box certificate struct `certificates::Certificate` is
  renamed **`BoxCertificate`** (`CertificateData` → `BoxCertificateData`);
  `certificates::Certificate` is now the **trait** (`goal`, `verify`,
  `to_lean`, `to_lean_with`, `to_json`, `from_json`) implemented by all
  five certificate types.  Inherent methods are unchanged.
- `lean::LeanOpts`, `certificates::PolyhedronOpts` and
  `certificates::SosOpts` are `#[non_exhaustive]`: struct literals
  (including `..Default::default()`) no longer compile outside the crate;
  use `::default()` with the `with_*` builders or assign fields on a `mut`
  default.  Adding an option is no longer a breaking change.
- Functions that could panic on their arguments now return `Result`
  (found by the panic audit below): `StateSpace::{controllability_matrix,
  observability_matrix, discretize_zoh}` (were infallible),
  `StateSpace::{riccati_residual, ackermann}` (were `Option`),
  `robotics::homogeneous`, and `dynamics::{total_time_derivative,
  euler_lagrange, mass_matrix, christoffel_symbols, coriolis_matrix,
  manipulator_equation}`.  `StateSpace::char_poly` and
  `matrix_decomp::wronskian` return NaN instead of panicking on an
  ill-shaped model / empty list (new `try_char_poly`, `try_wronskian`
  return the error); `is_controllable` / `is_observable` are `false` for an
  ill-shaped model; `ode::solve_ode_system{,_nonhomogeneous}` return `None`
  where they could panic.

See `book/src/reference/migrating-0.7.md` for the one-line fix to each.

### Added

- `Outcome::{is_refuted, is_unknown, into_certificate, refutation, unknown,
  map_certificate}`; `Display` for outcomes.
- `RealLineCertificate::{goal, to_data, from_data, to_json, from_json}`,
  `RealLineCertificateData`, and `Display`.
- Builders `PolyhedronOpts::{with_max_degree, with_max_lambda_degree,
  with_pairwise, with_staged}` and `SosOpts::{with_max_basis,
  with_max_iterations, with_rounding_digits, with_max_facial_reductions}`.
- **No-panic policy and ratchet.**  `CONTRIBUTING.md` spells out the
  practical policy (validate at the boundary, `Result` for failure, `Option`
  for absence, `debug_assert!` for invariants, `std`-style `try_` siblings
  for indexing; error plumbing measured at zero cost);
  `tests/unit/test_no_panics.rs` counts `unwrap`/`expect`/`panic!`/
  `unreachable!` in library code and fails on any increase — or on an
  allowlist that is no longer tight.  108 sites removed; the allowlist is
  the two documented logic errors, the arena's `u32` index conversion and
  the compile-time `const_assert_dim!`.

### Fixed

- `matrix_decomp::wronskian` panicked when the derivatives exceeded the
  expression budget (reachable from user input); it now returns NaN and
  `try_wronskian` reports the error.

### Infrastructure

- `symplex` and `symplex-build` at 0.7.0; `symplex-macros` unchanged at
  0.3.0.  Pinned Mathlib-compiled fixtures byte-identical to 0.6.1.

## [0.6.1] - 2026-09-19

### Added

- `PolyhedronCertificate::used_hyps()`: the indices of the hypotheses the
  identity actually uses, so a generated lemma can list exactly those in
  its signature (previously recoverable only by scanning the emitted Lean
  for hypothesis names).
- `PolyhedronProver::prove_poly(&Poly)`: prove a goal that is already an
  exact polynomial, skipping the expression round trip; its generators may
  be any subset of the prover's in any order (a tool's `(j, r, t)` against
  the prover's sorted `(r, t, j)`).
- `MultiPoly::{as_constant, affine_form, eval_var, to_ex}`: the value of a
  constant polynomial; a degree-≤ 1 polynomial as `(coefficients,
  constant)`; substitution of a value for one variable that **keeps** the
  variable count (unlike `substitute`, which drops the variable and shifts
  the indices — the natural operation for instantiating a parameter); and
  the bridge to an `Ex` over named symbols.  `MultiPoly` and the rational
  type `Q` are re-exported from the prelude.
- `Polytope::is_full_dimensional()` and `Polytope::interior_point()`: one
  exact LP (the largest common slack), instead of testing `volume() > 0`;
  defined for unbounded polyhedra too.  `HalfSpace::{value_sign, is_tight,
  is_trivial, normalized, same_hyperplane}` — gcd-free sign tests and the
  canonical hyperplane key that identifies a cut with its flip and its
  rescalings.

### Changed

- **`Polytope::vertices` is 10× faster and cached.**  The enumeration runs
  in integer arithmetic throughout: half-spaces are scaled to integers
  once, only *distinct* hyperplanes are combined, each `n × n` system is
  solved by the fraction-free kernel (which yields the point as `X / D`
  directly) and containment is the sign of `a·X + b·D` — no rational
  reduction until the accepted vertices are returned.  The vertex list is
  cached on the polytope (`Clone` carries it; `PartialEq`/`Debug` ignore
  it).  `Polytope::volume` enumerates vertices once and hands each facet
  its own vertices (those on its hyperplane, projected) instead of
  re-enumerating at every level of the recursion; `is_bounded` recognises a
  description with axis-parallel bounds on every coordinate without LPs.
  `HalfSpace::contains` / `Polytope::contains` use the gcd-free sign test.
  Profiled on a downstream decision-tree generator (three free
  coordinates, 49 leaves): 103 s → 34 s with byte-identical output; the
  remaining time is the certificate LPs.
- `ParametricPolytope::at` instantiates through exact `MultiPoly`
  arithmetic rather than the expression arena (identical results; verified
  against the symbolic route on random families).

### Fixed

- `lean::wrap_lean` measures its continuation indent from the line's
  *tactic column* (past `· ` / `. ` bullets), not from the leading spaces.
  A bullet's tactics sit two columns right of the `·`, so the old `+2`
  put a wrapped `· have … := by tac` continuation at the same column as
  the following tactic — Lean then swallowed that tactic into the inner
  `by` block (`expected '{' or indented tactic sequence`), or rejected a
  wrapped application argument (`unknown tactic`).  Both shapes were
  compiled against Mathlib before and after; plain (non-bullet) lines and
  the pinned certificate fixtures are unchanged.

### Infrastructure

- `symplex` and `symplex-build` at 0.6.1; `symplex-macros` unchanged at
  0.3.0.  Additive over 0.6.0 (`cargo semver-checks`: no semver update
  required).  End-to-end check: a downstream Lean generator built against
  this tree reproduces its 0.6.0 output byte-for-byte apart from the
  `wrap_lean` bullet fix, and the generated file compiles against Mathlib.
- `CONTRIBUTING.md`: no Cargo feature flags by design; the explicit
  context argument of `expr!` and friends is deliberate.

## [0.6.0] - 2026-09-18

### Added

- **Sums-of-squares certificates** (`certificates::prove_sos(goal, &vars,
  &SosOpts)`, `is_sos`): prove `g ≥ 0` on all of ℝⁿ by an exact
  decomposition `g = Σₖ dₖ·pₖ²` with rational `dₖ > 0` and
  rational-coefficient `pₖ` — the class of goals the box, half-line and
  polyhedron certificates could not reach (`(x − 1)² + (y − 1)²`, the
  AM–GM form `x⁴ + y⁴ + z⁴ + 1 − 4xyz`, …).  Outcomes
  `Proved(SosCertificate)` / `Refuted { point, value }` (exact rational
  point, found by a grid and a rationalised numerical minimiser) /
  `Unknown { reason }` (Motzkin's polynomial, odd degree, or a search that
  did not converge — never a wrong `Proved`).
  - The pipeline is Peyrl–Parrilo made exact: the Gram SDP `g = mᵀQm`,
    `Q ⪰ 0` is solved numerically by a small dense primal–dual
    interior-point method (HKM direction, Mehrotra predictor–corrector,
    exact-to-the-boundary steps; no external solver) whose zero objective
    makes it converge to the analytic centre; the solution is rounded,
    projected back onto the coefficient constraints exactly (rational
    least-norm correction) and tested for positive semidefiniteness with
    the rational `QMatrix::ldl_psd`, whose factorisation *is* the
    decomposition.
  - Goals with real zeros have only singular Gram matrices; the search then
    performs **facial reduction**: the numerical kernel is made exact
    either directly (rational kernel) or through its integer relations
    (LLL on the kernel lattice, with Newton-refined zeros of the goal
    providing a double-precision kernel), the problem is restricted to the
    face `Q = B Q' Bᵀ` and re-solved, up to three times.  Sums of two or
    three random squares with irrational common zeros are recovered
    exactly (119 of 120 random cases through degree 6 in two and three
    variables).
  - `SosCertificate::{goal, vars, basis, gram, squares, rank, identity,
    verify, lean_hints, to_lean, to_lean_with, to_data, from_data,
    to_json, from_json}` (`from_*` re-verify), `Display` as
    `goal = d₁·(p₁)² + …`.
  - Lean export: `have h : goal = d₁ * (p₁) ^ 2 + … := by ring` then
    `rw [h]; positivity` — two deterministic steps, no search.  Eight
    shapes (squares with a common zero, positive definite quadratics and
    quartics, a perfect square, a product of squares, univariate, three
    variables, AM–GM) compile against Mathlib (Lean 4.30.0) with
    `linter.style.longLine` on; the emitted text is pinned to that file
    (`tests/fixtures/sos_certificates.lean`).
- `lean::wrap_lean` never breaks between `^` and its exponent.
- `Poly::new` docs point to `try_new` for the failure reason.

### Infrastructure

- `symplex` and `symplex-build` at 0.6.0; `symplex-macros` unchanged at
  0.3.0.  Additive over 0.5.0.

## [0.5.0] - 2026-09-18

### Breaking

- `certificates::PolyhedronOutcome::Refuted` gained the field
  `param_value: Option<Q>` (the sampled parameter value at which the
  counterexample was found).  Patterns must add `..` or bind it.
- `lean::LeanOpts` gained the fields `single_fraction` and `symbol_text`
  (as announced in 0.4.0: use `..Default::default()` or the `with_*`
  builders; literals naming every field break).

### Added

- **`certificates::PolyhedronProver`**: `PolyhedronProver::new(&hyps,
  param, &opts)?` parses the hypotheses and builds every stage's product
  basis once; `.prove(&goal)` / `.prove_empty()` then certify any number
  of goals against them (accessors `hyps`, `gens`, `parameter`, `opts`).
  `prove_nonnegative_on_polyhedron` and `prove_polyhedron_empty` are now
  one-line wrappers over it.  A goal mentioning a symbol absent from the
  hypotheses is an `InvalidArgument`.
- `LeanOpts::symbol_text` (+ `with_symbol_text(name, text)`): render a
  symbol as given Lean text everywhere it occurs — `("J", "(j : ℝ)")` for
  a parameter that is a cast natural in the surrounding proof.  Applied
  by `Ex::to_lean_with` and therefore by every certificate emitter
  (goals, hypotheses, `λ`, `hg`); hypothesis *names* such as `e1J` are
  untouched.  In a full theorem the binder keeps the plain identifier.
- `LeanOpts::single_fraction` (+ `with_single_fraction`): combine over a
  common denominator before rendering, so an `expand`ed rational function
  prints as `(-(8 * j) - 2) / (7 * j + 4)` instead of
  `-(8 * j / (7 * j + 4)) - 2 / (7 * j + 4)`.
- `PolyhedronLeanSteps::to_block(indent)` now re-flows its lines to
  Mathlib's width (indent included) and `to_block_width(indent, width)`
  takes an explicit width; `lean::wrap_lean` never starts a continuation
  line with `:=`, so `have hg : … := by` keeps its `:= by`.
- **`polytope::ParametricPolytope`**: a family `{x : hₖ(j, x) ≥ 0}` with
  half-spaces affine in `x` and polynomial in one parameter.  `at(&j)`
  instantiates exactly; `polytope_at` / `vertices_at` / `volume_at` /
  `is_empty_at` / `contains_at` cache per sample; `clear_cache`.
- `Polytope::volume` works in **any dimension** (was `≤ 3`): exact facet
  decomposition around the vertex centroid, recursing on each facet's
  exact `(n − 1)`-dimensional H-representation; duplicate or rescaled
  facets are counted once.  Verified on hypercubes and simplices up to
  dimension 5 and the 4-D cross-polytope.
- `QMatrix::ldl_psd()` (exact `L·D·Lᵀ` of a PSD matrix, `None` if not
  PSD), `QMatrix::is_positive_semidefinite()`, `QMatrix::is_symmetric()`.

### Infrastructure

- `symplex` and `symplex-build` at 0.5.0; `symplex-macros` unchanged at
  0.3.0.  The three new `lean_steps` skeleton shapes (cast parameter with
  long names and a wrapped `have hg`, emptiness with `K` chains,
  `prefer_subtraction`) compile against Mathlib.

## [0.4.0] - 2026-09-18

### Breaking

- `Ex::roots_count_real` (the 0.3 alias) is removed; call
  `count_real_roots_in` on `Ex` or `Poly`.
- `lean::LeanOpts` gained the field `prefer_subtraction`.  Struct literals
  must add `..Default::default()` (`LeanOpts { real_type: "ℚ".into(),
  ..Default::default() }`) or use the new builders
  `with_real_type` / `with_ascribe_integers` / `with_prefer_subtraction`.
  Further fields may be added in minor releases.

### Added

- **Certificates on a parametric polyhedron**
  (`certificates::prove_nonnegative_on_polyhedron(goal, hyps, Some((&j,
  &j0)), &PolyhedronOpts)` and `prove_polyhedron_empty`): prove `g ≥ 0`
  on `{hₖ(j, x) ≥ 0}` for every real `j ≥ j₀` — or that the set is empty
  — by the exact identity `λ(j)·g = Σ μ·jᵃ(j − j₀)ᵇ·hₖ + Σ μ·jᵃ(j − j₀)ᵇ
  + μ₀` (optionally `+ Σ μ·hₖhₗ`), `λ(j) = 1 + Σ νₐ jᵃ`, all `μ, ν ≥ 0`.
  The polynomial multiplier `λ` on the goal is what makes `j`-dependent
  facets certifiable (their Farkas multipliers are rational functions of
  `j`).  Outcomes `Proved(PolyhedronCertificate)` / `Refuted { point,
  value }` (an exact point of the set, found by sampling `j` and
  minimising an affine goal with the exact LP) / `Unknown { degree,
  lambda_degree, pairwise }`.  The search is **staged** (degree-1
  multipliers with `λ = 1` first, then higher degrees, pairwise products
  last; `PolyhedronOpts::single` for one LP) and every certificate is
  re-verified with exact polynomial arithmetic.  `param = None` gives a
  plain Farkas / pairwise certificate on a fixed polyhedron.
  - `PolyhedronCertificate::{goal, hyps, parameter, terms, lambda,
    lambda_coeffs, lambda_is_one, degree, uses_pairwise,
    proves_emptiness, product_expr, identity, verify}`, `Display` with
    the hypotheses abbreviated `hₖ`.
  - Lean export in the shape a hand-written proof uses: `to_lean(name)`
    emits a theorem with `hj : j₀ ≤ j`, `h0 : 0 ≤ h₀`, …, derives `hJ0`
    / `hK0` when needed, one `have … := mul_nonneg …` per product
    (`h0K`, `h0JK`, `h0xh1`, `pJJ`), and closes with `linarith only […]`
    — through `have hg : 0 ≤ λ * g` and `nonneg_of_mul_nonneg_right`
    when `λ ≠ 1`; emptiness certificates conclude `False`.
    `lean_steps(&PolyhedronLeanNames { hyps, param_nonneg, shift_nonneg },
    &opts)` returns the same `have` lines, hint names and closing block
    (`PolyhedronLeanSteps`, `to_block(indent)`) for an existing proof
    skeleton.  Fifteen shapes (λ = 1; λ of degree 1 and 2 on `j` or on
    `j − j₀`; `j₀ > 0`, `j₀ = 0`, `j₀ < 0`; mixed `J`/`K` chains; pairwise
    products with and without a parameter; emptiness with and without `λ`;
    pure parameter powers `pJJ`, `pJK`, `pKK`; no parameter) compile
    against Mathlib (Lean 4.30.0) with
    `linter.style.longLine` on; the emitted text is pinned to that compiled
    file (`tests/fixtures/polyhedron_certificates.lean`).
- **`symplex::polytope`**: exact convex polyhedra in ℚⁿ from half-spaces
  `a·x + b ≥ 0`.  `Polytope::{new, from_rows, from_exprs, to_exprs,
  halfspaces, contains, with_halfspace, split, is_empty, any_point,
  bounding_box, is_bounded, vertices, irredundant, vertex_centroid,
  volume}` (vertices by `QMatrix::solve` over `n`-subsets, emptiness and
  bounds by the exact LP, volume for `n ≤ 3`); `HalfSpace::{value,
  contains, flipped}`.  Meant for the geometry around certificate
  searches (cells of a decision tree, cuts, containment), not for large
  polyhedra.
- `Poly::try_new(expr, gens) -> Result<Poly, SymplexError>`: `Poly::new`
  with the reason for failure — which generator sits inside a function,
  under a negative power (a rational function), under a fractional or
  symbolic power, or in an exponent.
- `Poly::terms_iter()` (borrowed `(&[u32], &Ex)` pairs, no allocation) and
  `Poly::coeffs_rational() -> Option<Vec<Ratio<BigInt>>>`.
- `LeanOpts::prefer_subtraction`: a sum with exactly one negated term is
  printed as a subtraction with that term last (`(1 / 2 : ℝ) - r` instead
  of `-r + (1 / 2 : ℝ)`), so generated hypotheses match hand-written ones
  syntactically; `with_real_type` / `with_ascribe_integers` /
  `with_prefer_subtraction` builders.
- `HalfLineCertificate::lean_hints(hk, &opts)`: the hint list of the Lean
  proof (`hk`, `pow_nonneg hk n`, `mul_nonneg (sq_nonneg g) (…)`) for a
  caller's proof skeleton, with the caller's name for `0 ≤ k`.
- Certificates cross trust boundaries: `Certificate`,
  `HalfLineCertificate` and `PolyhedronCertificate` have `to_data()` /
  `from_data(&ctx, &data)` (plain serde-derived structs
  `CertificateData`, `HalfLineCertificateData`,
  `PolyhedronCertificateData` built from `ExprTree`s and `"p/q"`
  rationals) and `to_json()` / `from_json(&ctx, json)`.  `from_*`
  **re-verifies** the identity with exact polynomial arithmetic and
  rejects data that does not hold, so a checker can accept a certificate
  produced elsewhere without trusting the producer.
- `linsolve` docs state explicitly that an over-determined but consistent
  system is `Unique` (with an example), a contradictory one
  `Inconsistent`.
- `examples/polyhedron_certificates.rs`; test group `tests/v04.rs`
  (`v04_polyhedron`, `v04_polytope`); book: "What's New in 0.4",
  "Migrating from 0.3 to 0.4", a parametric-polyhedra section in the
  certificates cookbook and a polytope section in the LP guide.

### Infrastructure

- `symplex` and `symplex-build` at 0.4.0; `symplex-macros` unchanged at
  0.3.0.  `cargo-semver-checks --release-type minor` against 0.3.5 reports
  exactly the two breaking changes listed above.

## [0.3.5] - 2026-09-18

### Added

- **Exact matrix core.**  `matrix::{QMatrix, ZMatrix}` (aliases of
  `ExactMatrix<Ratio<BigInt>>` / `ExactMatrix<BigInt>`, both in the
  prelude): dense row-major matrices with no expression arena behind
  them.  Construction (`new`, `from_i64`, `from_fn`, `from_flat`, `zeros`,
  `identity`, `diag`, `row_vector`, `col_vector`), access (`get`,
  `try_get`, `row`, `col`, `diagonal`, `rows`, `iter`, `as_slice`,
  `to_rows`, `into_flat`, indexing), shape ops (`transpose`, `submatrix`,
  `hstack`, `vstack`, `map`), arithmetic (`add`, `sub`, `neg`, `scale`,
  `matmul`, `trace`, operators `+ − *`), `is_zero`, `is_identity`, and
  `Display`/`Debug` in the `Matrix` layout.
  - `QMatrix`: `rref`, `rank`, `nullspace`, `columnspace`, `rowspace`,
    `det`, `inv`, `solve` (square, multiple right-hand sides),
    `clear_denominators`, `to_zmatrix`, `is_integer`, `to_matrix`.  Every
    elimination is **fraction-free** (Bareiss Gauss–Jordan on the
    row-wise integerised matrix): intermediate entries are minors of the
    input, all divisions are exact, and no gcd runs in the inner loop.
  - `ZMatrix`: Bareiss `det`, `rank`, `content`,
    `hermite_normal_form[_with_transform]`, `column_hermite_normal_form`,
    `smith_normal_form[_with_transforms]`, `integer_nullspace`,
    `is_unimodular`, `lattice_determinant`, `to_qmatrix`, `to_matrix`.
  - Conversions: `TryFrom<&Matrix>` for both (constant arithmetic is
    folded first; a symbolic entry is `InvalidArgument`), `From<ZMatrix>
    for QMatrix`.
- `examples/exact_matrices.rs`, `benches/exact_matrix.rs`; book: a
  "0.3.5: the exact matrix core" section on the What's New page, a new
  section in the Matrices guide, performance notes in the LP and lattice
  guides.

### Changed

- `Matrix::{rref, rank, nullspace, columnspace, rowspace, left_nullspace,
  det, inv, solve, solve_least_squares, pinv}`, `linsolve`,
  `linsolve_matrix` and every function in `normalforms` now detect
  all-rational input and run on `QMatrix`/`ZMatrix`, converting back at
  the end.  Results are unchanged (the RREF is unique; parametric
  `linsolve` solutions go through the same `tidy` step and print
  identically); a 30×30 rational `inv` drops from 470 ms to 10 ms, `rref`
  of a 30×36 from 208 ms to 4 ms, `linsolve_matrix` 30×30 from 135 ms to
  1.5 ms.  The `Ex`-based Bareiss determinant that only served numeric
  matrices is gone; symbolic matrices take the same paths as before.
- `linprog`: the simplex tableau pivots on **integers with a common
  denominator** (Bareiss/Edmonds integer pivoting).  Each constraint row
  is scaled once to clear denominators (its artificial gets phase-1 cost
  `1/sᵢ` and the scale is divided back out of the duals and Farkas
  vectors); every pivot keeps the tableau integral; ratio and sign tests
  are cross-multiplied integer comparisons with no gcd in the loop.  The
  entering/leaving choices are made on the same rational values as
  before, so the pivot sequence is the same: on 4,000 random LPs with
  fractional data, degenerate rows, all three relations, free and
  two-sided-bounded variables, `x`, objective, duals and Farkas vectors
  are byte-identical to 0.3.4.  A 40-row × 100-variable program goes from
  1.1 s to 40 ms, 60 × 160 from 2.8 s to 80 ms, and Handelman certificate
  searches run 4–7× faster.
- `normalforms` is now a thin wrapper over `ZMatrix`; error messages and
  conventions are unchanged.

### Infrastructure

- Decision recorded after benchmarking `num-bigint 0.4` against `dashu
  0.6` on the exact-linear-algebra kernels: dashu is ~9× faster on
  Gauss–Jordan over `Ratio` but only 1.2–2× on integer kernels — the gap
  is `Ratio`'s per-operation gcd, not bignum speed.  Fraction-free
  elimination on `num-bigint` beats dashu's rational elimination by 5×
  and the previous code by 40×, so `num-bigint` stays and the public
  `Ratio<BigInt>` types are untouched.
- `tests/v03/v03_exact_matrix.rs`: the exact core against textbook
  Gauss–Jordan, the `Matrix` fast paths against the core, the numeric
  `linsolve` route against the symbolic one, random fractional LPs against
  the exact KKT conditions, Farkas certificates on fractional data, and a
  40×40 rational inverse.  A white-box `linprog` unit test covers the
  tableau's negative common denominator after an artificial is driven out
  on a negative pivot.
- `symplex` and `symplex-build` at 0.3.5; `symplex-macros` unchanged at
  0.3.0.  Additive over 0.3.4.

## [0.3.4] - 2026-09-18

### Added

- Sign facts for univariate polynomials with rational coefficients in a
  real-assumed symbol are now decided exactly (square-free factoring +
  Sturm sequences) when the structural assumption rules are silent:
  `(3u² + 2u + 1).is_positive()` is `Some(true)` for `u ≥ 0`,
  `(x² − 2x + 2).is_positive()` is `Some(true)` for real `x`,
  `(x − 1)²` is `is_nonnegative() == Some(true)` but `is_positive() ==
  None`, `x² − 1` stays `None`.  The symbol's own sign assumptions
  (`Positive`, `NonNegative`, `Negative`, `NonPositive`) restrict the
  domain; an excluded endpoint may be a root (`p² + p > 0` for `p > 0`).
  Everything downstream benefits: `simplify` drops `abs(·)` and folds
  `sqrt(p²)`/`sign(p)`, `ln(p).is_real()`, `compare_numeric`, `BoolEx::eval`
  of `p > 0`.  Guarded to degree ≤ 24; symbols without a `Real` assumption
  (possibly complex) are untouched.
- `lean::wrap_lean(text, width)` and `lean::MATHLIB_LINE_WIDTH`: re-flow
  Lean source at spaces, preferring breaks after commas (hint lists) and
  between binders (signatures), with Lean-compatible continuation
  indentation.  All certificate emitters (`Certificate`,
  `HalfLineCertificate`, `RealLineCertificate`) now produce output that
  passes Mathlib's `linter.style.longLine` — verified by compiling the
  wrapped output with the linter enabled.  `Ex::to_lean` stays single-line
  for embedding.

### Infrastructure

- `symplex` and `symplex-build` at 0.3.4; `symplex-macros` unchanged at
  0.3.0.  Additive over 0.3.3.

## [0.3.3] - 2026-09-18

### Added

- `certificates::prove_nonnegative_on_halfline(goal, var, a, Ray::{AtLeast,
  AtMost}, max_polya_power)`: exact certificates for univariate `goal ≥ 0`
  on `x ≥ a` / `x ≤ a`.  With `k = x − a` the identity is
  `(1 + k)^N · goal = g² · Σ cᵢ kⁱ` with `cᵢ ≥ 0`: `N = 0` is the
  shift-and-read-off-coefficients certificate, `N > 0` a Pólya multiplier
  (always exists for a strictly positive goal), and `g` collects
  even-multiplicity zeros.  Outcomes: `Proved(HalfLineCertificate)`,
  `Refuted { point, value }` (exact, found via root isolation), or
  `Unknown { max_polya_power }`.  `HalfLineCertificate::{verify, identity,
  coefficients, polya_power, square, to_lean}`.
- `certificates::prove_nonnegative_on_reals(goal, var, split, max_polya)`
  → `RealLineCertificate` (two half-lines; Lean proof by
  `rcases le_total split x`).
- Box certificates now handle interior even-multiplicity zeros: when the
  plain Handelman search fails, the goal is factored as `g²·h` (exact
  factoring over ℤ) and `h` is certified; `Certificate::square()` exposes
  `g` and the Lean hints become `mul_nonneg (sq_nonneg g) (…)`.
  `(x − 1/2)²·(1 − xy)` on the unit square is now `Proved`.
- Every Lean theorem emitted by `examples/certificates_to_lean.rs`
  (9 theorems: boxes, half-lines both directions, Pólya exponents 1 and
  12, square factors, the real line) was compiled against Mathlib
  (Lean 4.30.0) with no errors or warnings; the texts are pinned in
  `tests/v03/v03_certificates.rs`.

### Fixed

- `(c·m)^n` with a numeric coefficient `c` and `|n| > 10` was left as an
  opaque power by canonicalisation (the product-power distribution has a
  swell guard at 10), so `(-x)^11` did not become `-x^11`,
  `expand((2 - x)^11)` lost its leading term and `Poly::new` rejected the
  result.  A numeric coefficient is now always pulled out (`(-x)^11 →
  -x^11`, `(2x)^13 → 8192*x^13`); products of symbols keep the guard
  (`(x*y)^12` stays as is) but the polynomial view now recognises such
  powers as monomials (`Poly::new((x*y)^12 + 1)` works).

### Infrastructure

- `symplex` and `symplex-build` at 0.3.3; `symplex-macros` unchanged at
  0.3.0.

## [0.3.2] - 2026-09-18

### Added

- `symplex::certificates` — exact, machine-checkable non-negativity
  certificates on a box.  `prove_nonnegative_on_box(goal, &[(var, lo, hi)],
  degree)` searches for a Handelman certificate
  `goal = Σ λₖ · Π (xᵢ − lᵢ)^a (uᵢ − xᵢ)^b`, `λ ≥ 0`, by exact LP (weighted to
  prefer few, low-degree products), **re-verifies the identity with exact
  `Poly` arithmetic** before returning, and otherwise either refutes the
  claim with an exact counterexample (`BoxOutcome::Refuted { point, value }`)
  or reports `BoxOutcome::Unknown { farkas, degree }` (e.g. when the goal
  touches zero inside the box, where no Handelman certificate exists).
  `Certificate::{terms, product, product_expr, identity, verify, degree}`,
  `is_nonnegative_on_box` (three-valued convenience),
  `Poly::express_as_nonneg_combination(basis)` (the LP step alone), and
  `Ex::prove_nonnegative_on_box`.
- `Certificate::to_lean(name)` / `to_lean_with`: a Lean 4 / Mathlib theorem
  `theorem name (x y : ℝ) (h_x_lo : …) … : 0 ≤ goal := by nlinarith […]`
  whose hints are exactly the certificate's products (`mul_nonneg
  (sub_nonneg.mpr h_x_lo) (sub_nonneg.mpr h_y_hi)`, …); linear certificates
  use `linarith`; unused bounds are underscored for the linter.  Every
  theorem produced by `examples/certificates_to_lean.rs` was compiled
  against Mathlib (Lean 4.30.0) with no errors or warnings.

### Infrastructure

- `symplex` and `symplex-build` at 0.3.2; `symplex-macros` unchanged at
  0.3.0.  Additive over 0.3.1 (`cargo-semver-checks`: 223/223).

## [0.3.1] - 2026-09-18

Driven by field notes from downstream tools built on 0.3.0.  Additive only
(verified with `cargo-semver-checks` against 0.3.0).

### Added

- The exact-arithmetic crates are re-exported — `symplex::num_bigint`,
  `num_rational`, `num_integer`, `num_traits` — so a downstream crate can
  name `Ratio<BigInt>` (from `as_rational`, `linprog::Q`, `Matrix::from_ratio`,
  …) without adding and version-matching those crates itself.
- `Ex::as_ratio_parts() -> Option<(BigInt, BigInt)>` and
  `Ex::as_ratio_i128() -> Option<(i128, i128)>`: numerator and denominator of
  a rational literal (SymPy's `Rational.p` / `.q`).
- `Poly::{count_real_roots, count_real_roots_in(lo, hi), real_roots_isolate,
  is_nonnegative_on(lo, hi), is_positive_on(lo, hi)}` — the Sturm-based
  primitives that were only reachable through `Ex` — and `Poly::shift(gen, a)`
  (Taylor shift; "all coefficients of `p(k + a)` are `≥ 0`" is the
  certificate-style sufficient condition for `p ≥ 0` on `[a, ∞)`).
- `Ex::count_real_roots_in(var, lo, hi)`; the old name `roots_count_real`
  stays as an alias (no deprecation warning in a patch release) and is
  removed in 0.4.
- `Ex::to_lean()` / `to_lean_with(&LeanOpts)` (`symplex::lean`): Lean 4 /
  Mathlib rendering with Mathlib spacing (`2 * j + 1`, `j ^ 2`), ascribed
  rational literals (`(3 / 31 : ℝ)`), single-fraction division
  (`(j - 1) / (2 * j)`), `⁻¹` for negative powers, `Real.sin`/`Real.exp`/
  `Real.sqrt`/`Real.pi`/`|x|`/`⌊x⌋`, relations and connectives for `BoolEx`
  (`0 < x ∧ x < 1`), `if … then … else` for `Piecewise`.  Nodes without a
  standard Mathlib spelling are `Err(NotImplemented)`.

### Behaviour changes

- `Ex::as_numer_denom` follows SymPy: a rational literal splits into
  integers (`3/31` → `(3, 31)`), a rational coefficient splits
  (`2/3·x` → `(2*x, 3)`), and sums are combined over a common denominator at
  every depth (`x/2 + 1/3` → `(3*x + 2, 6)`, `1/x + 1/y` → `(x + y, x*y)`).
  Previously a rational literal was an atom (`(3/31, 1)`) and a sum was
  returned whole.  Still no cancellation (`ratsimp` does that).
- `Ex::together` is deep: fractions nested inside numerators, denominators,
  products and integer powers are flattened into one quotient.  Previously
  only a top-level sum was combined, so `Poly::new` on the numerator of a
  `together()` result could silently see a rational function.

### Fixed

- `eval` was not idempotent on `exp(f)^g`: `(1/exp(-1)).eval()` gave
  `exp(1)`, and only a second `eval` gave `E`.  The rewritten exponent is
  now evaluated in the same pass.
- `laplace_final_value` located poles of `s·F(s)` without cancelling the
  factor `s`, which with the deep `together` would have reported a spurious
  pole at the origin for `F(s) = 3/s − 2/(s + 1)`; it now uses `ratsimp`.

### Infrastructure

- The ~275 integration-test source files are compiled into nine test
  binaries (`tests/{v03,v03_oracle,v02,v02_oracle,unit,legacy,proptests,
  perf}.rs` plus `ui_tests`); every test keeps its name as
  `<module>::<test>`.  Linking dropped from ~6.5 min / 13 GB to seconds, and
  the CI disk-space workaround is gone.  See `tests/README.md` for the
  layout and the `cargo test --test <group> <module>::` / `cargo nextest run
  -E …` invocations.
- `.config/nextest.toml`: `cargo nextest run` executes one process per test
  with per-test wall-clock limits (`default` and `ci` profiles).
- `deny.toml` + a `cargo deny check` CI job enforce the pure-Rust dependency
  policy (no C/C++ or system libraries), a licence allow-list, advisories and
  registry sources.
- Removed the assertion-free `tests/zz_probe_tmp.rs` left over from 0.2.
- `symplex-wasm`: dropped the unused `web-sys` dependency.
- `symplex` and `symplex-build` at 0.3.1; `symplex-macros` is unchanged at
  0.3.0.

## [0.3.0] - 2026-09-18

**Polynomials as data, exact certificates.**  This release makes the
polynomial structure of an expression a first-class object (`Poly`: sparse
terms over explicit generators with symbolic coefficients), gives rational
functions a real normal form (`ratsimp`), and adds three exact
certificate-producing domains: linear programming over ℚ with shadow prices
and Farkas infeasibility vectors, Hermite/Smith normal forms of integer
matrices with unimodular transforms and ℤ-bases of integer kernels, and
Sturm-verified polynomial signs on intervals.  A deterministic `f64`
optimisation toolbox (Brent, Nelder–Mead, differential evolution,
least-squares fits) rounds out the numeric side.  There are no
signature-breaking changes; the behaviour changes below alter the *form* of
some results, never their value.

Measured at release: 92 `ExprNode` variants (unchanged), ~11,000 `#[test]`
functions (~154K lines of tests, 273 integration-test files), ~174K lines in
`src/`, ~600 doctests in the main crate, and a SymPy 1.14 oracle extended
with 455 fixtures for the 0.3 features
(`tests/fixtures/v03_cross_validation.json`).

### Behaviour changes

Not breaking — no signature changed — but results may print differently.

- `Ex::{degree, coeffs, coeff, leading_coeff, is_polynomial}` accept
  symbolic, variable-free coefficients: `(a·x² + x).degree(&x)` is `Some(2)`
  and `coeffs` is `[0, 1, a]` where 0.2 returned `None`.  Rational-coefficient
  results are byte-for-byte unchanged.
- `Ex::solve` on linear and quadratic equations with parametric coefficients
  puts the root (and the quadratic discriminant) into rational normal form:
  `((3r−1)/(j+1) − (r+1)/(2j)).solve(&r)` is `(3*j + 1)/(5*j - 1)` instead of
  a fraction of fractions.
- `Ex::simplify_rational` is now `ratsimp` (one fraction over all variables
  at once, integer-primitive numerator and denominator, positive leading
  denominator coefficient) instead of `together` followed by a per-symbol
  `cancel`.  Same value; nested fractions that 0.2 left uncancelled are
  now cancelled.
- `Display`: a product with a rational coefficient *and* inverse factors is
  printed as one fraction.  `1/2*1/j*(j - 1)` is now `(j - 1)/(2*j)`,
  `4/3*1/pi*sin(3*x)` is `4*sin(3*x)/(3*pi)`, `-1/2*1/(x + 1)` is
  `-1/(2*(x + 1))`, and `x - 3*y*1/z` is `x - 3*y/z`.  Products without an
  inverse factor are unchanged (`1/2*x`), as is `x^(-2)`.

### Added

**Polynomials**

- `poly_ex::Poly` (also `prelude::Poly`) and `Ex::as_poly(&[&gens])`: an
  expression as a sparse polynomial in explicit generators with exact
  rational *or* symbolic coefficients; terms in SymPy's lex-descending
  order.  `Poly::{new, from_terms, zero, one, constant, from_multipoly}`;
  queries `gens`, `num_gens`, `is_zero/is_ground/is_univariate/is_linear/
  is_homogeneous`, `has_rational_coeffs`, `num_terms`, `terms`, `monoms`,
  `coeffs`, `coeff_monomial`, `total_degree`, `degree_in`, `degree_list`,
  `leading_term/leading_coeff/leading_monomial`, `all_coeffs`, `equals`;
  conversion `to_ex`, `to_multipoly`; evaluation `eval` (all generators)
  and `eval_gen` (partial, generator removed); arithmetic `add`, `sub`,
  `mul`, `neg`, `scale`, `pow`, `derivative`, `content_and_primitive`,
  `monic`; `nroots`; `Poly::monomial_basis` and `Poly::coefficient_matrix`
  for turning "goal = Σ λᵢ pᵢ" into an exact linear system; `Display` as
  `Poly(expr, gens…)`.
- `Ex::poly_is_nonnegative_on` / `poly_is_positive_on(var, lo, hi)`: exact
  three-valued sign of a rational-coefficient polynomial on a closed
  interval (square-free part isolates odd-multiplicity roots, Sturm count,
  one sign sample); endpoints may be `±∞`.
- `MultiPoly::{gcd, lcm}` (heuristic GCD, GCDHEU, verified by exact
  division), `integer_content`, `clear_denominators`, `from_terms`,
  `coeff`, `map_coeffs`.

**Simplification**

- `Ex::ratsimp`: rational-function normal form.  `P/Q` over the free
  symbols with every maximal non-rational subexpression (`sin x`, `π`,
  `√x`) treated as an independent indeterminate, `gcd(P, Q)` divided out,
  denominators cleared to integer-primitive parts, leading coefficient of
  `Q` positive.  Idempotent; expressions with `±∞`, `NaN` or unevaluated
  nodes are returned unchanged.

**Linear programming** (`symplex::linprog`)

- `LpProblem` builder (`minimize`/`maximize`, `le`/`ge`/`eq` rows,
  per-variable `bounds`, `free`) and `LpProblem::solve` → `LpSolution
  { status, x, objective, duals, farkas }` with `LpStatus::{Optimal,
  Infeasible, Unbounded}`; `LpSolution::{is_optimal, x_ex}`.  Two-phase
  dense simplex over `Ratio<BigInt>`, Dantzig pivots switching to Bland's
  rule at the first degenerate step (no cycling), pivot cap reported as
  `ComputationFailed`.
- Exact **shadow prices** (`duals`, one per constraint in insertion order,
  `yᵢ = ∂ optimum / ∂ bᵢ`) and exact **Farkas certificates** (`farkas`,
  `Aᵀy`-based inequality proving infeasibility; `None` only when the bounds
  alone are contradictory).  Sign conventions documented in the module docs.
- `linprog(c, A_ub, b_ub, A_eq, b_eq, bounds)` (SciPy-shaped),
  `feasible_nonneg(A, b)` ("is there `x ≥ 0` with `Ax = b`?", exactly),
  `feasible_nonneg_certified` and the column-oriented `nonneg_combination
  (vectors, target)` returning `Feasibility::{Feasible(x), Infeasible {
  farkas }}`, `linprog_matrix(Objective, &c, A_ub, b_ub, A_eq, b_eq)` on
  `Matrix` data with numeric-literal entries, `LpSolution::duals_ex`, a
  one-line `Display` for `LpSolution`, and the literal helpers `q(n, d)`,
  `qi(n)`.
- `prelude` re-exports `LpProblem`, `LpSolution`, `LpStatus`.

**Integer normal forms** (`symplex::normalforms`)

- `hermite_normal_form` (row style, `H = U·A`, unique: positive pivots,
  entries above pivots reduced into `[0, pivot)`, zero rows last),
  `hermite_normal_form_with_transform` → `(H, U)`,
  `column_hermite_normal_form` (`H = A·V`, SymPy / Cohen 2.4.5 convention,
  leading zero columns kept).
- `smith_normal_form` (`diag(d₁, …, dᵣ, 0, …)`, `dᵢ | dᵢ₊₁`) and
  `smith_normal_form_with_transforms` → `(S, U, V)`.
- `integer_nullspace` (a ℤ-basis of `{x ∈ ℤⁿ : Ax = 0}` — generates every
  integer solution, unlike a scaled rational nullspace), `is_unimodular`,
  `lattice_determinant` (index of the column lattice in `ℤᵐ`).
- `Matrix::{hermite_normal_form, smith_normal_form, integer_nullspace}`
  method forms.  Non-integer entries are `InvalidArgument`.

**Matrices**

- Selection: `extract(rows, cols)`, `select_rows`, `select_cols`,
  `delete_row`, `delete_col` (index lists may repeat or reorder; empty or
  out-of-range is `InvalidArgument`).
- Three-valued structure test `is_integer_matrix` (alongside the existing
  `is_zero`).
- Exact numeric conversion: `to_rational_rows`, `to_bigint_rows`,
  `Matrix::from_ratio`, `Matrix::from_bigint`, `Matrix::from_f64_rows`
  (exact dyadic; `NaN`/`∞` rejected).
- `subs_map(&[(&from, &to)])` (simultaneous substitution in every entry),
  `nnz`.

**Number theory**

- `ntheory::{gcd_many, lcm_many}` on `&[BigInt]` (empty list: `0` / `1`;
  early exit at gcd 1; any zero makes the lcm 0), generic `igcd` / `ilcm`
  for any `Into<BigInt>`, and `rational_lcm_of_denominators`.

**Numerical optimisation** (`symplex::optimize`)

- Root finding: `brent_root` (Brent–Dekker), `bisect`, `newton_root`, with
  `RootOpts { xtol, rtol, max_iter }`.
- Minimisation: `nelder_mead`, `minimize_scalar` (Brent), `golden_section`,
  `differential_evolution` (DE/rand/1/bin, Latin-hypercube start,
  Nelder–Mead polish, SplitMix64 seeded by `DeOpts::seed` — fully
  deterministic), with `MinimizeOpts`, `DeOpts` and `MinimizeResult { x,
  fun, iterations, evaluations, converged }`.  An exhausted budget is
  reported through `converged = false`, never by discarding the best point.
- Fitting and helpers: `poly_fit` (column-scaled Householder QR, ascending
  coefficients), `poly_fit_exact` (rational normal equations),
  `linear_fit`, `trapezoid`, `eval_poly`.
- On `Ex`, compiling first: `find_root_bracket[_with]`,
  `minimize_numeric[_with]`, `minimize_scalar_numeric`,
  `minimize_global_numeric`, and `Ex::poly_fit_points` (exact least-squares
  polynomial through rational points).  A stray free symbol is
  `FreeSymbol`, not a silent `NaN`.
- `prelude` re-exports `RootOpts`, `MinimizeOpts`, `MinimizeResult`.

**Examples and tests**

- New examples `polynomials`, `exact_lp`, `integer_lattices`,
  `numeric_optimization`; `readme_snippets` mirrors the new README sections.
- The crate docs list the new modules (`poly_ex`, `linprog`,
  `normalforms`, `optimize`) in the module map.

### Fixed

- `simplify_rational` could not cancel common factors that only appear
  after combining (`(x² − y²)/(x − y)` was returned unchanged) or
  fractions nested inside fractions (`1/(x + 1/y) + 1/(1/x + y)` became
  `(x + 1/x + y + 1/y)/((x + 1/y)*(1/x + y))`); it now returns `x + y` and
  `(x + y)/(x*y + 1)`.
- `solve` returned unsimplified nested fractions for linear and quadratic
  equations whose coefficients are themselves parametric fractions
  (`(1/2*1/j + 1/(j + 1))/(-1/2*1/j + 3/(j + 1))` for the example above).
- `degree`/`coeffs`/`coeff`/`leading_coeff`/`is_polynomial` reported
  "not a polynomial" (`None`/`false`) for polynomials with symbolic
  parameter coefficients such as `a·x² + (a + 1)·x + 3`.

### Infrastructure

- `tests/v03_*` integration suites, one concept per test: `v03_poly_view`,
  `v03_poly_symbolic_coeffs`, `v03_ratsimp`, `v03_linprog` (every `Optimal`
  result checked against the full KKT conditions exactly, every
  `Infeasible` result's Farkas vector verified), `v03_normalforms` (defining
  invariants `H = U·A`, `|det U| = 1`, `S = U·A·V`, divisibility chain,
  `A·k = 0` checked rather than pinned answers), `v03_matrix_ergonomics`,
  `v03_optimize`.
- SymPy 1.14 oracle extended to the 0.3 features (`Poly.terms`/`coeffs`,
  `cancel`/`ratsimp`, `sympy.solvers.simplex`, `hermite_normal_form`,
  `smith_normal_form`) via `tests/fixtures/v03_cross_validation.json`;
  as before, comparisons are numeric or structural, never by printed form.
- Crate, `symplex-macros`, `symplex-build` and `symplex-wasm` at 0.3.0.

## [0.2.0] - 2026-09-18

A large release: complex analysis, definite/improper/numeric integration,
symbolic summation, a public rewrite-rule engine, sets and logic, a C99
backend, linear-system and general solvers, ODE initial-value problems,
recurrences, Berlekamp–Zassenhaus factoring, and a new `factorint`.  The
guiding rule for every change below is *never silently wrong*: operations
that used to guess now return `Err`, an unevaluated node, or `None`.

Measured at release: 91 `ExprNode` variants, ~10,600 `#[test]` functions
(~148K lines of tests), ~167K lines in `src/`, 520 doctests, and a
1,400-fixture SymPy 1.14 oracle with zero numerical disagreements.

### Breaking

**Core / API model**

- `Ex::compile(&[&str])` returns `Result<CompiledFn, SymplexError>` instead of
  `Option`.  `CompiledFn` is `Clone + Send + Sync`, callable as a closure,
  and has `arity()` and `try_call()` (arity-checked).
- `Ex::definite_integral` is replaced by `Ex::integrate_definite` (returns a
  bounded, unevaluated `DefiniteIntegral` node — displayed
  `Integral(f, x, a, b)` — when it cannot decide) and
  `Ex::try_integrate_definite` (`Err(Divergent)` / `Err(ComputationFailed)`).
  The old method could return a wrong finite number for `∫₋₁¹ dx/x²`.
- `Ex::solve` semantics: identities (`x − x = 0`) return
  `Err(InfiniteSolutions)`; contradictions and range violations (`sin x = 2`,
  `eˣ = −1`, `|x| = −1`) return `Err(NoSolution)`.  Results are `eval`'d
  (`asin(1/2)` → `π/6`).
- `Context::solve_system` returns `Result<LinearSolution>` with
  `Unique` / `Parametric { solution, free }` / `Inconsistent` instead of a
  flat vector.
- `polysys::solve_system_ex` returns algebraic (radical) solutions, not only
  rational ones, and `Err(InfiniteSolutions)` for positive-dimensional systems.
- `has_unevaluated()` no longer counts `RootOf` / `RootSum`: they are complete
  algebraic answers.  `try_*` methods therefore succeed on degree ≥ 5 roots.
- `Ex::equals` may now return `Some(false)` (previously only `Some(true)`/`None`).
- `Debug for Ex` prints the expression (`Ex(x^2 + 1)`) instead of internal ids.
- `re`, `im`, `conjugate`, `arg` of a symbol without a realness assumption
  return unevaluated `re(z)`, `im(z)`, `conjugate(z)`, `arg(z)` nodes.  0.1
  silently assumed every symbol real.
- `Digamma(n)` folds for positive integers and half-integers
  (`ψ(1) = −γ`); `d/dx digamma(x)` is `polygamma(1, x)` (was a formal
  derivative).
- `expand()` no longer splits `(x·y)^a` for symbols of unknown sign (unsound
  over ℂ).  Use `expand_power_base(force)` to opt in.
- `Ex::differentiate_finite(var, points, order)` replaces the previous
  finite-difference signature; `finite_diff::{finite_diff_weights,
  apply_finite_diff, …}` are `Ex`-based.
- `FormalPowerSeries` is `Ex`-based (`from_coefficients`, `coefficient`,
  `general_term`, arithmetic) instead of `Ratio`-based.
- `std::iter::Sum` / `Product` for `Ex` **panic on an empty iterator** (there
  is no context to build `0`/`1` in).  Use `Context::sum` / `Context::product`
  or collect into `Option<Ex>`.
- Plotting methods (`plot_data`, `textplot`, `to_svg`, `to_tikz`, `eval_table`)
  return `Result` instead of panicking or producing empty output.
- `SimplifyOpts::trace` is honoured; use `Ex::simplify_traced` to obtain the
  steps.
- `Assumption` gained `ExtendedReal` and the negated variants (`NotPositive`,
  `NotZero`, …); `match` statements on it need updating.

**Matrices**

- `Matrix::{eigenvals, eigenvects, diagonalize, jordan_form, matrix_exp}` take
  no dummy variable; the eigenvalue symbol is internal.  Use `char_poly(&λ)`
  when you want a named variable.
- `Matrix::is_diagonalizable` and `Matrix::is_symmetric` return `Option<bool>`.
- `Matrix::cholesky` and `Matrix::lu` return `Result` (`InvalidArgument` for a
  non-symmetric / non-square matrix, `ComputationFailed` when not positive
  definite).
- `Matrix::minor(i, j)` returns `Result<Ex>` (the determinant of the minor);
  the sub-matrix is `Matrix::minor_matrix(i, j)`.
- `Matrix::from_i64(ctx, rows)` returns `Result` (ragged rows are an error).
- Removed: `add_elementwise`, `sub_elementwise`, `try_identity`, `try_zeros`
  (use `add`/`sub`/`identity`/`zeros`).
- `StateSpace::poles()` takes no variable.
- `vector::{is_conservative, is_irrotational, is_solenoidal}` return
  `Option<bool>` (three-valued) instead of `bool`.

**Sets & logic**

- `SetEx::contains(&elem)` is set membership returning `Option<bool>`
  (previously structural containment).
- `BoolEx::eval` folds relations through the assumption system
  (`pos > 0` → `True` for a positive-assumed symbol).

**Fixed behaviour that may change results**

- `fourier_series` (and the new `fourier_series_on`) returns correct closed
  forms for `|x|`, `sign(x)` and piecewise inputs (coefficients are exact
  definite integrals).
- One-sided limits fall back to a two-sided `Limit` node when unevaluated.
- Factoring is no longer limited by `MAX_KRONECKER_DEGREE`: `factor` uses
  Berlekamp–Zassenhaus and handles any degree.
- `OdeType` gained `NthOrderLinearConstCoeff`, `Clairaut`, `Riccati`,
  `HomogeneousCoefficient`, `IntegratingFactor` (exhaustive matches break).

### Added

**Core nodes and constants**

- Complex analysis: `Re`, `Im`, `Conjugate`, `Arg` nodes with
  `Ex::{re, im, conjugate, arg, as_real_imag, expand_complex, polar,
  abs_squared, is_real_valued}`; conjugation distributes over `Add`/`Mul`/
  integer powers and commutes with real-analytic functions at construction.
- Constants `EulerGamma`, `Catalan`, `GoldenRatio`
  (`Context::{euler_gamma, catalan, golden_ratio}`) and
  `Context::complex_infinity()` (`zoo`; `1/0` evaluates to it).
- Special functions `si`, `ci`, `ei`, `li`, `zeta`, `polygamma(n, x)`,
  `kronecker_delta(i, j)` with exact values (`ζ(2m)`, `ζ(0)`, `ζ(−n)`,
  `ψ⁽ⁿ⁾(1)`, `Si(∞)`), derivative rules and arbitrary-precision `evalf`.
- `evalf` for `besseli` / `besselk` and orthogonal polynomials of any degree;
  derivative rules for Bessel functions and orthogonal polynomials.
- The parser accepts the new names (`re`, `im`, `conjugate`/`conj`, `arg`,
  `si`, `ci`, `ei`, `li`, `zeta`, `polygamma`, `kronecker`, `zoo`).
- `ExprNode::DefiniteIntegral(body, var, lo, hi)`: a bounded unevaluated
  integral (`Integral(f, x, a, b)`, LaTeX `\int_a^b f\,dx`).  It round-trips
  through Display/parse/JSON, binds its variable for `free_symbols`/`subs`,
  differentiates by the Leibniz rule, evaluates numerically via Gauss–Kronrod
  quadrature in `eval_f64`, and is resolved innermost-out by
  `integrate_definite` / `Ex::eval_integrals`.  Also `Ex::definite_integral_node`,
  `Ex::is_definite_integral`.

**Numeric backends**

- `compile()` covers every numerically evaluable node: Γ, lnΓ, ψ, erf/erfc,
  Lambert W, Beta, factorials and binomials, Bessel J/Y/I/K, orthogonal
  polynomials, integer sequences (`fibonacci`, `lucas`, `harmonic`, …),
  `min`/`max`/`floor`/`ceiling`/`sign`/`heaviside`/`atan2`, piecewise and
  boolean conditions.
- `Ex::compile_many` → `CompiledFnVec` (shared CSE across outputs;
  `call`, `call_vec`, `try_call`, `arity`, `len`).
- `to_rust_fn` embeds a self-contained `mod symplex_rt` runtime with only the
  special-function helpers the expression uses.
- `CodegenOptions::{use_mul_add, checked_domain, emit_runtime}` and
  `CodegenOptions::{runtime_module, c_runtime}` for multi-function files.
- **C99 backend**: `Ex::to_c_fn` / `to_c_fn_with_options`: `#include <math.h>`,
  `static inline symplex_*` helpers, `fma`, `float` precision with
  `f`-suffixed calls, `assert` domain checks, piecewise → ternary chains.
- Deterministic CSE (post-order numbering, cheap-node threshold, no boolean
  temporaries) and `Ex::cse_many`.

**Integration**

- `Ex::integrate_definite` / `try_integrate_definite`: interior
  singularities, infinite bounds, endpoint singularities via one-sided
  limits, symmetry shortcuts, `Piecewise` / `Abs` / `Sign` / `Heaviside` /
  `DiracDelta` integrands, and a ~30-entry table of classical improper
  integrals (Gaussian, Dirichlet, Fresnel, `x/(eˣ−1)`, `ln x`, Γ, …) with
  symbolic parameters under assumptions.
- `Ex::integrate_numeric` / `integrate_numeric_with` (adaptive Gauss–Kronrod
  G7/K15, `QuadOpts`, infinite bounds); `definite::quadrature` for plain
  `Fn(f64) -> f64`.
- Residues at poles of any order; `Ex::residue_at_infinity`.
- ~20 new indefinite-integration families.

**Summation and series**

- `Ex::summation` / `try_summation`, `product_over` / `try_product_over`,
  `hypergeometric_ratio`: Faulhaber sums of any degree, telescoping,
  binomial sums (`Σ P(k)·C(n,k)·xᵏ`), p-series (`ζ(2m)` exact, `zeta(p)` for
  odd `p`, Catalan's constant), power-series recognition (`Σ xᵏ/k! = eˣ`),
  Gosper with a polynomial-time normal form, infinite products.
- `Ex::is_convergent` / `is_absolutely_convergent` (decisive answers only).
- `Ex::series_at_infinity` / `series_at_neg_infinity`.
- `FormalPowerSeries`: lazy exact coefficients, `general_term`, `add`, `mul`,
  `compose`, `inverse`, `reversion`, `derivative`, `integral`.
- `Ex`-based finite differences (`finite_diff_weights`, `apply_finite_diff`,
  `equispaced_grid`, `Ex::differentiate_finite`).

**Solving**

- `Ex::solve_general` → `GeneralSolution` (periodic families with a fresh
  integer parameter, `instance(k)`).
- `linsolve`, `linsolve_matrix`, `LinearSolution`, `ZeroForm` (accepts `Ex`
  or `Equation`), symbolic coefficients, parametric solutions.
- Algebraic solutions in `polysys::solve_system_ex`.
- `solve_numeric_system` / `solve_numeric_system_with` (damped Newton,
  `NewtonOpts`).
- `Ex::solve_ode_ivp`, nth-order constant-coefficient ODEs, Clairaut,
  Riccati (`Ex::solve_riccati`), `ode::solve_ode_system_ivp`.
- `rsolve::rsolve_linear` / `rsolve_first_order` for recurrences.
- Inequalities with absolute values (`|x − 1| < 2`).

**Sets and logic**

- `SetEx::{simplify, eval, difference, symmetric_difference,
  absolute_complement, contains, is_subset, is_superset, is_disjoint,
  is_empty, inf, sup, measure, boundary, closure, interior, is_open,
  is_closed, as_intervals, as_finite_set, to_condition}`; `Ex::is_in`.
- `reduce_inequalities(&[BoolEx], &x) -> Result<SetEx>` and
  `BoolEx::solve_for`.
- `BoolEx::{simplify, to_nnf, to_cnf, to_dnf, is_tautology,
  is_contradiction, satisfiable, atoms, truth_table}` (DPLL with unit
  propagation; declared assumptions respected).
- `Ex::piecewise_simplify`.
- `Props::EXTENDED_REAL`, `Assumptions::implies`, `Assumption::negate`,
  `Display for Assumptions`.

**Matrices, vectors, quaternions, control**

- Eigen family without a dummy variable; `eigenvals_with_multiplicity`,
  `char_poly_coeffs`, `matrix_exp_t`, `matrix_pow_symbolic`, `matrix_sqrt`.
- `RootOf` eigenvalues for irreducible cubics/quartics without a compact
  radical form (exact, numerically evaluable, no Cardano swell);
  `EXPRESSION_BUDGET` swell guard.
- `qr`, `gram_schmidt`, `ldl`, `hessian`, `wronskian`, `adjoint`,
  `is_hermitian`, `is_orthogonal`, `is_unitary`, `is_positive_definite`,
  `is_positive_semidefinite`, `is_nilpotent`, `is_skew_symmetric`,
  `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_identity`,
  `is_zero`, `norm_1`, `norm_inf`, `norm_p`, `solve_least_squares`,
  `rowspace`, `left_nullspace`.
- Ergonomics: `Index<(usize, usize)>` / `IndexMut`, `TryFrom<Vec<Vec<Ex>>>`,
  scalar operators on both sides (`2 * &m`, `&m * 2`, `m / 2`), `Neg`,
  `col`, `diagonal`, `submatrix`, `set`, `iter`, `to_vec`, `vec`, `eval_f64`,
  `equals`, `map_indexed`, `block_diag`, `hadamard`.
- `Quaternion`: arithmetic operators, `slerp`, `exp`/`ln`/`pow`,
  `rotate_vector`, `to_euler`/`from_euler`, `from_rotation_matrix`,
  `to_axis_angle`.
- `vector::CoordinateSystem` with cylindrical/spherical `gradient_in`,
  `divergence_in`, `curl_in`, `laplacian_in`; `directional_derivative`,
  `line_integral_scalar`, `line_integral_vector`, `scalar_potential`.
- `TransferFunction::to_state_space`, `StateSpace::to_transfer_function`.

**Number theory and polynomials**

- Berlekamp–Zassenhaus `factor` for any degree; multivariate `factor_all`
  (Kronecker substitution); `factor_list`, `factor_list_all`.
- `Ex` polynomial algebra: `resultant`, `discriminant`, `sqf_list`,
  `square_free_part`, `is_squarefree`, `is_irreducible`, `poly_div`,
  `poly_quo`, `poly_rem`, `poly_gcdex`, `decompose`, `content_primitive`,
  `leading_coeff`, `monic`, `poly_compose`, `poly_shift`, `poly_reverse`,
  `poly_interpolate`, `count_real_roots`, `roots_count_real`,
  `real_roots_isolate`, `nroots`.
- `ntheory::factorint` (Pollard–Brent rho with Montgomery `u128` arithmetic
  + ECM for `BigInt`), BPSW `isprime`, `is_probable_prime`,
  `jacobi_symbol`, `kronecker_symbol`, `is_quad_residue`, `sqrt_mod`,
  `sqrt_mod_all`, `discrete_log`, `n_order`/`multiplicative_order`,
  `primitive_root`, `is_primitive_root`, `primepi`, `prime`, `primerange`,
  `carmichael_lambda`, `perfect_power`, `is_mersenne_prime`,
  `continued_fraction`, `continued_fraction_periodic`,
  `continued_fraction_convergents`, `egyptian_fraction`, `digits`,
  `is_palindromic`.
- Sequences: `fibonacci`, `lucas`, `bernoulli`, `euler_number`, `harmonic`
  (ntheory); `bell`, `catalan`, `derangements`, `partitions` iterator
  (combinatorics); symbolic `Ex::{fibonacci, lucas, bell, catalan_number,
  bernoulli_number, euler_number, harmonic, partition_count}`.
- `diophantine::{linear_diophantine, linear_diophantine_n, pell,
  pell_solutions, pell_negative, sum_of_two_squares, sum_of_four_squares,
  pythagorean_triples, frobenius_number}`.

**Simplification and rules**

- Public rewrite-rule engine: `Rule` (template, guarded, closure RHS),
  `RuleSet`, `Bindings`, `RewriteOpts`, `RewriteStrategy`, `Step`;
  `Ex::{rewrite, rewrite_once, rewrite_traced, rewrite_with,
  rewrite_with_traced, simplify_with_rules, simplify_traced}`;
  `RuleSet::standard(&ctx)`.
- AC matching for `Add`/`Mul` with `rest__` sequence wildcards and a
  bounded backtracking budget; `rule!` macro rules usable via
  `Rule::from_macro_rule` / `RuleSet::from_macro_rules`.
- `sqrtdenest`, `signsimp`, `powdenest(force)`, `expand_with(ExpandOpts)`,
  `expand_power_base`, `expand_power_exp`, `expand_multinomial`,
  `log_combine_with`, `expand_log_with`, `nsimplify`,
  `nsimplify_with_constants`, `rcollect`, `collect_const`,
  `separate_vars_additive`, `separate_vars_dict`, `subs_algebraic`.
- 15 trig/hyperbolic identity rules; `vars!` macro (alias of `syms!`).

**Transforms and limits**

- `Ex::{limit_dir, limit_left, limit_right}` + `try_` twins and
  `Direction`; Gruntz work budget; many limits fixed or newly solved.
- `fourier_transform` / `fourier_transform_with` /
  `inverse_fourier_transform[_with]` with `FourierConvention`
  (non-unitary angular, unitary angular, ordinary).
- `mellin_transform` (returns the fundamental strip as a `BoolEx`) and
  `inverse_mellin_transform`.
- Laplace table extensions (`f(t)/t`, Bessel, `t^n e^{−at}`, …), inverse
  extensions (`1/√s`, shifted `e^{−as}F(s)`), `laplace_initial_value`,
  `laplace_final_value` (`Err(Divergent)` for unstable poles).
- `FourierSeries` with `fourier_series_on(var, lower, upper, n)`,
  `coefficient_a/b/c`, `truncate`, `omega0`.
- Z-transform table and inverse extensions.

**Ergonomics**

- `Context::{from_f64 (exact dyadic), from_f64_approx, from_f64_nice,
  from_bigint, from_ratio, from_i128, from_u64, rational_str, decimal_str,
  complex, symbols, symbols_indexed, apply, sum, product}`.
- Operators with `f64`, `i32`, `u32`, `u64`, `i128`, `BigInt`, `Ratio`;
  compound assignment (`+=`, `*=`, …); `ToEx` and `Scalar` traits.
- `Ex::{as_rational, as_bigint, as_i64, compare_numeric, is_less_than,
  is_greater_than, probably_equal, eval_at, subs_map_with}`.
- `Equation` accessors (`lhs`, `rhs`, `swap`, `to_zero_equation`, `to_expr`),
  arithmetic with scalars and equations, `solve` / `solve_for` /
  `solve_or_empty`, `subs`, `is_satisfied`, `is_identity`, `apply`.
- `base::numeric::{f64_to_ratio_exact, f64_to_ratio_approx}`.
- `symplex-wasm`: `Session` (persistent context with `define`) and a full
  stateless API (`integrate_definite`, `to_c_fn`, `eval_decimal`, …).
- `symplex-build`: exact DH parameters via `from_f64_approx`,
  `RobotArmBuilder::generate_fk_matrix`, `"fk_matrix"` in TOML configs.

### Fixed

**Found by the new SymPy oracle and fixed before release**

- Inequality solver: poles are now sign-change points, both-negative
  branches are kept, and the natural domain is intersected in
  (`1/x > 2` → `(0, 1/2)`, `(x−1)/(x+1) ≥ 0` → `(−∞,−1) ∪ [1,∞)`,
  `√x < 2` → `[0, 4)`).  Undecidable cases return `ConditionSet`, never a
  guess.
- `solve_system_ex` returned non-solutions (Cardano emitted `cbrt` of a
  negative radicand, evaluated on the principal branch) and `Ok([])` for
  biquadratic eliminants (Ferrari `0/0`).  Every returned tuple is now
  verified against all equations at 30 digits.
- `rsolve_linear` hung on irrational cubic characteristic roots; roots are
  now `RootOf` values and constant fitting is budgeted.
- `series_at_infinity(atan x)` returned the garbage `atan(zoo)`; constant
  terms are now limits, and unevaluable results are formal `Series` nodes.
- `evalf` Bessel `J`/`Y` were wrong for `x ≳ 12` (doubled leading Hankel
  term, sign error in the recurrence, premature series→asymptotic switch);
  now 25+ digits at any `x`.
- `eval()` of `Piecewise` selected a later `True` branch over an earlier
  undecided one.
- `0 · oo` / `0 · zoo` were order-dependent (`nan` vs `0`).
- Debug-build panic (nested `Mul`) when multiplying numeric radicals such as
  `(√6/3)·(√3/3)`.
- Display of rational/negative bases: `(2/3)^x` printed as `2/3^x`.
- `free_symbols` counted bound index variables of `Sum`/`Product`/`RootOf`/
  `RootSum`/`ConditionSet`/`DefiniteIntegral` as free.
- `eval_decimal` truncated instead of rounding the last digit.
- `eval_f64` on compound expressions with free symbols reported a cache
  miss instead of `FreeSymbol { name }`.
- Assumption lattice: `oo` is positive, extended-real and infinite but not
  real/finite; queries are order-independent; contradictory declarations
  panic with a clear message.
- `nroots` missed real roots of odd/even polynomials (mirror-symmetric Aberth
  start points); real roots are snapped only after an exact Sturm count.
- Expression construction was proportional to tree size (sort keys
  concatenated whole subtrees); keys are now bounded and hashed, and the
  debug canonical-form verifier is iterative (deep expressions no longer
  overflow the stack).
- `sqrt(<large integer>).eval()` trial-divided to `√n` (14 s); square factors
  are now found via bounded `factorint`.  Radical normal form unified:
  `√(1/2) = 1/√2 = √2/2`, `√(4/9) = 2/3`, `∛54 = 3∛2`.
- `Context::rational(p, 0)` panicked; it now returns `zoo` (`nan` for
  `0/0`).
- `abs(3 + 4i)` folds to `5`.
- Generated `no_std` code called `libm::abs` (does not exist); now `fabs`.
  `symplex-build` emitted the `symplex_rt` runtime once per function.
- `expr_type()` reported `RootOf` as unevaluated; `piecewise_simplify`
  ignored assumption-decided conditions; `BoolEx::simplify` gained
  consensus.
- Parser: `binomial`, `beta`, `bessel{j,y,i,k}`, `cot/sec/csc/coth/sech/csch`,
  `min`/`max`, `polygamma`, `Sum`/`Product`, `Integral(f, x[, a, b])`, `n!`.
- `expr!(ctx, 2^10)` (purely numeric bodies) now compiles.

**Other**

- `∫₋₁¹ dx/x²` and other integrals across interior poles no longer return a
  finite value.
- `fourier_series` coefficients for `|x|`, `sign(x)` and piecewise inputs.
- Sign error in shifted alternating half-integer p-series.
- Gosper: dispersion via a bounded gcd scan instead of resultant
  interpolation (`Σ k⁸·2ᵏ` from 23 s to 26 ms); certificate degree cap.
- Gruntz limits: wrong answers for several `exp`/`ln` towers; work budget
  prevents hangs.
- Binomial series for large `|n|`; series at hidden valuations (`1/x` at
  order 1).
- `matrix_exp` for numeric complex eigenvalues (`sin(−1)` parity);
  Jordan chains for repeated eigenvalues; nilpotent blocks.
- Real-root parity in the polynomial root counter.
- `factor_zassenhaus` on non-square-free input.
- Log-to-real exactness guard; polar-form complex powers.
- Definite integrator rejects leaked limit-engine dummies; assumption-decided
  `Piecewise` branches.
- `eval_f64_with` reports `FreeSymbol` for unbound symbols.

### Infrastructure

- CI rewritten: fmt / clippy / test / UI compile-fail (pinned toolchain
  `1.95.0`, `TRYBUILD=overwrite` to refresh snapshots) / sub-crates
  (`symplex-macros`, `symplex-build`, `symplex-wasm` native + `wasm32`, fuzz
  build) / docs (`cargo doc -D warnings` + `mdbook build`) / MSRV `1.93.0` /
  every non-interactive example run.
- GitHub Pages deployment of the mdBook.
- `tests/v02_*` integration suites per area, one concept per test and
  each under a few seconds; SymPy 1.14 oracle (`tests/fixtures/*.json`,
  ~1,400 fixtures, one `#[test]` per subcategory, strict-xfail known-bug
  tables); `tests/README.md` documents the layout and how to regenerate
  fixtures.
- Crate, `symplex-macros`, `symplex-build` and `symplex-wasm` at 0.2.0.

## [0.1.0]

Initial public release: exact arithmetic on `Ratio<BigInt>`, hash-consed
expression arena, differentiation, indefinite integration (Risch,
Rothstein–Trager, Lazard–Rioboo–Trager, heuristics), Gruntz limits,
series, Laplace and Z-transforms, polynomial solving through quartic with
`RootOf`/`RootSum`, Gröbner bases, 13 ODE classes, symbolic matrices with
eigenvalues/Jordan form/matrix exponential, algebraic number fields ℚ(α),
Rust code generation with CSE, compile-time dimensional analysis, and the
`symplex-macros`, `symplex-build` and `symplex-wasm` companion crates.

[0.3.0]: https://github.com/cgorski/symplex/releases/tag/v0.3.0
[0.2.0]: https://github.com/cgorski/symplex/releases/tag/v0.2.0
[0.1.0]: https://github.com/cgorski/symplex/releases/tag/v0.1.0
