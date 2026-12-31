# Numbers

Every exact number that symplex takes or gives is one of its own types, from `symplex::num`: an [`Integer`](https://docs.rs/symplex/latest/symplex/num/struct.Integer.html) of any size or a [`Rational`](https://docs.rs/symplex/latest/symplex/num/struct.Rational.html) in lowest terms. No other crate is needed beside symplex, and no trait has to be imported: everything is a method or an operator.

```rust
use symplex::num::{q, Integer, Rational};

fn main() {
    let n: Integer = "123456789012345678901234567890".parse().unwrap();   // from a text
    let k = Integer::from(10);                                            // from any primitive integer
    println!("{}", &n / &k + 1);             // 12345678901234567890123456790
    assert!(n > 0 && &n % 10 == 0);          // compared with a literal

    let third = Rational::new(1, 3).unwrap();    // an error for a zero denominator
    assert_eq!(third, q(1, 3));                  // the short form for literals; it panics for `q(1, 0)`
    println!("{}", third + q(1, 6));             // 1/2
    assert_eq!(q(6, 3), 2);
    assert_eq!("22/7".parse::<Rational>().unwrap().floor(), 3);
}
```

## In and out of an expression

```rust
use symplex::num::{q, Integer};
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let big = Integer::from(2).pow(100);
    let e = ctx.from_integer(&big) * &x + q(1, 3);        // a number can stand in a formula as it is
    println!("{e}");                                      // 1267650600228229401496703205376*x + 1/3

    let value = e.subs(&x, &ctx.rational(1, 2)).eval();
    let r = value.as_rational().unwrap();                 // `None` if the expression is not a number
    println!("{} / {}", r.numer(), r.denom());            // 1901475900342344102245054808065 / 3
    println!("{:e}", r.to_f64());                         // 6.338253001141147e29
    assert_eq!(ctx.int(42).as_integer(), Some(Integer::from(42)));
}
```

`ctx.from_integer` and `ctx.from_rational` take a number by value or by reference, or a primitive integer; functions such as `isprime` and `binomial` do the same.

## What can fail, and how it says so

| | |
|---|---|
| `Rational::new(a, 0)`, a text that is no number | `Err` |
| `checked_div`, `recip`, `checked_pow` for a division by zero; `sqrt`, `nth_root` where there is no real root; `to_i64`, `to_u8`, … for a value out of range | `None` |
| `/` and `%` by zero, `q(1, 0)` | panic, as Rust's own integers do |
| `to_f64` | never: the nearest `f64`, `±∞` beyond the range |

`/` of two `Integer`s rounds toward zero like `/` of two `i64`; for the fraction write `Rational::new(a, b)`, or `Rational::from(a) / b`. A decimal text (`1.25e-3`) is a [`Decimal`](https://docs.rs/symplex/latest/symplex/num/struct.Decimal.html), whose `to_rational` is exact.

The type of a literal is any of the twelve primitive ones, so the compiler asks for a type where a method follows at once: `let m: Integer = &n + 1;`, then `m.pow(2)`. For the same reason `n == text.parse().unwrap()` has to say `text.parse::<Integer>()`.

## Complex doubles

`Complex64` (also in the prelude) is a pair of `f64` with the operators, `norm`, `arg`, `conj` and the elementary functions, principal values throughout:

```rust
use symplex::num::Complex64;

fn main() {
    let z = Complex64::new(3.0, 4.0);
    println!("{} {}", z.norm(), z.sqrt());                                 // 5 2+1i
    let w = (Complex64::I * std::f64::consts::PI).exp();
    assert!((w + 1.0).norm() < 1e-15);
}
```

## A program that uses `num-bigint` itself

Numbers go both ways as bytes, or as text:

```text
let own     = Integer::from_signed_bytes_le(&foreign.to_signed_bytes_le());
let foreign = BigInt::from_signed_bytes_le(&own.to_signed_bytes_le());
let own: Integer = foreign.to_string().parse()?;
```

A fraction is its two parts: `Rational::new(numer, denom)?` one way, `q.numer()` and `q.denom()` the other.

## Coming from 0.65 or older

Until 0.65 the numbers were `num_bigint::BigInt`, `num_rational::Ratio<BigInt>` and `num_complex::Complex64`. A script in the repository rewrites a program, and lists what it leaves to you:

```sh
python3 scripts/codemod/codemod.py numbers ../my-program/src            # shows what it would change
python3 scripts/codemod/codemod.py numbers ../my-program/src --apply    # writes the files
```

| Before | Now |
|---|---|
| `BigInt`, `Ratio<BigInt>`, `BigRational` | `Integer`, `Rational`, `Rational` |
| `use num_traits::{Zero, One, Signed, ToPrimitive};` | nothing: `is_zero`, `abs`, `to_i64` … are methods |
| `Ratio::new(a, b)` (panics for `b = 0`) | `Rational::new(a, b)?`, `q(1, 3)` |
| `q.to_f64().unwrap()` | `q.to_f64()` |
| `q.recip()`, `q.pow(-2)` (panic for `0`) | `q.recip()?`, `q.checked_pow(-2)?`; `q.pow(2)` takes a `u32` |
| `q.floor().to_integer()`, `q.to_integer()` | `q.floor()`, `q.trunc()`: an `Integer` |
| `BigInt::parse_bytes(b"12", 10)` | `"12".parse::<Integer>()`, `Integer::from_str_radix("12", 10)` |
| `ctx.from_bigint(n)`, `ctx.from_u64(n)`, `ctx.from_i128(n)` | `ctx.from_integer(n)` |
| `ctx.from_ratio(q)` | `ctx.from_rational(q)` |
| `e.as_bigint()` | `e.as_integer()` |
| `e.as_ratio_parts()` | `e.as_rational()`, then `numer()` and `denom()` |
| `Matrix::from_ratio`, `Matrix::from_bigint`, `m.to_bigint_rows()` | `Matrix::from_rational_rows`, `Matrix::from_integer_rows`, `m.to_integer_rows()` |
| `lll(Rational64::new(3, 4))` | `lll(&q(3, 4))`, `lll_default()` |
