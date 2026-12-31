//! Tests of block 24 (0.66.0), lane NUMBERS: the own number types in every signature.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.65.0, release build.  The operators, the roots, the shifts, the comparisons and the
//! functions of `Complex64` are held against `num-bigint`, `num-rational` and `num-complex` in
//! `tests/proptests/proptest_number_types.rs`; here is what a program sees.

use std::path::{Path, PathBuf};

use num_bigint::BigInt;
use symplex::num::{Complex64, DivRem, Integer, Rational, RationalParts, q, qi};
use symplex::prelude::{Context, Matrix};

/// Before: a number came from `num_bigint::BigInt::from(5)` and `BigInt::parse_bytes(b"..", 10)`, a
/// dependency of the program of the same version as the library's; comparing it with a literal needed
/// `BigInt::from(3)` on the other side.  Oracle: arithmetic by hand.
#[test]
fn a_literal_a_word_and_a_text_become_an_integer() {
    let n: Integer = "123456789012345678901234567890".parse().unwrap();
    assert_eq!(n.to_string(), "123456789012345678901234567890");
    assert_eq!(&n % 10, 0);
    assert_eq!(&n / &n, 1);
    assert!(n > i64::MAX && 0 < n && n != u128::MAX);
    let (small, word) = (Integer::from(5), Integer::from(i64::MIN));
    assert_eq!(small, 5_u8);
    assert_eq!(word, i64::MIN);
    assert_eq!(Integer::from(&n), n);
    assert!("12a".parse::<Integer>().is_err());
    assert!("".parse::<Integer>().is_err());
}

/// Before: `Ratio::new(BigInt::from(1), BigInt::from(3))`; a zero denominator panicked; `{:?}` printed
/// `Ratio { numer: 1, denom: 3 }`; `q` was only in `symplex::linprog`.  Oracle: arithmetic by hand.
#[test]
fn a_fraction_is_written_compared_and_printed() {
    let third = Rational::new(1, 3).unwrap();
    assert_eq!(third, q(1, 3));
    assert_eq!(third, q(-2, -6));
    assert_eq!(
        (format!("{third}"), format!("{third:?}")),
        ("1/3".into(), "1/3".into())
    );
    assert_eq!("1/3".parse::<Rational>().unwrap(), third);
    assert_eq!(&third * 3, 1);
    assert_eq!(qi(2), Integer::from(2));
    assert!(0 < third && third < 1 && third != 0);
    assert!(Rational::new(1, 0).is_err());
    // An argument by value, by reference, or a primitive.
    let (a, b) = (Integer::from(6), Integer::from(4));
    assert_eq!(Rational::new(&a, &b).unwrap(), q(3, 2));
    assert_eq!(Rational::new(a, 4_u64).unwrap(), q(3, 2));
}

/// Before (0.61 to 0.65): `Rational::pow` took an `i32` and returned an `Option`, `None` only for a
/// negative power of zero, so that `x.pow(2)` had to be unwrapped.  Oracle: arithmetic by hand.
#[test]
fn a_natural_power_of_a_fraction_is_a_fraction() {
    assert_eq!(q(-2, 3).pow(3), q(-8, 27));
    assert_eq!(q(0, 1).pow(0), 1);
    assert_eq!(q(-2, 3).checked_pow(-3), Some(q(-27, 8)));
    assert_eq!(q(0, 1).checked_pow(-1), None);
    assert_eq!(q(0, 1).recip(), None);
}

/// Before: the values of the library were `BigInt`s.  A program that has some keeps them: bytes and
/// text go both ways.  Oracle: `num-bigint` 0.4.
#[test]
fn numbers_of_num_bigint_come_in_and_go_out() {
    for text in [
        "0",
        "-1",
        "255",
        "-256",
        "18446744073709551616",
        "-123456789012345678901234567890",
    ] {
        let foreign: BigInt = text.parse().unwrap();
        let own = Integer::from_signed_bytes_le(&foreign.to_signed_bytes_le());
        assert_eq!(own.to_string(), text);
        assert_eq!(own, foreign.to_string().parse::<Integer>().unwrap());
        assert_eq!(
            BigInt::from_signed_bytes_le(&own.to_signed_bytes_le()),
            foreign
        );
    }
}

/// Before: `ctx.from_bigint(BigInt)`, `from_i128`, `from_u64`, `from_ratio(Ratio<BigInt>)`, `as_bigint`,
/// `as_ratio_parts`: a name for each type.  Oracle: the printed form.
#[test]
fn an_expression_takes_and_gives_the_numbers() {
    let ctx = Context::new();
    let big = Integer::from(2).pow(100);
    assert_eq!(
        ctx.from_integer(&big).to_string(),
        "1267650600228229401496703205376"
    );
    assert_eq!(
        ctx.from_integer(big.clone()).as_integer(),
        Some(big.clone())
    );
    assert_eq!(ctx.from_integer(7), ctx.int(7));
    assert_eq!(
        ctx.from_integer(u64::MAX).to_string(),
        "18446744073709551615"
    );
    assert_eq!(ctx.from_rational(q(6, -4)), ctx.rational(-3, 2));
    assert_eq!(ctx.from_rational(&big), ctx.from_integer(&big));
    assert_eq!(ctx.rational(1, 2).as_integer(), None);
    let RationalParts { numer, denom } = ctx.rational(6, -4).as_rational().unwrap().into_parts();
    assert_eq!((numer, denom), (Integer::from(-3), Integer::from(2)));
    // In a formula, on either side of an operator.
    let x = ctx.symbol("x");
    assert_eq!(
        (&x * q(1, 2) + big.clone()).to_string(),
        (q(1, 2) * &x + big).to_string()
    );
}

/// Before: `Matrix::from_ratio`, `Matrix::from_bigint`, `to_bigint_rows`.  Oracle: the entries.
#[test]
fn a_matrix_takes_and_gives_rows_of_numbers() {
    let ctx = Context::new();
    let fractions = vec![vec![q(1, 2), q(3, 1)], vec![q(-5, 7), q(0, 1)]];
    let m = Matrix::from_rational_rows(&ctx, &fractions).unwrap();
    assert_eq!(m.to_rational_rows(), Some(fractions));
    assert_eq!(m.to_integer_rows(), None);
    let integers = vec![vec![Integer::from(1), Integer::from(-2)]];
    let m = Matrix::from_integer_rows(&ctx, &integers).unwrap();
    assert_eq!(m.to_integer_rows(), Some(integers));
}

/// Before: the arguments of number theory were `impl Into<BigInt>`, which a `&BigInt` is not.
/// Oracle: 97 is prime, 91 = 7 · 13, ⌊√99⌋ = 9.
#[test]
fn number_theory_takes_a_borrowed_integer() {
    use symplex::ntheory::{isprime, isqrt};
    let n = Integer::from(97);
    assert!(isprime(&n) && isprime(97) && !isprime(91_u64) && isprime(n));
    assert_eq!(isqrt(Integer::from(99)), Some(Integer::from(9)));
}

/// Before: `BigInt::sqrt` and `nth_root` panic for a negative number, and `symplex::num::Integer` had
/// neither.  Oracle: `r^n <= |a| < (r + 1)^n`, in exact arithmetic.
#[test]
fn roots_are_floors_or_none() {
    let a: Integer = Integer::from(10).pow(75) + 12345;
    for n in [1_u32, 2, 3, 7, 75, 300] {
        let r = a.nth_root(n).unwrap();
        let above: Integer = &r + 1;
        assert!(r.pow(n) <= a && a < above.pow(n), "{n}");
        let want = (n % 2 == 1).then(|| -&r);
        assert_eq!((-&a).nth_root(n), want, "{n}");
    }
    assert_eq!(a.nth_root(2), a.sqrt());
    assert_eq!((a.nth_root(0), (-a).sqrt()), (None, None));
    assert_eq!(Integer::from(0).nth_root(4), Some(Integer::from(0)));
    let DivRem { remainder, .. } = Integer::from(96)
        .checked_div_rem(&Integer::from(32))
        .unwrap();
    assert_eq!(
        (remainder, Integer::from(96).trailing_zeros()),
        (Integer::from(0), Some(5))
    );
}

/// Before (0.61 to 0.65): `symplex::num::Complex64` had arithmetic only; the prelude's was `num_complex`'s.
/// Oracle: mpmath 1.3 at 30 digits: `exp(1+2j)`, `log(-1-1j)`, `power(1+2j, 3-1j)`, `acos(2+0.5j)` and so on,
/// the call of each line.
#[test]
fn complex_functions_have_the_values_of_mpmath() {
    let z = Complex64::new;
    let near = |a: Complex64, re: f64, im: f64| {
        let d = (a - z(re, im)).norm();
        assert!(d <= 1e-13 * a.norm(), "{a} against {re} {im}");
    };
    near(z(3.0, 4.0).sqrt(), 2.0, 1.0);
    near(z(1.0, 2.0).exp(), -1.1312043837568135, 2.4717266720048188);
    near(z(-1.0, -1.0).ln(), 0.34657359027997264, -2.356194490192345);
    near(
        z(1.0, 2.0).powc(z(3.0, -1.0)),
        -27.43638199160605,
        19.7893103650107,
    );
    near(z(1.0, 2.0).powf(2.5), -6.9606644595719, 2.729624464784006);
    near(z(1.0, 2.0).powi(-3), -0.088, 0.016);
    near(z(1.0, 2.0).sin(), 3.165778513216168, 1.9596010414216058);
    near(z(1.0, 2.0).tan(), 0.03381282607989669, 1.0147936161466335);
    near(z(2.0, 0.5).acos(), 0.27775425655771396, -1.3618009008578458);
    near(z(2.0, 0.5).asin(), 1.2930420702371828, 1.3618009008578458);
    near(
        z(0.5, -2.0).atanh(),
        0.09641562020299617,
        -1.1265564408348223,
    );
    near(
        z(0.5, -2.0).asinh(),
        1.3618009008578458,
        -1.2930420702371828,
    );
    near(
        z(0.5, -2.0).acosh(),
        1.4657153519472905,
        -1.3497776911720127,
    );
    near(z(0.5, -2.0).tanh(), 1.3212865837711918, 0.8508781211449377);
}

/// The Rust files below `dir`.
fn rust_files(dir: &Path, all: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, all);
        } else if path.extension().is_some_and(|e| e == "rs") {
            all.push(path);
        }
    }
}

/// Before: 231 files of the library named `num_bigint`, `num_rational` or `num_traits`, and 79 lines of
/// the listing of the interface.  Now the big-integer backend has a name in three places, the crate of the
/// fractions and the one of the complex numbers in none, and the traits of the two helper crates are used
/// for machine words and for the backend only: this number goes down, not up.  Oracle: the source.
#[test]
fn no_foreign_number_type_in_the_library() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let listing = std::fs::read_to_string(root.join("api/public.txt")).unwrap();
    let foreign = [
        "num_bigint",
        "num_rational",
        "num_traits",
        "num_integer",
        "num_complex",
    ];
    let named: Vec<&str> = listing
        .lines()
        .filter(|l| foreign.iter().any(|name| l.contains(name)))
        .collect();
    assert!(
        named.is_empty(),
        "a foreign number type in the interface: {named:#?}"
    );

    let backend = ["base/number/", "base/bigfloat.rs", "base/bernoulli.rs"];
    let mut files = Vec::new();
    rust_files(&root.join("src"), &mut files);
    let (mut wrong, mut helpers) = (Vec::new(), 0);
    for file in files {
        let name = file
            .strip_prefix(root.join("src"))
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if backend.iter().any(|b| name.starts_with(b)) {
            continue;
        }
        let text = std::fs::read_to_string(&file).unwrap();
        // The unit tests may use the old types as oracles.
        let code = text.split("\n#[cfg(test)]\nmod ").next().unwrap();
        for line in code
            .lines()
            .map(str::trim_start)
            .filter(|l| !l.starts_with("//"))
        {
            if ["num_bigint", "num_rational", "num_complex"]
                .iter()
                .any(|n| line.contains(n))
            {
                wrong.push(format!("{name}: {line}"));
            }
            helpers += usize::from(line.contains("num_traits") || line.contains("num_integer"));
        }
    }
    assert!(wrong.is_empty(), "use `symplex::num`: {wrong:#?}");
    assert!(
        helpers <= HELPER_LINES,
        "{helpers} lines name `num_traits` or `num_integer`, allowed {HELPER_LINES}"
    );
}

/// The lines of the library that name `num_traits` or `num_integer` outside the backend's files.
const HELPER_LINES: usize = 22;
