//! Tests of block 24 (0.66.0), lane AUDIT-CODE: compiled functions and generated code.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.65.0, release build.  The oracle calls are mpmath 1.3 at 40 digits, each argument
//! the exact value of its `f64`.
#![allow(clippy::excessive_precision)]

use symplex::codegen::{CodegenOptions, MathBackend, Precision};
use symplex::prelude::*;

/// The distance of `v` from `right` in units of the last place.
fn ulps(v: f64, right: f64) -> f64 {
    if v == right {
        return 0.0;
    }
    ((v - right) / (right.abs() * f64::EPSILON)).abs() * 2.0
}

fn at(formula: &str, args: &[&str], point: &[f64]) -> f64 {
    let ctx = Context::new();
    let e = ctx.parse(formula).unwrap();
    e.compile(args).unwrap().call(point)
}

/// Compile and run a generated function `f`; `None` where the compiler is missing.
fn run(tool: &str, tag: &str, code: &str, points: &[&[f64]]) -> Option<Vec<f64>> {
    use std::process::Command;
    let version = Command::new(tool).arg("--version").output();
    if !version.is_ok_and(|o| o.status.success()) {
        eprintln!("{tool} is not here: skipped");
        return None;
    }
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("v36_s24b_{tag}_{tool}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let calls: Vec<String> = points
        .iter()
        .map(|p| {
            // Through `v`, or gcc computes `tgamma(13.0)` itself, and exactly.
            let given = p.iter().map(|x| match tool {
                "cc" => format!("v({x:?})"),
                _ => format!("std::hint::black_box({x:?})"),
            });
            let given: Vec<String> = given.collect();
            match tool {
                "cc" => format!("printf(\"%.17g\\n\", f({}));", given.join(", ")),
                _ => format!("println!(\"{{:e}}\", f({}));", given.join(", ")),
            }
        })
        .collect();
    let calls = calls.join("\n");
    let built = if tool == "cc" {
        let text = format!("{code}\n#include <stdio.h>\nstatic double v(volatile double x) {{ return x; }}\nint main(void) {{ {calls} return 0; }}\n");
        std::fs::write(dir.join("f.c"), text).unwrap();
        let args = ["-std=c99", "-O1", "f.c", "-lm", "-o", "f"];
        Command::new("cc").current_dir(&dir).args(args).output()
    } else {
        let text =
            format!("#![allow(dead_code, unused_parens)]\n{code}\nfn main() {{ {calls} }}\n");
        std::fs::write(dir.join("f.rs"), text).unwrap();
        let args = [
            "--edition",
            "2021",
            "-Cdebug-assertions=on",
            "-o",
            "f",
            "f.rs",
        ];
        Command::new("rustc").current_dir(&dir).args(args).output()
    }
    .unwrap();
    assert!(
        built.status.success(),
        "{}\n{code}",
        String::from_utf8_lossy(&built.stderr)
    );
    let out = Command::new(dir.join("f")).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
    let number = |line: &str| match line.trim().trim_start_matches('-') {
        "nan" => f64::NAN,
        _ => line.trim().parse().unwrap(),
    };
    Some(text.lines().map(number).collect())
}

/// `formula` at the points in `compile`, generated Rust and generated C, all with the same answer.
fn everywhere(tag: &str, formula: &str, args: &[&str], points: &[&[f64]], right: &[f64], tol: f64) {
    everywhere_or(tag, formula, args, points, right, tol, 0.0);
}

/// [`everywhere`] for a formula whose C takes a function from `<math.h>`: there an absolute error of `c_abs` is allowed,
/// since the C library is not ours.
fn everywhere_or(
    tag: &str,
    formula: &str,
    args: &[&str],
    points: &[&[f64]],
    right: &[f64],
    tol: f64,
    c_abs: f64,
) {
    let ctx = Context::new();
    let e = ctx.parse(formula).unwrap();
    let f = e.compile(args).unwrap();
    let compiled: Vec<f64> = points.iter().map(|p| f.call(p)).collect();
    let rust = run("rustc", tag, &e.to_rust_fn("f", args).unwrap(), points);
    let c = run("cc", tag, &e.to_c_fn("f", args).unwrap(), points);
    for (name, values) in [("compile", Some(compiled)), ("Rust", rust), ("C", c)] {
        for ((v, r), p) in values.iter().flatten().zip(right).zip(points) {
            assert!(
                ulps(*v, *r) <= tol || (name == "C" && (v - r).abs() <= c_abs),
                "{name}: {formula} at {p:?}: {v:e}, right {r:e}"
            );
        }
    }
}

/// An argument that has the name of a temporary, as whoever compiles the parts of `Ex::cse` has it.
/// Before: `compile` gave 1.0, generated Rust 14.298, and C read `t0` before it had a value.
/// Oracle: `3*2 + sin(1) + exp(1)` = 9.559752813266941742.
#[test]
fn an_argument_may_be_called_like_a_temporary() {
    let formula = "3*__cse_0 + sin(__cse_0*x) + exp(__cse_0*x)";
    let right = [9.559_752_813_266_941_742];
    everywhere(
        "cse",
        formula,
        &["__cse_0", "x"],
        &[&[2.0, 0.5]],
        &right,
        2.0,
    );
    // Also if the formula does not have it.
    let ctx = Context::new();
    let e = ctx.parse("sin(y*x) + exp(y*x)").unwrap();
    let args = ["__cse_0", "y", "x"];
    let right = 3.559_752_813_266_941_742;
    let v = run(
        "rustc",
        "cse2",
        &e.to_rust_fn("f", &args).unwrap(),
        &[&[7.0, 2.0, 0.5]],
    );
    assert!(v.is_none_or(|v| ulps(v[0], right) <= 2.0));
    // The parts of `cse`, one after the other.
    let e = ctx
        .parse("(x*y + sin(x*y))^2*exp(x*y + sin(x*y)) + ln(x*y)")
        .unwrap();
    let (parts, last) = e.cse();
    let mut names = vec!["x".to_string(), "y".to_string()];
    let mut values = vec![0.5, 3.0];
    for (name, value) in &parts {
        let args: Vec<&str> = names.iter().map(String::as_str).collect();
        values.push(value.compile(&args).unwrap().call(&values));
        names.push(name.to_string());
    }
    let args: Vec<&str> = names.iter().map(String::as_str).collect();
    let whole = e.compile(&["x", "y"]).unwrap().call(&[0.5, 3.0]);
    assert!(ulps(last.compile(&args).unwrap().call(&values), whole) <= 4.0);
}

/// Equal products leave 0.  Before, in generated Rust and C (`mul_add` rounds one of the two products
/// and not the other): the root of `a*b - c*d` with `a = c`, `b = d` was NaN at 17 of 49 points and up
/// to 5.2e-9 at 19; the determinant of a singular matrix 2.7e-17.  `compile` was right.
/// Oracle: the difference of a number and itself.
#[test]
fn equal_products_cancel() {
    let grid: Vec<Vec<f64>> = (1..8)
        .flat_map(|i| (1..8).map(move |j| (f64::from(i) / 10.0, f64::from(j) / 10.0)))
        .map(|(a, b)| vec![a, b, a, b])
        .collect();
    let points: Vec<&[f64]> = grid.iter().map(Vec::as_slice).collect();
    let zero = [0.0; 49];
    let args = ["a", "b", "c", "d"];
    everywhere("det", "a*d - b*c", &args, &points, &zero, 0.0);
    everywhere("root", "sqrt(a*b - c*d)", &args, &points, &zero, 0.0);
    // The products in temporaries.
    let shared = "sqrt(a*b - c*d) + sin(c*d)*0 + (exp(a*b) - exp(c*d))";
    everywhere("temps", shared, &args, &points, &zero, 0.0);
    // One product, or products that are added: still one rounding.
    let ctx = Context::new();
    // clang fuses `a*d - b*c` itself where the processor can (ARM) and is told not to, here and nowhere else.
    let c = |formula: &str| ctx.parse(formula).unwrap().to_c_fn("f", &args).unwrap();
    for formula in ["a*d - b*c", "sqrt(a*b - c*d)", shared, "b^2 - 3*a*c"] {
        assert!(c(formula).contains("FP_CONTRACT OFF"), "{formula}");
    }
    for formula in ["a*b + c*d", "a*b - c", "sin(a) - b"] {
        assert!(!c(formula).contains("FP_CONTRACT"), "{formula}");
    }
    for formula in [
        "a*x + b",
        "a*x - b",
        "a*x + b*y",
        "3*x - 2*y",
        "a*x^2 + b*x + c",
    ] {
        let e = ctx.parse(formula).unwrap();
        let code = e.to_rust_fn("f", &["a", "b", "c", "x", "y"]).unwrap();
        assert!(code.contains("mul_add"), "{code}");
    }
}

/// Before: `compile`, Rust and C did not return: a loop over all numbers below the argument.
/// Oracle: `fac2(300)` = 8.1544140693805943e307, `fac2(301)` = 1.13e309, `fac2(-313)` = 3.2e-322.
#[test]
fn the_double_factorial_of_a_large_number_returns() {
    let points: [&[f64]; 6] = [
        &[300.0],
        &[301.0],
        &[1e15],
        &[1e300],
        &[-1e15 - 1.0],
        &[-3.0],
    ];
    let f = |x: f64| at("factorial2(x)", &["x"], &[x]);
    assert!((f(300.0) / 8.154_414_069_380_594_3e307 - 1.0).abs() < 1e-13);
    let right = [
        f(300.0),
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
        0.0,
        -1.0,
    ];
    everywhere("fac2", "factorial2(x)", &["x"], &points, &right, 0.0);
}

/// Values beyond the range are infinite, with their sign.  Before: NaN (a recurrence subtracted ∞ from
/// ∞) in `compile`, Rust and C.  Oracle: `chebyt(5, 1e300)` = 1.6e1501, `legendre(17, -1e300)` =
/// -1.78e5104, `laguerre(3, 0, 1e200)` = -1.67e599, `hermite(40, 1e15)` = 1.1e612,
/// `fibonacci(100000)` = 2.6e20898, `bessely(5, 1e-300)` = -2.4446e1502.
#[test]
fn beyond_the_range_is_infinite() {
    let inf = f64::INFINITY;
    for (tag, formula, x, right) in [
        ("t5", "chebyshev_t(5, x)", 1e300, inf),
        ("u4", "chebyshev_u(4, x)", -1e200, inf),
        ("p17", "legendre(17, x)", -1e300, -inf),
        ("l3", "laguerre(3, x)", 1e200, -inf),
        ("l3m", "laguerre(3, x)", -1e200, inf),
        ("h40", "hermite(40, x)", 1e15, inf),
        ("fib", "fibonacci(x)", 1e5, inf),
        ("fibm", "fibonacci(x)", -1e5, -inf),
        ("luc", "lucas(x)", 1e5, inf),
        ("y5", "bessely(5, x)", 1e-300, -inf),
    ] {
        everywhere(tag, formula, &["x"], &[&[x]], &[right], 0.0);
    }
    // In between, a large term is scaled and not lost: `chebyt(60, 300)`.
    let t = at("chebyshev_t(60, x)", &["x"], &[300.0]);
    assert!(
        (t / 2.443_276_650_626_062_1e166 - 1.0).abs() < 1e-14,
        "{t:e}"
    );
}

/// A small `n` and a large whole `k`.  Before: -1.0040821386178224e-14, -7.308510848000724e-08 and 0 (in
/// `n - k + 1` the last digits of `n` were lost).
/// Oracle: `binomial(1e-9, 100000)`, `binomial(0.3, 100000)`, `binomial(-1e-9, 100000)`,
/// `binomial(2e-12, 100000)`.
#[test]
fn the_binomial_of_a_small_n_and_a_large_k() {
    let points: [&[f64]; 4] = [&[1e-9, 1e5], &[0.3, 1e5], &[-1e-9, 1e5], &[2e-12, 1e5]];
    let right = [
        -9.999_999_879_098_640_046_8e-15,
        -7.308_510_847_952_155_301_9e-8,
        1.000_000_012_090_136_264_4e-14,
        -1.999_999_999_951_639_415_3e-17,
    ];
    everywhere("binom", "C(n, k)", &["n", "k"], &points, &right, 400.0);
}

/// Before: 365 units of the last place at -581.5 (`exp(x - ln(2πx)/2)` loses `x·ε`).
/// Oracle: `besseli(0, 593.5)`, `besseli(0, 712)`, `besseli(1, -650)`.
#[test]
fn the_modified_bessel_function_of_a_large_argument() {
    let points: [&[f64]; 2] = [&[593.5], &[712.0]];
    let right = [
        9.291_081_290_774_366_888_4e255,
        2.468_411_057_762_752_429_8e307,
    ];
    everywhere("i0", "besseli(0, x)", &["x"], &points, &right, 12.0);
    let right = [-3.059_256_398_952_906_353_6e280];
    everywhere("i1", "besseli(1, x)", &["x"], &[&[-650.0]], &right, 12.0);
}

/// ln Γ next to its zeros 1 and 2 (row B-C17-02).  Before, `compile` and Rust: -5.772161639217568e-10,
/// 4.227840299181327e-10, -0.12002750294299157 (89 units of the last place), 0.007280197475991008.
/// Oracle: `loggamma(x)`.
#[test]
fn ln_gamma_next_to_its_zeros() {
    let points: [&[f64]; 6] = [
        &[1.0 + 1e-9],
        &[2.0 + 1e-9],
        &[1.517],
        &[2.017],
        &[0.25],
        &[7.3],
    ];
    let right = [
        -5.772_157_118_381_039_519_2e-10,
        4.227_843_704_022_669_647_6e-10,
        -0.120_027_502_942_992_808_72,
        0.007_280_197_475_990_952_485_2,
        1.288_022_524_698_077_457_4,
        7.147_892_523_022_248_692_1,
    ];
    // `lgamma` of MinGW is off by 1e-18 at 1 + 1e-9, which is the ninth digit of the value.
    let c_abs = if cfg!(windows) { 1e-15 } else { 0.0 };
    for (tag, formula) in [("lgamma", "LogGamma(x)"), ("lgabs", "ln(abs(Gamma(x)))")] {
        everywhere_or(tag, formula, &["x"], &points, &right, 8.0, c_abs);
    }
    assert_eq!(at("LogGamma(x)", &["x"], &[1.0]), 0.0);
    assert_eq!(at("LogGamma(x)", &["x"], &[2.0]), 0.0);
}

/// Before, `compile`: 1.6486648137648485, 2.7182682371975284 and 7.178979876918517e-27 (`powi`
/// multiplies its rounding errors); Rust and C were right.  Oracle: `mpf(x)**n`.
#[test]
fn large_powers_have_all_their_digits() {
    let daily = 1.0 + 0.05 / 365.0;
    everywhere(
        "p3650",
        "x^3650",
        &["x"],
        &[&[daily]],
        &[1.648_664_813_765_234_644_7],
        2.0,
    );
    let right = [2.718_268_237_192_297_419_8];
    everywhere("p100000", "x^100000", &["x"], &[&[1.00001]], &right, 2.0);
    everywhere(
        "p50",
        "x^50",
        &["x"],
        &[&[0.3]],
        &[7.178_979_876_918_512_603_9e-27],
        2.0,
    );
}

/// Before, `compile` and Rust: -8.40562138993207 (std loses digits next to -1, not next to 1).
/// Oracle: `atanh(-0.9999999)`.
#[test]
fn atanh_next_to_minus_one() {
    let right = [-8.405_621_391_022_309_860_9];
    everywhere("atanh", "atanh(x)", &["x"], &[&[-0.999_999_9]], &right, 4.0);
}

/// The rounding of `x + 1` inside Γ.  Before, all back ends: 614 units of the last place off for x! at
/// 127.26, 262 for x!! at 127.48.  Oracle: `gamma(mpf(127.8) + 1)`, `fac2(127.8)`.
#[test]
fn a_factorial_between_whole_numbers() {
    let right = [
        1.460_316_115_877_436_348_2e215,
        2.399_556_816_839_589_906_7e88,
    ];
    everywhere(
        "fact2",
        "factorial(x)",
        &["x"],
        &[&[127.8], &[63.6]],
        &right,
        30.0,
    );
    let right = [1.409_116_842_786_720_143_5e108];
    everywhere("fac22", "factorial2(x)", &["x"], &[&[127.8]], &right, 30.0);
}

/// `n!` in C is `tgamma(n + 1)` no more.  Before: `factorial(12)` = 479001599.99999994 in C.
/// Oracle: 12! = 479001600, 22! = 1124000727777607680000.
#[test]
fn factorials_in_c_are_whole() {
    let points: [&[f64]; 4] = [&[0.0], &[12.0], &[13.0], &[22.0]];
    let right = [
        1.0,
        479_001_600.0,
        6_227_020_800.0,
        1_124_000_727_777_607_680_000.0,
    ];
    everywhere("fact", "factorial(x)", &["x"], &points, &right, 0.0);
}

/// Before: neither text compiled ("cast cannot be followed by a method call", "`<` is interpreted as a
/// start of generic arguments").  Oracle: `atan(ei(0.5))` = 0.42635765516720935, `ei(0.5)` = 0.454, `ei(0.1)` = -1.623.
#[test]
fn a_cast_is_wrapped() {
    let ctx = Context::new();
    let single = CodegenOptions {
        precision: Precision::F32,
        ..Default::default()
    };
    let code = |formula: &str, options: &CodegenOptions| {
        let e = ctx.parse(formula).unwrap();
        e.to_rust_fn_with_options("f", &["x"], options).unwrap()
    };
    let right = 0.426_357_655_167_209_35;
    let v = run("rustc", "cast1", &code("atan(Ei(x))", &single), &[&[0.5]]);
    assert!(v.is_none_or(|v| (v[0] - right).abs() < 1e-6));
    let v = run(
        "rustc",
        "cast2",
        &code("sign(Ei(x))", &single),
        &[&[0.5], &[0.1]],
    );
    assert!(v.is_none_or(|v| v == [1.0, -1.0]));
    let libm = CodegenOptions {
        math_backend: MathBackend::Libm,
        ..Default::default()
    };
    let text = code("sign(acos(x))", &libm);
    assert!(!text.contains("as f64 <"), "{text}");
}

/// A checked logarithm behind its condition is not computed before it.  Before: at x = -1 the program
/// stopped ("ln: argument -1 outside domain"), in C also the text was wrong:
/// `const double t0 = assert(x > 0.0), log(x);`.  Oracle: the formula, 0 for x ≤ 0.
#[test]
fn a_check_stays_behind_its_condition() {
    let ctx = Context::new();
    let e = ctx
        .parse("Piecewise(ln(x)^2 + ln(x) if x > 0, 0 if True)")
        .unwrap();
    let checked = CodegenOptions {
        checked_domain: true,
        ..Default::default()
    };
    let points: [&[f64]; 2] = [&[-1.0], &[1.0]];
    let rust = e.to_rust_fn_with_options("f", &["x"], &checked).unwrap();
    let c = e.to_c_fn_with_options("f", &["x"], &checked).unwrap();
    for v in [
        run("rustc", "check", &rust, &points),
        run("cc", "check", &c, &points),
    ] {
        assert!(v.is_none_or(|v| v == [0.0, 0.0]));
    }
    // A shared part without a condition is a temporary, also in C.
    let e = ctx.parse("ln(x)^2 + ln(x)").unwrap();
    let c = e.to_c_fn_with_options("f", &["x"], &checked).unwrap();
    assert!(
        c.contains("const double t0 = (assert(x > 0.0), log(x));"),
        "{c}"
    );
}

/// Names that the language does not take are an error, as for `QuantityFn`.  Before: text that does
/// not compile, without a word.  Oracle: the keywords of Rust 2024 and C11; `rustc`, `gcc`.
#[test]
fn names_that_the_language_does_not_take_are_errors() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for word in [
        "fn", "type", "self", "match", "x-y", "1x", "a b", "x₀", "_", "None",
    ] {
        let e = ctx.symbol(word) * &x;
        assert!(e.to_rust_fn("f", &[word, "x"]).is_err(), "{word}");
    }
    for word in [
        "double", "int", "NAN", "M_PI", "x-y", "1x", "a b", "x₀", "_",
    ] {
        let e = ctx.symbol(word) * &x;
        assert!(e.to_c_fn("f", &[word, "x"]).is_err(), "{word}");
    }
    for word in ["fn", "a b", "1x"] {
        assert!(x.sin().to_rust_fn(word, &["x"]).is_err(), "{word}");
    }
    for word in ["double", "exp", "sin", "a b"] {
        assert!(x.sin().to_c_fn(word, &["x"]).is_err(), "{word}");
    }
    assert!(x.sin().to_rust_fn("f", &["x", "x"]).is_err());
    assert!(x.sin().to_c_fn("f", &["x", "x"]).is_err());
    let matrix = Matrix::new(vec![vec![x.clone(), x.sin()]]).unwrap();
    assert!(matrix.to_rust_fn("fn", &["x"]).is_err());
    // An argument may have the name of a C function that the formula does not call.
    let sin = ctx.symbol("sin");
    assert!(sin.sin().to_c_fn("f", &["sin"]).is_err());
    assert!(sin.exp().to_c_fn("f", &["sin"]).is_ok());
    // Letters of other alphabets are letters; words of C++ are names in C.
    let e = ctx.symbol("λ") * &x;
    assert!(e.to_rust_fn("f", &["λ", "x"]).is_ok());
    let e = ctx.symbol("new") * &x;
    assert!(e.to_c_fn("f", &["new", "x"]).is_ok());
}

/// A deep formula is written in parts.  Before: `to_rust_fn` ended the program (stack overflow) from
/// 5,000 levels on in a thread of 2 MB, from 20,000 in one of 8 MB; C was one line that clang refuses
/// (256 parentheses).  Oracle: `compile`, for Rust bit for bit.
#[test]
fn a_deep_formula_is_written_in_parts() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let mut e = x.clone();
    for i in 0..6_000 {
        e = if i % 3 == 0 { (&e + 1).ln() } else { e.sin() };
        e = if i % 1000 == 0 { &e * &x } else { e };
    }
    let code = e.to_rust_fn("f", &["x"]).unwrap();
    assert!(code.lines().all(|line| line.len() < 2000));
    assert!(code.contains("ln_1p()") && !code.contains(").ln()"));
    let f = e.compile(&["x"]).unwrap();
    let v = run("rustc", "deep", &code, &[&[0.7]]);
    assert!(v.is_none_or(|v| v[0].to_bits() == f.call(&[0.7]).to_bits()));
    let c = e.to_c_fn("f", &["x"]).unwrap();
    assert!(c.lines().all(|line| line.len() < 2000));
    let v = run("cc", "deep", &c, &[&[0.7]]);
    assert!(v.is_none_or(|v| ulps(v[0], f.call(&[0.7])) < 64.0));
    let matrix = Matrix::new(vec![vec![e.clone(), e.cos()]]).unwrap();
    assert!(matrix.to_rust_fn("f", &["x"]).is_ok());
}

/// A call takes a step per degree.  Before: `legendre(2000000000, x)` compiled, and one call took 11 s.
/// Oracle: none, it is a refusal.
#[test]
fn a_degree_of_two_billions_is_refused() {
    let ctx = Context::new();
    for formula in ["legendre(2000000000, x)", "besselj(2000000000, x)"] {
        let e = ctx.parse(formula).unwrap();
        assert!(e.compile(&["x"]).is_err(), "{formula}");
        assert!(e.to_rust_fn("f", &["x"]).is_err(), "{formula}");
        assert!(e.to_c_fn("f", &["x"]).is_err(), "{formula}");
    }
    assert!(
        ctx.parse("legendre(60, x)")
            .unwrap()
            .compile(&["x"])
            .is_ok()
    );
}

/// Before, all back ends: 0 at (1.6e-12, 100000) and NaN at (-2, 100000) for x(x-1)…(x-n+1); NaN for K₁ and
/// Y₁ of a number below the normal ones; NaN for x!! at ∞.
/// Oracle: `ff(1.6e-12, 100000)` = -4.5e456556, `ff(-2, 100000)` = 2.8e456578, `besselk(1, 1e-310)` = 1e310,
/// `besselk(0, 1e-310)` = 713.91731034381257755, `bessely(0, 1e-310)` = -454.49387560035388851.
#[test]
fn the_last_corners_have_their_values() {
    let inf = f64::INFINITY;
    let points: [&[f64]; 2] = [&[1.6e-12, 1e5], &[-2.0, 1e5]];
    everywhere(
        "ff",
        "falling_factorial(x, n)",
        &["x", "n"],
        &points,
        &[-inf, inf],
        0.0,
    );
    everywhere("k1", "besselk(1, x)", &["x"], &[&[1e-310]], &[inf], 0.0);
    everywhere(
        "k0",
        "besselk(0, x)",
        &["x"],
        &[&[1e-310]],
        &[713.917_310_343_812_577_55],
        4.0,
    );
    everywhere(
        "y0",
        "bessely(0, x)",
        &["x"],
        &[&[1e-310]],
        &[-454.493_875_600_353_888_51],
        4.0,
    );
    everywhere("y1", "bessely(1, x)", &["x"], &[&[1e-310]], &[-inf], 0.0);
    assert_eq!(at("factorial2(x)", &["x"], &[inf]), inf);
}

/// 1/Γ is 0 at the poles of Γ, and `eval_f64` says so.  Now: NaN at -1 (0 at 0), all back ends.
/// Oracle: `rgamma(-1)` = 0.
#[test]
#[ignore = "row: B-C17-05, a pole inside a formula (1/Gamma(x) at -1)"]
fn one_over_gamma_at_a_pole_is_zero() {
    assert_eq!(at("1/Gamma(x)", &["x"], &[-1.0]), 0.0);
}

/// `x*z` is -0.0 at x = 0, z < 0, and `atan2(-0.0, -3)` is -π.  Before, all back ends: -2.808259320256459 for
/// the third formula (found by a random one), 2π too little.
/// Oracle: `atan2(0, -3)` = π; `atan2(0, -3) + 1/3` = 3.474925986923126571796.
#[test]
fn a_zero_that_the_formula_makes_has_no_sign() {
    let pi = [std::f64::consts::PI];
    everywhere(
        "zero1",
        "atan2(-y, x)",
        &["x", "y"],
        &[&[-3.0, 0.0]],
        &pi,
        0.0,
    );
    let formula = "atan2(sin(x)*z, z) + 0*sin(x)*z";
    everywhere("zero2", formula, &["x", "z"], &[&[0.0, -3.0]], &pi, 0.0);
    let right = [3.474_925_986_923_126_571_796];
    everywhere(
        "zero3",
        "atan2(x*z, z) + 1/3",
        &["x", "z"],
        &[&[0.0, -3.0]],
        &right,
        2.0,
    );
    // An argument is taken as it comes.
    let points: [&[f64]; 2] = [&[-0.0, -3.0], &[0.0, -3.0]];
    everywhere(
        "zero4",
        "atan2(y, x)",
        &["y", "x"],
        &points,
        &[-pi[0], pi[0]],
        0.0,
    );
}

/// Before, in C: 0 (the product of the denominators overflowed); `compile` 1e-40.  Oracle: 1e300/1e340.
#[test]
fn two_large_denominators() {
    let points: [&[f64]; 1] = [&[1e300, 1e170, 1e170]];
    everywhere("den", "x/(y*z)", &["x", "y", "z"], &points, &[1e-40], 4.0);
}

/// A quotient that is whole is whole.  Before, with the rounded reciprocal as a factor: `floor(x/49)` at 49
/// was 0 in all back ends, `floor(x/y)` at (49, 49) 0 in Rust, `floor((x + 1)/y)` at (48, 49) 0 in
/// `compile` and Rust, `floor(x/y^2)` at (49, 7) 0 in all; `sqrt(x/y - 1)` at (3, 3) NaN in Rust and C.
/// Oracle: the quotients of whole numbers.
#[test]
fn a_whole_quotient_is_whole() {
    let grid: Vec<Vec<f64>> = (1..=60)
        .flat_map(|y| [1, 2, 3, 7].map(|k| vec![f64::from(k * y), f64::from(y)]))
        .collect();
    let points: Vec<&[f64]> = grid.iter().map(Vec::as_slice).collect();
    let of = |f: fn(f64, f64) -> f64| -> Vec<f64> { grid.iter().map(|p| f(p[0], p[1])).collect() };
    let xy = ["x", "y"];
    let whole = of(|x, y| ((x as i64) / (y as i64)) as f64);
    everywhere("q1", "floor(x/y)", &xy, &points, &whole, 0.0);
    everywhere("q2", "ceiling(abs(x)/y)", &xy, &points, &whole, 0.0);
    everywhere(
        "q3",
        "sqrt(x/y - floor(x/y))",
        &xy,
        &points,
        &of(|_, _| 0.0),
        0.0,
    );
    let squares: Vec<Vec<f64>> = (1..=60)
        .map(|y| vec![f64::from(3 * y * y), f64::from(y)])
        .collect();
    let points: Vec<&[f64]> = squares.iter().map(Vec::as_slice).collect();
    everywhere("q4", "floor(x/y^2)", &xy, &points, &[3.0; 60], 0.0);
    // Numbers below the line.
    let grid: Vec<Vec<f64>> = (1..=60).map(|k| vec![f64::from(49 * k)]).collect();
    let points: Vec<&[f64]> = grid.iter().map(Vec::as_slice).collect();
    let count: Vec<f64> = (1..=60).map(f64::from).collect();
    everywhere("q5", "floor(x/49)", &["x"], &points, &count, 0.0);
    everywhere(
        "q6",
        "floor((x + 1)/49 + 48/49)",
        &["x"],
        &points,
        &of(|_, _| 1.0)[..60]
            .iter()
            .zip(&count)
            .map(|(a, b)| a + b)
            .collect::<Vec<_>>(),
        0.0,
    );
    everywhere("q7", "x - 49*floor(x/49)", &["x"], &points, &[0.0; 60], 0.0);
    // A number that stands alone is its `f64`: 0 where the argument is that.
    let grid: Vec<Vec<f64>> = (1..=60).map(|q| vec![2.0 / f64::from(3 * q)]).collect();
    let points: Vec<&[f64]> = grid.iter().map(Vec::as_slice).collect();
    for (q, point) in (1..=60).zip(&points) {
        let formula = format!("sqrt(2/{} - x)", 3 * q);
        assert_eq!(at(&formula, &["x"], point), 0.0, "{formula}");
    }
    let formula = "Piecewise(1 if x/49 >= 1, 0 if True) + sqrt(x/49 - 1) + sign(x/49 - 1)";
    everywhere("q8", formula, &["x"], &[&[49.0]], &[1.0], 0.0);
}

/// Now: ∞ and 0, without an error (`Precision::F32` has one since 0.65.0).  Oracle: 1e200, 1e-100.
#[test]
#[ignore = "row: B-C17-06, a constant beyond the range of f64"]
fn a_constant_that_no_f64_holds_is_an_error_or_right() {
    let ctx = Context::new();
    for (formula, x, right) in [("x*10^400", 1e-200, 1e200), ("x*10^(-400)", 1e300, 1e-100)] {
        let f = ctx.parse(formula).unwrap().compile(&["x"]);
        assert!(f.is_err() || f.is_ok_and(|f| ulps(f.call(&[x]), right) < 4.0));
    }
}

/// A comparison with a part that is not real is false, also where it has an answer.  Now: 2 in all back
/// ends; `eval_f64` gives 1.  Oracle: |ln(-1)| = π > 1.
#[test]
#[ignore = "row: B-C17-07, a condition on a part that is not real"]
fn a_condition_on_a_part_that_is_not_real() {
    let formula = "Piecewise(1 if abs(ln(x)) > 1, 2 if True)";
    let v = at(formula, &["x"], &[-1.0]);
    assert!(v == 1.0 || v.is_nan(), "{v}");
}

/// A symbol named like a constant prints in quotes (`'i'`) since 0.66.0; compiled and generated functions take
/// its bare name.  Oracle: `0.5^2 + 2*3*4 + cos(0.5)` = 25.127582561890373.
#[test]
fn an_argument_may_be_called_like_a_constant() {
    let ctx = Context::new();
    let symbols = ["i", "e", "pi"].map(|name| ctx.symbol(name));
    let [i, e, pi] = &symbols;
    let f = i.powi(2) + 2 * e * pi + i.cos();
    let text = f.to_string();
    assert!(
        ["'i'", "'e'", "'pi'"].iter().all(|n| text.contains(n)),
        "{text}"
    );
    let names = symbols
        .iter()
        .map(|s| s.as_symbol().unwrap().name())
        .collect::<Vec<_>>();
    let args = names.iter().map(String::as_str).collect::<Vec<_>>();
    assert_eq!(args, ["i", "e", "pi"]);
    let right = 25.127582561890373;
    everywhere(
        "constants",
        &text,
        &args,
        &[&[0.5, 3.0, 4.0]],
        &[right],
        4.0,
    );
    let python = [
        f.to_python_fn("f", &args),
        f.to_numpy_fn("f", &args),
        f.to_julia_fn("f", &args),
    ];
    for code in python {
        let code = code.unwrap();
        assert!(code.contains("f(i, e, pi)"), "{code}");
        assert!(!code.contains("'i'") && !code.contains("'pi'"), "{code}");
    }
}

/// The integral of `1/(a*x^2 + b*(1 - x^2))` over `[0, 1]` has three branches since 0.66.0, one of them at
/// `a = b` only: every back end and every printer takes it.  Oracle: mpmath 1.3, `quad` at 30 digits.
#[test]
fn an_integral_in_branches_is_compiled_and_printed() {
    let ctx = Context::new();
    for name in ["a", "b"] {
        ctx.symbol_with(name, &[Assumption::Positive]).unwrap();
    }
    let v = ctx
        .parse("1/(a*x^2 + b*(1 - x^2))")
        .unwrap()
        .try_integrate_definite(&ctx.symbol("x"), &ctx.zero(), &ctx.one())
        .unwrap();
    let points: [&[f64]; 3] = [&[3.0, 2.0], &[2.0, 3.0], &[2.0, 2.0]];
    let right = [0.435_209_875_683_551_6, 0.380_172_998_150_473_2, 0.5];
    let args = ["a", "b"];
    let f = v.compile(&args).unwrap();
    let compiled = points.iter().map(|p| f.call(p)).collect::<Vec<_>>();
    let rust = run(
        "rustc",
        "branches",
        &v.to_rust_fn("f", &args).unwrap(),
        &points,
    );
    let c = run("cc", "branches", &v.to_c_fn("f", &args).unwrap(), &points);
    for (name, values) in [("compile", Some(compiled)), ("Rust", rust), ("C", c)] {
        for (value, right) in values.iter().flatten().zip(right) {
            assert!(
                ulps(*value, right) <= 8.0,
                "{name}: {value:e}, right {right:e}"
            );
        }
    }
    assert_eq!(ctx.parse(&v.to_string()).unwrap(), v);
    assert!(v.to_latex().contains(r"\begin{cases}"));
    assert!(v.to_mathml().is_ok());
    assert!(v.to_tree().is_ok());
}
