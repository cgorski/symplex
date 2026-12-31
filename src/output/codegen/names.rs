//! The names of a generated function and of its arguments: what the language
//! would not take, or would take for something else, is an error here and not
//! in the compiler of the reader.

use crate::base::errors::SymplexError;

/// A letter or `_`, then letters, digits and `_`: a name in Rust and in C.
/// (`x₀` is none: its index is a number, no digit.)
pub(crate) fn is_word(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphabetic() || c.is_ascii_digit() || c == '_')
        && name != "_"
}

/// The keywords of Rust 2024, and those kept for later.
const RUST_WORDS: &str = "abstract as async await become box break const continue crate do dyn else \
    enum extern false final fn for gen if impl in let loop macro match mod move mut override priv \
    pub ref return self Self static struct super trait true try type typeof unsafe unsized use \
    virtual where while yield";

/// The keywords of C99 and C11, those that C23 adds, `asm`, and the macros of
/// `<math.h>` that would replace the name.
const C_WORDS: &str = "alignas alignof auto bool break case char const constexpr continue default do \
    double else enum extern false float for goto if inline int long nullptr register restrict \
    return short signed sizeof static static_assert struct switch thread_local true typedef typeof \
    typeof_unqual union unsigned void volatile while NAN INFINITY HUGE_VAL HUGE_VALF HUGE_VALL \
    NULL FP_NAN FP_INFINITE FP_ZERO \
    FP_NORMAL FP_SUBNORMAL MATH_ERRNO MATH_ERREXCEPT math_errhandling asm _Alignas _Alignof _Atomic \
    _Bool _Complex _Generic _Imaginary _Noreturn _Static_assert _Thread_local __func__ M_E M_LOG2E M_LOG10E M_LN2 M_LN10 M_PI M_PI_2 M_PI_4 M_1_PI M_2_PI M_2_SQRTPI M_SQRT2 M_SQRT1_2";

/// The functions of `<math.h>` in C99, each also with `f` and `l` at its end.
const C_MATH: &str = "acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc \
    exp exp2 expm1 fabs fdim floor fma fmax fmin fmod frexp hypot ilogb ldexp lgamma llrint \
    llround log log10 log1p log2 logb lrint lround modf nan nearbyint nextafter nexttoward pow \
    remainder remquo rint round scalbln scalbn sin sinh sqrt tan tanh tgamma trunc";

/// Its macros that look like functions, and the functions that a compiler
/// knows without a header.
const C_OTHER: &str = "abs fpclassify isfinite isgreater isgreaterequal isinf isless islessequal \
    islessgreater isnan isnormal isunordered labs llabs main signbit";

/// Is `name` a function that a C program has with `<math.h>`?  Its own
/// `double exp(double x)` would call itself.
fn is_c_function(name: &str) -> bool {
    let is_in = |all: &str, name: &str| all.split_whitespace().any(|word| word == name);
    let stem = name.strip_suffix(['f', 'l']).unwrap_or(name);
    is_in(C_MATH, name) || is_in(C_MATH, stem) || is_in(C_OTHER, name)
}

/// Is `name(` in the code, as a word?
fn calls(code: &str, name: &str) -> bool {
    code.match_indices(name).any(|(at, _)| {
        let before = code[..at].chars().next_back();
        code[at + name.len()..].starts_with('(')
            && !before.is_some_and(|c| c.is_alphanumeric() || c == '_')
    })
}

/// What every language asks: words, and no two arguments of one name.
fn check_words(
    operation: &'static str,
    language: &str,
    words: &str,
    name: &str,
    args: &[&str],
) -> Result<(), SymplexError> {
    let refuse = |reason: String| Err(SymplexError::invalid_argument(operation, reason));
    for (i, word) in args.iter().chain([&name]).enumerate() {
        if words.split_whitespace().any(|known| known == *word) {
            return refuse(format!(
                "`{word}` is a keyword of {language}: use another name"
            ));
        }
        if !is_word(word) {
            return refuse(format!(
                "`{word}` is no name in {language}: letters, digits and `_`"
            ));
        }
        if i < args.len() && args[..i].contains(word) {
            return refuse(format!("duplicate parameter name '{word}'"));
        }
    }
    Ok(())
}

/// Can a Rust function `name` have these arguments?
pub(crate) fn check_rust(
    operation: &'static str,
    name: &str,
    args: &[&str],
) -> Result<(), SymplexError> {
    check_words(operation, "Rust", RUST_WORDS, name, args)?;
    // `fn f(None: f64)` is a pattern, no name.
    let of_prelude = |arg: &&&str| ["Some", "None", "Ok", "Err"].contains(*arg);
    match args.iter().find(of_prelude) {
        None => Ok(()),
        Some(arg) => Err(SymplexError::invalid_argument(
            operation,
            format!("an argument cannot be called `{arg}` in Rust: use another name"),
        )),
    }
}

/// Can a C function `name` have these arguments?  (C++ keywords as `new` and
/// `class` are names in C.)
pub(crate) fn check_c(
    operation: &'static str,
    name: &str,
    args: &[&str],
) -> Result<(), SymplexError> {
    check_words(operation, "C", C_WORDS, name, args)?;
    let of_runtime = args
        .iter()
        .chain([&name])
        .find(|word| word.starts_with("symplex_"));
    if let Some(word) = of_runtime {
        return Err(SymplexError::invalid_argument(
            operation,
            format!("`{word}`: names in `symplex_` are those of the helpers in C: use another"),
        ));
    }
    if is_c_function(name) {
        return Err(SymplexError::invalid_argument(
            operation,
            format!("C has a function `{name}` already: use another name"),
        ));
    }
    Ok(())
}

/// `double f(double sin) { return sin(sin); }`: does the text call a C
/// function whose name an argument has?
pub(crate) fn check_c_calls(
    operation: &'static str,
    code: &[String],
    args: &[&str],
) -> Result<(), SymplexError> {
    let is_called = |arg: &&&str| is_c_function(arg) && code.iter().any(|line| calls(line, arg));
    match args.iter().find(is_called) {
        None => Ok(()),
        Some(arg) => Err(SymplexError::invalid_argument(
            operation,
            format!(
                "the formula calls the C function `{arg}`, and an argument has its name: use \
                 another"
            ),
        )),
    }
}
