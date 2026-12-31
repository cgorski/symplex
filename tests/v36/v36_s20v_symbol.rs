//! Tests of session 20, 0.62.0, lane V1: the type `Symbol`.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.  There the types `Symbol`,
//! `FunctionSymbol` and `UnknownFunction` did not exist: a variable was an
//! `Ex`, and `f.limit(&zero, &x)`, with its arguments swapped, compiled.  The
//! oracle of the tests below is the same thing built from the `Ex` the symbol
//! is, and for the two rules (S-1, S-2) the sources of the crate.  What user
//! code has to compile, and what must not, is `tests/ui_symbol/`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::ops;
use std::path::{Path, PathBuf};

use num_bigint::BigInt;
use num_rational::Ratio;
use symplex::expr_view::ExprView;
use symplex::prelude::*;
use symplex::quantities::{Quantity, Unit, Vector3, kind};
use symplex::solvers::ZeroForm;
use symplex::symbol::{FunctionSymbol, UnknownFunction};

fn symbols(ctx: &Context) -> (Symbol, Symbol) {
    (ctx.symbol_typed("x"), ctx.symbol_typed("y"))
}

// ═══════════════════════════════════════════════════════════════════════════
// The sources, for the two rules
// ═══════════════════════════════════════════════════════════════════════════

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// `(path relative to src/, text)` of every source file, with `/` in the path
/// and `\n` at the end of a line on every system.
fn sources() -> Vec<(String, String)> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();
    files
        .into_iter()
        .map(|p| {
            let rel = p.strip_prefix(&src).unwrap().to_string_lossy();
            let rel = rel.replace('\\', "/");
            let text = fs::read_to_string(&p).unwrap().replace("\r\n", "\n");
            (rel, text)
        })
        .collect()
}

/// Does `text` contain the type `name` as a whole word (`Ex` is not in
/// `ExprView`)?
fn names_type(text: &str, name: &str) -> bool {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    text.match_indices(name).any(|(i, _)| {
        !text[..i].chars().next_back().is_some_and(ident)
            && !text[i + name.len()..].chars().next().is_some_and(ident)
    })
}

/// The header of an `impl` line without paths, `impl<…>` parameters and the
/// opening brace: `impl<'a> std::iter::Sum<&'a Ex> for Ex {` is
/// `Sum<&Ex> for Ex`.
fn normalized_header(line: &str) -> Option<String> {
    let rest = line.trim().strip_prefix("impl")?;
    let rest = match rest.strip_prefix('<') {
        Some(generics) => {
            let mut depth = 1;
            let end = generics.char_indices().find_map(|(i, c)| {
                depth += match c {
                    '<' => 1,
                    '>' => -1,
                    _ => 0,
                };
                (depth == 0).then_some(i + 1)
            })?;
            &generics[end..]
        }
        None => rest.strip_prefix(' ')?,
    };
    let rest = rest.split('{').next()?.trim();
    let mut out = String::new();
    for word in rest
        .replace("&'a ", "&")
        .split_inclusive([' ', '<', '>', '&', ','])
    {
        // A path keeps its last segment.
        out.push_str(word.rsplit("::").next()?);
    }
    Some(
        out.replace("Expr<S>", "Ex")
            .replace("Expr<Numeric>", "Ex")
            .replace("ExprView<'_>", "ExprView"),
    )
}

#[test]
fn normalized_headers() {
    for (line, want) in [
        (
            "impl<'a> std::iter::Sum<&'a Ex> for Ex {",
            "Sum<&Ex> for Ex",
        ),
        ("impl<S: Sort> PartialEq for Expr<S> {", "PartialEq for Ex"),
        (
            "impl<S: crate::api::expr::Sort> PartialEq<&crate::api::expr::Expr<S>> for ExprView<'_> {",
            "PartialEq<&Ex> for ExprView",
        ),
        (
            "        impl<T: Scalar> ops::$trait<T> for &Ex {",
            "$trait<T> for &Ex",
        ),
        ("impl<D> ops::Mul<Qty<D>> for &Ex {", "Mul<Qty<D>> for &Ex"),
        ("impl ToEx for Ex {", "ToEx for Ex"),
    ] {
        assert_eq!(normalized_header(line).as_deref(), Some(want), "{line}");
    }
    assert_eq!(normalized_header("implicit(x)"), None);
}

/// The bodies of the blocks of `text` whose header line satisfies `header`.
/// The sources are formatted, so a block ends at the first closing brace
/// that is indented like its header.
fn blocks(text: &str, header: impl Fn(&str) -> bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        if line.trim_end().ends_with('{') && header(line) {
            let indent = &line[..line.len() - line.trim_start().len()];
            let end = format!("\n{indent}}}\n");
            let body = &text[start..];
            out.push(&body[..body.find(&end).unwrap_or(body.len())]);
        }
    }
    out
}

/// The names after `prefix` (`"pub fn "`) at the start of a line of `body`.
fn functions<'t>(body: &'t str, prefix: &'t str) -> impl Iterator<Item = &'t str> + 't {
    body.lines().filter_map(move |line| {
        let rest = line.trim_start().strip_prefix(prefix)?;
        rest.split(|c: char| !c.is_alphanumeric() && c != '_')
            .next()
    })
}

/// Every public inherent method (and associated function) of `Ex`, with the
/// line it starts on.
fn inherent_of_ex(sources: &[(String, String)]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (_, text) in sources {
        for body in blocks(text, |line| {
            line.starts_with("impl")
                && !line.contains(" for ")
                && normalized_header(line).as_deref() == Some("Ex")
        }) {
            for name in functions(body, "pub fn ") {
                let line = body
                    .lines()
                    .find(|l| {
                        l.trim_start()
                            .strip_prefix("pub fn ")
                            .and_then(|l| l.strip_prefix(name))
                            .is_some_and(|l| l.starts_with(['(', '<']))
                    })
                    .unwrap_or_default();
                out.insert(name.to_owned(), line.trim().to_owned());
            }
        }
    }
    out
}

// ═══════════════════════════════════════════════════════════════════════════
// Rule S-1: no method of `Symbol` hides a method of `Ex`
// ═══════════════════════════════════════════════════════════════════════════

/// The answer of [`Fallback`]: `Ex` has no method of its own of that name.
struct Absent;

/// The inherent methods of `Symbol` as trait methods of `Ex`.  An inherent
/// method wins over a trait method, so `ex.name()` is an `Absent` only while
/// `Ex` has no inherent `name`: the test below does not compile otherwise.
macro_rules! absent_on_ex {
    ($( $name:ident ),+ $(,)?) => {
        // `into_ex(&self)`: the receiver is not what is tested.
        #[allow(clippy::wrong_self_convention)]
        trait Fallback {
            $( fn $name(&self) -> Absent { Absent } )+
        }
        impl Fallback for Ex {}
        const INHERENT_OF_SYMBOL: &[&str] = &[$( stringify!($name) ),+];
        fn is_absent_on_ex(ctx: &Context) {
            // An owned place: a method that takes `self` by value is found too.
            $( { let ex: Ex = ctx.symbol("x"); let _: Absent = ex.$name(); } )+
        }
    };
}

absent_on_ex!(name, assumptions, as_ex, into_ex, is_wildcard);

/// Before: no `Symbol`.  Rule S-1 of the design: an inherent method of
/// `Symbol` has a name that `Ex` does not have, or `x.name()` would mean
/// something else for a symbol than for the expression it is.  Oracle: the
/// compiler (`absent_on_ex!`) and the sources, which say that the list in
/// this file is the complete list.
#[test]
fn inherent_methods_of_symbol_do_not_hide_methods_of_ex() {
    is_absent_on_ex(&Context::new());
    let sources = sources();
    let of_ex = inherent_of_ex(&sources);
    assert!(
        of_ex.len() > 300 && of_ex.contains_key("diff") && of_ex.contains_key("lt"),
        "the scan of the sources lost the methods of `Ex`: {} found",
        of_ex.len()
    );
    let (_, text) = sources
        .iter()
        .find(|(rel, _)| rel == "api/symbol.rs")
        .expect("src/api/symbol.rs");
    let of_symbol: BTreeSet<&str> = blocks(text, |l| l == "impl Symbol {\n")
        .into_iter()
        .flat_map(|body| functions(body, "pub fn "))
        .collect();
    assert_eq!(
        of_symbol,
        INHERENT_OF_SYMBOL.iter().copied().collect(),
        "the inherent methods of `Symbol` and the list `absent_on_ex!` in this file differ"
    );
    for name in &of_symbol {
        assert!(!of_ex.contains_key(*name), "`Ex::{name}` exists as well");
    }
}

/// Before: no `Symbol`.  Method lookup finds a trait method of `Symbol`
/// before it dereferences, so rule S-1 covers those as well: a `PartialOrd`
/// for `Symbol` would turn the relation `x.lt(&y)` into a `bool`.  Oracle:
/// the sources.  (`PartialEq::eq` and `ne` are fine: the relation is
/// `Ex::eq_expr`.)
#[test]
fn trait_methods_of_symbol_do_not_hide_methods_of_ex() {
    let sources = sources();
    let of_ex = inherent_of_ex(&sources);
    let mut seen = BTreeSet::new();
    for (rel, text) in &sources {
        for body in blocks(text, |line| {
            normalized_header(line).is_some_and(|h| {
                h.ends_with(" for Symbol") || h.ends_with(" for &Symbol") || h.ends_with(" for $l")
            })
        }) {
            let header = body.lines().next().and_then(normalized_header).unwrap();
            assert!(
                !header.contains("Ord"),
                "{rel}: `{header}`: a symbol has no order (`x.lt(&y)` is a relation)"
            );
            seen.insert(header.split([' ', '<']).next().unwrap().to_owned());
            for name in functions(body, "fn ") {
                // `fn $method`: the operators, whose names are listed below.
                assert!(
                    name.is_empty() || !of_ex.contains_key(name),
                    "{rel}: `{header}` has a method `{name}`, which hides `Ex::{name}`"
                );
            }
        }
    }
    for name in ["Deref", "Hash", "PartialEq", "ToEx", "Neg", "$trait"] {
        assert!(seen.contains(name), "the scan lost `{name}`: {seen:?}");
    }
    for name in [
        "add",
        "sub",
        "mul",
        "div",
        "eq",
        "ne",
        "clone",
        "clone_from",
        "to_string",
        "to_owned",
        "into",
        "try_into",
        "hash",
        "borrow",
        "type_id",
    ] {
        assert!(
            !of_ex.contains_key(name),
            "`Ex::{name}` is hidden on `Symbol`"
        );
    }
}

/// Before: no `Symbol`.  A method of `Ex` that takes `self` by value cannot
/// be called on a `Symbol` ("cannot move out of dereference"), so a new one
/// would break `x.method()` when `Context::symbol` returns a `Symbol`.
/// `assume` is the only one, and the 1.0 design removes it.  Oracle: the
/// sources.  An allowlist that only gets shorter.
#[test]
fn methods_of_ex_take_self_by_reference() {
    let by_value: Vec<String> = inherent_of_ex(&sources())
        .into_iter()
        .filter(|(_, line)| {
            line.split_once('(')
                .is_some_and(|(_, args)| args.starts_with("self") || args.starts_with("mut self"))
        })
        .map(|(name, _)| name)
        .collect();
    for name in &by_value {
        assert!(
            name == "assume",
            "`Ex::{name}` takes `self` by value: it cannot be called on a `Symbol`; take `&self`"
        );
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Rule S-2: every trait bound that an `Ex` satisfies, a `Symbol` satisfies
// ═══════════════════════════════════════════════════════════════════════════

/// One line per `impl` header of `src/` that gives `Ex` a trait or another
/// type a trait with `Ex` as its parameter, with the bounds a symbol has to
/// satisfy for it.  The macro states the bounds (it does not compile
/// otherwise) and keeps the headers for the comparison with the sources.
macro_rules! symbol_has {
    ($( $header:literal => $( $ty:ty : [$($bound:tt)+] ),+ ; )+) => {
        const COVERED: &[&str] = &[$( $header ),+];
        fn every_bound_holds() {
            $( $( {
                fn holds<T: $($bound)+>() {}
                holds::<$ty>();
            } )+ )+
        }
    };
}

type Q = Ratio<BigInt>;
type S = &'static Symbol;
type E = &'static Ex;

symbol_has! {
    // Common traits.
    "PartialEq for Ex" => Symbol: [PartialEq], Symbol: [PartialEq<Ex>], Ex: [PartialEq<Symbol>];
    "Eq for Ex" => Symbol: [Eq];
    "Hash for Ex" => Symbol: [std::hash::Hash];
    "Display for Ex" => Symbol: [std::fmt::Display];
    "Debug for Ex" => Symbol: [std::fmt::Debug];
    "PartialEq<Ex> for ExprView" => ExprView<'static>: [PartialEq<Symbol>];
    "PartialEq<&Ex> for ExprView" => ExprView<'static>: [PartialEq<S>];
    // Parameters that take an expression.
    "AsRef<Ex> for Ex" => Symbol: [AsRef<Ex>], S: [AsRef<Ex>];
    "ToEx for Ex" => Symbol: [ToEx];
    "ToEx for &Ex" => S: [ToEx];
    "ZeroForm for Ex" => Symbol: [ZeroForm], S: [ZeroForm];
    // Expression ⊕ expression (`$trait`: the four operators).
    "$trait<Ex> for Ex" =>
        Symbol: [ops::Add<Symbol, Output = Ex> + ops::Sub<Symbol, Output = Ex>],
        Symbol: [ops::Mul<Symbol, Output = Ex> + ops::Div<Symbol, Output = Ex>],
        Symbol: [ops::Add<Ex> + ops::Sub<Ex> + ops::Mul<Ex> + ops::Div<Ex>],
        Ex: [ops::Add<Symbol> + ops::Sub<Symbol> + ops::Mul<Symbol> + ops::Div<Symbol>];
    "$trait<&Ex> for Ex" =>
        Symbol: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>],
        Symbol: [ops::Add<E> + ops::Sub<E> + ops::Mul<E> + ops::Div<E>],
        Ex: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>];
    "$trait<Ex> for &Ex" =>
        S: [ops::Add<Symbol> + ops::Sub<Symbol> + ops::Mul<Symbol> + ops::Div<Symbol>],
        S: [ops::Add<Ex> + ops::Sub<Ex> + ops::Mul<Ex> + ops::Div<Ex>],
        E: [ops::Add<Symbol> + ops::Sub<Symbol> + ops::Mul<Symbol> + ops::Div<Symbol>];
    "$trait<&Ex> for &Ex" =>
        S: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>],
        S: [ops::Add<E> + ops::Sub<E> + ops::Mul<E> + ops::Div<E>],
        E: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>];
    "Neg for Ex" => Symbol: [ops::Neg<Output = Ex>];
    "Neg for &Ex" => S: [ops::Neg<Output = Ex>];
    // Expression ⊕ number: one impl for every `Scalar`, so three of them.
    "$trait<T> for Ex" =>
        Symbol: [ops::Add<i32> + ops::Sub<i32> + ops::Mul<i32> + ops::Div<i32>],
        Symbol: [ops::Add<f64> + ops::Sub<u64> + ops::Mul<BigInt> + ops::Div<Q>];
    "$trait<T> for &Ex" =>
        S: [ops::Add<i32> + ops::Sub<i32> + ops::Mul<i32> + ops::Div<i32>],
        S: [ops::Add<f64> + ops::Sub<u64> + ops::Mul<BigInt> + ops::Div<Q>];
    "$trait<Ex> for $t" =>
        i64: [ops::Add<Symbol> + ops::Sub<Symbol> + ops::Mul<Symbol> + ops::Div<Symbol>],
        f64: [ops::Add<Symbol> + ops::Sub<Symbol> + ops::Mul<Symbol> + ops::Div<Symbol>],
        BigInt: [ops::Add<Symbol> + ops::Sub<Symbol> + ops::Mul<Symbol> + ops::Div<Symbol>],
        Q: [ops::Add<Symbol> + ops::Sub<Symbol> + ops::Mul<Symbol> + ops::Div<Symbol>];
    "$trait<&Ex> for $t" =>
        i64: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>],
        f64: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>],
        BigInt: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>],
        Q: [ops::Add<S> + ops::Sub<S> + ops::Mul<S> + ops::Div<S>];
    // `e += x`.  (`x += 1` must not compile: `fail/compound_assign_on_symbol.rs`.)
    "AddAssign<Ex> for Ex" => Ex: [ops::AddAssign<Symbol>];
    "AddAssign<&Ex> for Ex" => Ex: [ops::AddAssign<S>];
    "SubAssign<Ex> for Ex" => Ex: [ops::SubAssign<Symbol>];
    "SubAssign<&Ex> for Ex" => Ex: [ops::SubAssign<S>];
    "MulAssign<Ex> for Ex" => Ex: [ops::MulAssign<Symbol>];
    "MulAssign<&Ex> for Ex" => Ex: [ops::MulAssign<S>];
    "DivAssign<Ex> for Ex" => Ex: [ops::DivAssign<Symbol>];
    "DivAssign<&Ex> for Ex" => Ex: [ops::DivAssign<S>];
    // Sums and products of a list.
    "Sum for Ex" => Ex: [std::iter::Sum<Symbol>];
    "Sum<&Ex> for Ex" => Ex: [std::iter::Sum<S>];
    "Product for Ex" => Ex: [std::iter::Product<Symbol>];
    "Product<&Ex> for Ex" => Ex: [std::iter::Product<S>];
    "Sum<Ex> for Option<Ex>" => Option<Ex>: [std::iter::Sum<Symbol>];
    "Sum<&Ex> for Option<Ex>" => Option<Ex>: [std::iter::Sum<S>];
    "Product<Ex> for Option<Ex>" => Option<Ex>: [std::iter::Product<Symbol>];
    "Product<&Ex> for Option<Ex>" => Option<Ex>: [std::iter::Product<S>];
    // A number times a unit: `x * METER`.
    "Mul<Unit<K>> for Ex" => Symbol: [ops::Mul<Unit<kind::Length>, Output = Quantity<kind::Length>>];
    "Mul<Unit<K>> for &Ex" => S: [ops::Mul<Unit<kind::Length>, Output = Quantity<kind::Length>>];
    "Mul<Unit<K>> for [Ex; 3]" => [Symbol; 3]: [ops::Mul<Unit<kind::Length>, Output = Vector3<Quantity<kind::Length>>>];
    // Scaling of a matrix and of a quaternion.
    "Mul<&Matrix> for &Ex" => S: [ops::Mul<&'static Matrix, Output = Matrix>];
    "Mul<Matrix> for &Ex" => S: [ops::Mul<Matrix>];
    "Mul<&Matrix> for Ex" => Symbol: [ops::Mul<&'static Matrix>];
    "Mul<Matrix> for Ex" => Symbol: [ops::Mul<Matrix>];
    "Mul<&Ex> for &Matrix" => &'static Matrix: [ops::Mul<S>];
    "Mul<Ex> for &Matrix" => &'static Matrix: [ops::Mul<Symbol>];
    "Mul<&Ex> for Matrix" => Matrix: [ops::Mul<S>];
    "Mul<Ex> for Matrix" => Matrix: [ops::Mul<Symbol>];
    "Div<&Ex> for &Matrix" => &'static Matrix: [ops::Div<S>];
    "Div<Ex> for &Matrix" => &'static Matrix: [ops::Div<Symbol>];
    "Div<&Ex> for Matrix" => Matrix: [ops::Div<S>];
    "Div<Ex> for Matrix" => Matrix: [ops::Div<Symbol>];
    "Mul<&Quaternion> for &Ex" => S: [ops::Mul<&'static Quaternion, Output = Quaternion>];
    "Mul<Quaternion> for &Ex" => S: [ops::Mul<Quaternion>];
    "Mul<&Quaternion> for Ex" => Symbol: [ops::Mul<&'static Quaternion>];
    "Mul<Quaternion> for Ex" => Symbol: [ops::Mul<Quaternion>];
    "Mul<&Ex> for &Quaternion" => &'static Quaternion: [ops::Mul<S>];
    "Mul<Ex> for &Quaternion" => &'static Quaternion: [ops::Mul<Symbol>];
    "Mul<&Ex> for Quaternion" => Quaternion: [ops::Mul<S>];
    "Mul<Ex> for Quaternion" => Quaternion: [ops::Mul<Symbol>];
    "Div<&Ex> for &Quaternion" => &'static Quaternion: [ops::Div<S>];
    "Div<Ex> for &Quaternion" => &'static Quaternion: [ops::Div<Symbol>];
    "Div<&Ex> for Quaternion" => Quaternion: [ops::Div<S>];
    "Div<Ex> for Quaternion" => Quaternion: [ops::Div<Symbol>];
}

/// The headers that have no twin for a symbol, each with its reason.
const WITHOUT_TWIN: &[(&str, &str)] = &[
    // `x += 1`: the sum is not a symbol.
    ("AddAssign<T> for Ex", "no compound assignment on a symbol"),
    ("SubAssign<T> for Ex", "no compound assignment on a symbol"),
    ("MulAssign<T> for Ex", "no compound assignment on a symbol"),
    ("DivAssign<T> for Ex", "no compound assignment on a symbol"),
    // A list of owned `Ex`: `x.clone().into()`, the known user-side change.
    ("TryFrom<Vec<Vec<Ex>>> for Matrix", "a list of owned `Ex`"),
    // The number of a `Quantity<K, Ex>` is the result of arithmetic, which is no symbol.
    ("Storage for Ex", "a storage of quantities holds results"),
    ("Arithmetic for Ex", "a storage of quantities holds results"),
    ("KeptExact for Ex", "a storage of quantities holds results"),
    (
        "Display for AnyQuantity<Ex>",
        "a storage of quantities holds results",
    ),
    // The impls for `Ex` itself, of which these are the twins.
    ("From<Symbol> for Ex", "the conversion out of `Symbol`"),
    ("From<&Symbol> for Ex", "the conversion out of `Symbol`"),
];

/// Before: no `Symbol`; the finished trial of the type had no `Sum` and
/// `Product` over symbols, so `xs.iter().sum::<Ex>()` over a list of symbols
/// did not compile.  Rule S-2: every trait bound that an `Ex` satisfies holds
/// for `Symbol` and `&Symbol`.  Oracle: the `impl` headers in `src/` that
/// name `Ex`; a new one fails here until `symbol.rs` has its twin and the
/// table above a line.
///
/// `src/units` is left out: the layer is replaced in block 21, and what it
/// lacks (`IntoEx`) is `tests/ui_symbol/pending/`.  A quantity is multiplied
/// by no raw expression, hence by no symbol (`fail/quantity_times_symbol.rs`).
#[test]
fn every_trait_bound_of_ex_holds_for_symbol() {
    every_bound_holds();
    let mut in_sources: BTreeMap<String, String> = BTreeMap::new();
    for (rel, text) in &sources() {
        if rel == "api/symbol.rs" || rel.starts_with("units") {
            continue;
        }
        // Up to the test module, whose impls are the tests' own.
        let code = text.split("\n#[cfg(test)]\nmod ").next().unwrap();
        for line in code.lines() {
            if !line.contains(" for ") {
                continue;
            }
            if let Some(header) = normalized_header(line)
                && names_type(&header, "Ex")
            {
                in_sources.entry(header).or_insert_with(|| rel.clone());
            }
        }
    }
    let known: BTreeSet<&str> = COVERED
        .iter()
        .copied()
        .chain(WITHOUT_TWIN.iter().map(|(h, _)| *h))
        .collect();
    let new: Vec<_> = in_sources
        .iter()
        .filter(|(h, _)| !known.contains(h.as_str()))
        .collect();
    assert!(
        new.is_empty(),
        "impls for `Ex` without a twin for `Symbol` (add it to src/api/symbol.rs and a line to \
         `symbol_has!`, or a reason to WITHOUT_TWIN): {new:#?}"
    );
    let gone: Vec<_> = known
        .iter()
        .filter(|h| !in_sources.contains_key(**h) && !h.contains("Symbol"))
        .collect();
    assert!(gone.is_empty(), "no longer in the sources: {gone:#?}");
    // `$t` in the table: the number types on the left of an operator are the
    // arguments of a macro, in both files.
    let left_types = |file: &str, call: &str| -> BTreeSet<String> {
        sources()
            .iter()
            .filter(|(rel, _)| rel == file)
            .flat_map(|(_, text)| text.lines())
            .filter_map(|line| line.strip_prefix(call)?.strip_suffix(");"))
            .flat_map(|args| args.split(','))
            .map(|t| t.trim().to_owned())
            .collect()
    };
    let of_ex = left_types("api/expr_ops.rs", "impl_scalar_lhs_ops!(");
    assert!(of_ex.contains("i64"), "the scan lost the types: {of_ex:?}");
    assert_eq!(
        left_types("api/symbol.rs", "impl_symbol_scalar_lhs!("),
        of_ex,
        "the number types on the left of an operator with a symbol and with an `Ex` differ"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Symbol: what the trial did not have
// ═══════════════════════════════════════════════════════════════════════════

/// Before: not in the trial (see above).  Oracle: the same sum over the `Ex`.
#[test]
fn sums_and_products_of_symbols() {
    let ctx = Context::new();
    let (x, y) = symbols(&ctx);
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let list = vec![x.clone(), y.clone(), x.clone()];
    let of_ex = [ex.clone(), ey.clone(), ex.clone()];
    let (sum, product) = (of_ex.iter().sum::<Ex>(), of_ex.iter().product::<Ex>());
    assert_eq!(list.iter().sum::<Ex>(), sum);
    assert_eq!(list.clone().into_iter().sum::<Ex>(), sum);
    assert_eq!(list.iter().product::<Ex>(), product);
    assert_eq!(list.clone().into_iter().product::<Ex>(), product);
    assert_eq!(list.iter().sum::<Option<Ex>>(), Some(sum.clone()));
    assert_eq!(list.clone().into_iter().sum::<Option<Ex>>(), Some(sum));
    assert_eq!(list.iter().product::<Option<Ex>>(), Some(product.clone()));
    assert_eq!(list.into_iter().product::<Option<Ex>>(), Some(product));
    assert_eq!(Vec::<Symbol>::new().iter().sum::<Option<Ex>>(), None);
    assert_eq!(Vec::<Symbol>::new().iter().product::<Option<Ex>>(), None);
}

/// Before: not in the trial.  Oracle: `Rule::wildcards`, what the rule
/// compiler takes for a wildcard of its left-hand side.
#[test]
fn is_wildcard_is_the_test_of_the_rule_compiler() {
    let ctx = Context::new();
    for name in [
        "a", "a_", "a__", "ab_", "a_b", "a_1", "_", "__", "_a", "_a_", "α_", "x1_",
    ] {
        let s = ctx.symbol_typed(name);
        let rule = Rule::new("r", &s.sin(), &ctx.int(0));
        assert_eq!(s.is_wildcard(), rule.wildcards() == [name], "{name}");
    }
    assert!(ctx.symbol_typed("a_").is_wildcard());
    assert!(ctx.symbol_typed("a__").is_wildcard());
    assert!(!ctx.symbol_typed("a").is_wildcard());
    assert!(!ctx.symbol_typed("_").is_wildcard());
}

/// Before: the trial printed the whole expression into the error of
/// `Symbol::try_from`.  An expression whose parts are shared prints each of
/// them every time: 60 steps `e → sin(e) + cos(e)` are 181 nodes and more
/// than 2⁶⁰ characters, so the call did not return.  The text is cut after
/// 120 characters now.  Oracle: the printed form of a short expression, and
/// the bound.
#[test]
fn the_error_of_try_from_is_short() {
    let ctx = Context::new();
    let (x, _) = symbols(&ctx);
    let short = Symbol::try_from(&x + 1).unwrap_err().to_string();
    assert!(
        short.contains("the expression `x + 1` is not a symbol"),
        "{short}"
    );
    let mut e = Ex::from(&x);
    for _ in 0..60 {
        e = e.sin() + e.cos();
    }
    crate::perf_assert::assert_fast!(std::time::Duration::from_secs(5), {
        let long = Symbol::try_from(&e).unwrap_err().to_string();
        assert!(long.contains("…` is not a symbol"), "{long}");
        assert!(long.chars().count() < 250, "{long}");
        assert!(Symbol::try_from(e.clone()).is_err());
        assert!(e.as_symbol().is_none());
    });
}

/// Before: `Ex` had no such test; one matched on the printed form or used
/// `free_symbols`.  Oracle: the kind of each expression by construction.
#[test]
fn as_symbol_and_is_symbol_look_at_the_node() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let positive = ctx.symbol_with("p", &[Assumption::Positive]).unwrap();
    for e in [&x, &positive, &ctx.symbol("pi"), &ctx.symbol("a_")] {
        assert!(e.is_symbol(), "{e}");
        let s = e.as_symbol().unwrap();
        assert_eq!(s.as_ex(), e);
        assert_eq!(s.name(), e.to_string());
        assert_eq!(Symbol::try_from(e).unwrap(), s);
    }
    assert_eq!(
        positive.as_symbol().unwrap().assumptions(),
        ctx.symbol_typed("p").assumptions()
    );
    let f = ctx.apply("f", &[&x]).unwrap();
    for e in [
        ctx.int(2),
        ctx.pi(),
        ctx.i_unit(),
        ctx.infinity(),
        &x * 2,
        x.sin(),
        x.powi(2),
        f,
    ] {
        assert!(!e.is_symbol(), "{e}");
        assert!(e.as_symbol().is_none(), "{e}");
        assert!(Symbol::try_from(&e).is_err(), "{e}");
    }
    // What becomes a symbol by evaluation is one.
    assert!((&x * 2 / 2).is_symbol());
}

/// Before: in an owned position (the argument of a function, a side of a
/// relation or of `eq!`, a cell of `matrix!`) the macros wrote
/// `let v: Ex = (&x).clone()`, so the variable had to be an `Ex` or a `&Ex`:
/// a `Symbol` or an `Arc<Ex>` was the error "expected `Expr`, found
/// `Symbol`" inside the macro.  Now anything that dereferences to an `Ex` is
/// one.  Oracle: the same macro over the `Ex`.
#[test]
fn the_macros_take_what_dereferences_to_an_expression() {
    let ctx = Context::new();
    let e = ctx.symbol("x");
    macro_rules! built_from {
        ($x:expr) => {{
            let x = $x;
            (
                expr!(ctx, sin(x) + x ^ 2),
                expr!(ctx, x > 0),
                eq!(ctx, x = x ^ 2),
                matrix![ctx, [x, 1], [0, x]],
            )
        }};
    }
    let want = built_from!(e.clone());
    let symbol = ctx.symbol_typed("x");
    assert_eq!(built_from!(&e), want);
    assert_eq!(built_from!(symbol.clone()), want);
    assert_eq!(built_from!(&symbol), want);
    assert_eq!(built_from!(std::sync::Arc::new(e.clone())), want);
}

// ═══════════════════════════════════════════════════════════════════════════
// FunctionSymbol, UnknownFunction
// ═══════════════════════════════════════════════════════════════════════════

/// Before: an undefined function had no type; `Context::apply` took its name
/// as text at every call.  Oracle: `Context::apply`, node for node, for
/// every kind of argument list.
#[test]
fn a_function_symbol_builds_what_context_apply_builds() {
    let ctx = Context::new();
    let (x, y) = symbols(&ctx);
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    for name in ["f", "g_1", "H", "Phi", "x", "φ"] {
        let f = ctx.function(name).unwrap();
        assert_eq!(f.name(), name);
        assert_eq!(f.to_string(), name);
        assert_eq!(format!("{f:?}"), format!("FunctionSymbol({name})"));
        let one = ctx.apply(name, &[&ex]).unwrap();
        assert_eq!(f.apply(&[&x]), one);
        assert_eq!(f.apply(std::slice::from_ref(&x)), one);
        assert_eq!(f.apply(&[&ex]), one);
        assert_eq!(f.apply(std::slice::from_ref(&ex)), one);
        let two = ctx.apply(name, &[&ex * &ey, ey.sin()]).unwrap();
        assert_eq!(f.apply(&[&x * &y, y.sin()]), two);
        assert_eq!(
            f.apply(&[] as &[Ex]),
            ctx.apply(name, &[] as &[Ex]).unwrap()
        );
        assert_eq!(f.apply(&[&x]).to_string(), format!("{name}(x)"));
        assert_eq!(f.apply(&[&x]).diff(&x), one.diff(&ex));
    }
}

/// Before: `ctx.apply("sin", …)` builds the sine and `apply("", …)` is an
/// error, so a name had to be checked at every call.  `Context::function`
/// checks it once.  Oracle: `Context::apply` with nine arguments, a number
/// that no built-in function takes but `max` and `min` (which give `x` for
/// nine times `x`): an undefined function takes them and stays a call.
#[test]
fn context_function_refuses_what_is_not_an_undefined_function() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let nine = vec![x.clone(); 9];
    for name in [
        "",
        "sin",
        "Sin",
        "SIN",
        "ln",
        "log",
        "exp",
        "sqrt",
        "abs",
        "gamma",
        "besselj",
        "Shi",
        "zeta",
        "bell",
        "atan2",
        "binomial",
        "Max",
        "min",
        "Heaviside",
        "DiracDelta",
        "Integral",
        "Derivative",
        "Sum",
        "Limit",
        "cot",
        "C",
        "polylog",
        "floor",
        "__ei_asym",
    ] {
        let err = ctx.function(name).unwrap_err();
        assert!(
            matches!(&err, SymplexError::InvalidArgument { .. }),
            "{name}: {err}"
        );
        assert!(err.to_string().contains("Context::function"), "{err}");
        if let Ok(e) = ctx.apply(name, &nine) {
            assert_eq!(e, x, "`apply` takes `{name}` for an undefined function");
        }
    }
    // Names that only look special: the constants and a prefix of a function.
    for name in ["f", "pi", "E", "I", "oo", "h", "sinus", "F1", "y'"] {
        let call = ctx.apply(name, &nine).unwrap();
        assert_eq!(ctx.function(name).unwrap().apply(&nine), call, "{name}");
        assert_ne!(call, x, "{name}");
    }
}

/// Before: no type.  Oracle: the definition (one function per name and
/// context); a clone and a second request are the same function.
#[allow(clippy::mutable_key_type)]
#[test]
fn function_symbols_are_equal_by_name_and_context() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FunctionSymbol>();
    assert_send_sync::<UnknownFunction>();
    assert_send_sync::<Symbol>();
    let (ctx, other) = (Context::new(), Context::new());
    let f = ctx.function("f").unwrap();
    assert_eq!(f, ctx.function("f").unwrap());
    assert_eq!(f, f.clone());
    assert_ne!(f, ctx.function("F").unwrap());
    assert_ne!(f, ctx.function("g").unwrap());
    assert_ne!(f, other.function("f").unwrap());
    let set: std::collections::HashSet<FunctionSymbol> = [
        f.clone(),
        ctx.function("f").unwrap(),
        ctx.function("g").unwrap(),
        other.function("f").unwrap(),
    ]
    .into_iter()
    .collect();
    assert_eq!(set.len(), 3);
    // The symbol `f` and the function `f` share a name and nothing else.
    let sym = ctx.symbol_typed("f");
    assert_eq!(f.apply(&[&sym]).to_string(), "f(f)");
    assert_eq!(f.apply(&[&sym]).free_symbols(), vec![Ex::from(sym)]);
}

/// Before: no type.  An argument of another context is the crate-wide logic
/// error, as in every operator.  Oracle: the message of the guard.
#[test]
#[should_panic(expected = "different contexts")]
fn a_function_symbol_keeps_the_cross_context_guard() {
    let f = Context::new().function("f").unwrap();
    let _ = f.apply(&[Context::new().symbol("x")]);
}

/// Before: the unknown of `solve_ode` was any `Ex`.  A symbol converts into
/// an `UnknownFunction`, by value and by reference; an expression does not
/// (`tests/ui_symbol/fail/ex_where_unknown_function.rs`).  Oracle: the
/// signature the solvers will have.
#[test]
fn a_symbol_is_an_unknown_function() {
    fn shown(unknown: impl Into<UnknownFunction>) -> String {
        format!("{:?}", unknown.into())
    }
    let ctx = Context::new();
    let (_, y) = symbols(&ctx);
    assert_eq!(shown(&y), "UnknownFunction(y)");
    assert_eq!(shown(y.clone()), "UnknownFunction(y)");
    let u = UnknownFunction::from(&y);
    assert_eq!(shown(u.clone()), "UnknownFunction(y)");
}
