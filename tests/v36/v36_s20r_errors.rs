//! Tests of session 20, 0.62.0, lane E1: one way to build an error.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use quote::ToTokens;
use symplex::BudgetKind;
use symplex::errors::{Degeneracy, ErrorClass, ErrorKind, LimitKind, SymplexError};
use symplex::matrix::Matrix;
use symplex::prelude::*;
use syn::visit::Visit;

/// Every kind with its class and its stable name.  Oracle: the table of
/// `API_1.0.md` §2.3.
const KINDS: [(ErrorKind, ErrorClass, &str); 24] = {
    use ErrorClass::{Input, Internal, Limit, Proved, Unknown};
    use ErrorKind as K;
    [
        (K::Divergent, Proved, "divergent"),
        (K::Infinite, Proved, "infinite"),
        (K::NoSolution, Proved, "no_solution"),
        (K::InfiniteSolutions, Proved, "infinite_solutions"),
        (K::Singular, Proved, "singular"),
        (K::NotDiagonalizable, Proved, "not_diagonalizable"),
        (K::DoesNotExist, Proved, "does_not_exist"),
        (K::DegenerateData, Proved, "degenerate_data"),
        (K::NonElementary, Proved, "non_elementary"),
        (K::Undetermined, Unknown, "undetermined"),
        (K::Unsupported, Unknown, "unsupported"),
        (K::NotConverged, Unknown, "not_converged"),
        (K::SizeLimit, Limit, "size_limit"),
        (K::PrecisionExhausted, Limit, "precision_exhausted"),
        (K::Underflow, Limit, "underflow"),
        (K::Overflow, Limit, "overflow"),
        (K::BudgetExhausted, Limit, "budget_exhausted"),
        (K::DeadlineExceeded, Limit, "deadline_exceeded"),
        (K::Cancelled, Limit, "cancelled"),
        (K::InvalidArgument, Input, "invalid_argument"),
        (K::FreeSymbol, Input, "free_symbol"),
        (K::Syntax, Input, "syntax"),
        (
            K::ContradictoryAssumptions,
            Input,
            "contradictory_assumptions",
        ),
        (K::Internal, Internal, "internal"),
    ]
};

/// One error of each of the fifteen variants of 0.61.0, the kind it has now,
/// the text 0.61.0 printed for it, and the text once `outer` reports it.
fn variants() -> Vec<(SymplexError, ErrorKind, &'static str, &'static str)> {
    let operation = "op";
    let reason = || "why".to_string();
    vec![
        (
            SymplexError::ContradictoryAssumptions {
                symbol: "x".into(),
                a: "real".into(),
                b: "imaginary".into(),
            },
            ErrorKind::ContradictoryAssumptions,
            "contradictory assumptions for 'x': cannot be both real and imaginary",
            "contradictory assumptions for 'x': cannot be both real and imaginary",
        ),
        (
            SymplexError::PrecisionExhausted {
                requested: 30,
                achieved: 12,
            },
            ErrorKind::PrecisionExhausted,
            "precision exhausted: requested 30 digits, achieved 12",
            "precision exhausted: requested 30 digits, achieved 12",
        ),
        (
            SymplexError::FreeSymbol { name: "x".into() },
            ErrorKind::FreeSymbol,
            "expression contains free symbol 'x'",
            "expression contains free symbol 'x'",
        ),
        (
            SymplexError::Unevaluable { reason: reason() },
            ErrorKind::Undetermined,
            "cannot evaluate: why",
            "cannot evaluate: why",
        ),
        (
            SymplexError::Infinite { reason: reason() },
            ErrorKind::Infinite,
            "cannot evaluate: why",
            "cannot evaluate: why",
        ),
        (
            SymplexError::ComputationFailed {
                operation,
                reason: reason(),
            },
            ErrorKind::Undetermined,
            "op could not be computed: why",
            "outer could not be computed: why",
        ),
        (
            SymplexError::NotImplemented(reason()),
            ErrorKind::Unsupported,
            "not implemented: why",
            "not implemented: why",
        ),
        (
            SymplexError::Divergent {
                operation,
                reason: reason(),
            },
            ErrorKind::Divergent,
            "op diverges: why",
            "outer diverges: why",
        ),
        (
            SymplexError::NoSolution {
                operation,
                reason: reason(),
            },
            ErrorKind::NoSolution,
            "op: no solution (why)",
            "outer: no solution (why)",
        ),
        (
            SymplexError::InfiniteSolutions {
                operation,
                reason: reason(),
            },
            ErrorKind::InfiniteSolutions,
            "op: infinitely many solutions (why)",
            "outer: infinitely many solutions (why)",
        ),
        (
            SymplexError::InvalidArgument {
                operation,
                reason: reason(),
            },
            ErrorKind::InvalidArgument,
            "op: invalid argument: why",
            "outer: invalid argument: why",
        ),
        (
            SymplexError::BudgetExhausted {
                operation,
                kind: BudgetKind::Work,
            },
            ErrorKind::BudgetExhausted,
            "op could not be computed: the work allowed by the caller's budget was spent",
            "outer could not be computed: the work allowed by the caller's budget was spent",
        ),
        (
            SymplexError::ExpressionSwell {
                operation,
                nodes: 7,
            },
            ErrorKind::BudgetExhausted,
            "op could not be computed: expression swell: intermediate result exceeds the budget \
             of 7 expression nodes; simplify the input or substitute numeric values first",
            "outer could not be computed: expression swell: intermediate result exceeds the budget \
             of 7 expression nodes; simplify the input or substitute numeric values first",
        ),
        (
            SymplexError::NotDiagonalizable {
                operation,
                reason: reason(),
            },
            ErrorKind::NotDiagonalizable,
            "op could not be computed: matrix is not diagonalizable: why",
            "outer could not be computed: matrix is not diagonalizable: why",
        ),
        (
            SymplexError::DegenerateData {
                operation,
                kind: Degeneracy::Separation,
                reason: reason(),
            },
            ErrorKind::DegenerateData,
            "op: degenerate data (separation): why",
            "outer: degenerate data (separation): why",
        ),
    ]
}

/// The data an error gives through its accessors, for comparing two errors.
fn data(e: &SymplexError) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        e.kind(),
        e.limit(),
        e.degeneracy(),
        e.budget(),
        e.symbol(),
        e.digits_requested(),
        e.digits_achieved(),
        e.position()
    )
}

/// Before: no `kind()`; a caller matched fifteen variants.  Oracle for the
/// kinds: the table of review C §3.2 (`scripts/codemod/tables/error_kinds.tsv`);
/// for the texts: the fourteen `#[error(..)]` templates of 0.61.0.
#[test]
fn every_variant_has_its_kind_and_prints_what_it_printed() {
    let all = variants();
    assert_eq!(all.len(), 15);
    for (e, kind, text, _) in &all {
        assert_eq!(e.kind(), *kind, "{e:?}");
        assert_eq!(e.class(), kind.class(), "{e:?}");
        assert_eq!(e.to_string(), *text, "{e:?}");
        assert!(e.source().is_none(), "{e:?}");
    }
}

/// Before: the names did not exist.  Oracle: the table `KINDS`.
#[test]
fn kinds_have_a_class_and_a_name_that_parses_back() {
    for (kind, class, name) in KINDS {
        assert_eq!(kind.class(), class, "{kind:?}");
        assert_eq!(kind.as_str(), name);
        assert_eq!(kind.to_string(), name.replace('_', " "));
        assert_eq!(name.parse::<ErrorKind>().unwrap(), kind);
    }
    for bad in ["", "SizeLimit", "size limit", "size_limit ", "quantity"] {
        let e = bad.parse::<ErrorKind>().unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidArgument, "{bad:?}");
    }
}

/// `new` gives every kind; `is_proved` and `is_refusal` follow the class.
/// Before: an error of a kind without a variant could not be made.  Oracle:
/// the table `KINDS`.
#[test]
fn new_builds_every_kind() {
    for (kind, class, name) in KINDS {
        let e = SymplexError::new(kind, "op", "why");
        assert_eq!(e.kind(), kind, "{name}");
        assert_eq!(e.class(), class, "{name}");
        assert_eq!(e.is_proved(), class == ErrorClass::Proved, "{name}");
        assert_eq!(
            e.is_refusal(),
            class == ErrorClass::Unknown || class == ErrorClass::Limit,
            "{name}"
        );
        let text = e.to_string();
        assert!(text.contains("op") && text.contains("why"), "{text}");
        // The same kind once it is wrapped.
        let wrapped = e.in_operation("outer");
        assert_eq!(wrapped.kind(), kind, "{name}");
        assert_eq!(wrapped.source().unwrap().to_string(), text);
    }
    // A kind that has a variant is that variant: code that still matches
    // variants sees it.
    let e = SymplexError::new(ErrorKind::Divergent, "op", "why");
    assert!(matches!(
        e,
        SymplexError::Divergent {
            operation: "op",
            ..
        }
    ));
    let e = SymplexError::new(ErrorKind::Undetermined, "op", "why");
    assert!(matches!(e, SymplexError::ComputationFailed { .. }));
    let e = SymplexError::new(ErrorKind::Infinite, "op", "why");
    assert!(matches!(e, SymplexError::Infinite { .. }));
}

/// Before: a user's code wrote the variant with its fields.  Oracle: the
/// literal, compared through `Debug`, which prints every field.
#[test]
fn public_constructors_build_the_variant_they_name() {
    let same = |built: SymplexError, literal: SymplexError| {
        assert_eq!(format!("{built:?}"), format!("{literal:?}"));
        assert_eq!(built.to_string(), literal.to_string());
    };
    let (operation, reason) = ("op", "why".to_string());
    same(
        SymplexError::invalid_argument("op", "why"),
        SymplexError::InvalidArgument {
            operation,
            reason: reason.clone(),
        },
    );
    same(
        SymplexError::undetermined("op", "why"),
        SymplexError::ComputationFailed {
            operation,
            reason: reason.clone(),
        },
    );
    same(
        SymplexError::unsupported("why"),
        SymplexError::NotImplemented(reason.clone()),
    );
    same(
        SymplexError::degenerate("op", Degeneracy::NoEvents, "why"),
        SymplexError::DegenerateData {
            operation,
            kind: Degeneracy::NoEvents,
            reason,
        },
    );
    same(
        SymplexError::free_symbol("x"),
        SymplexError::FreeSymbol { name: "x".into() },
    );
}

/// Each accessor answers for its kind and for no other.  Before: only
/// `degeneracy()` existed.  Oracle: the fields the errors were made with.
#[test]
fn accessors_give_the_data_of_their_kind() {
    for (e, ..) in variants() {
        let k = e.kind();
        assert_eq!(e.limit(), None, "{e:?}");
        assert_eq!(e.position(), None, "{e:?}");
        assert_eq!(
            e.degeneracy(),
            (k == ErrorKind::DegenerateData).then_some(Degeneracy::Separation)
        );
        // `ExpressionSwell` is of kind `BudgetExhausted` and has no `BudgetKind`.
        let work = matches!(e, SymplexError::BudgetExhausted { .. });
        assert_eq!(e.budget(), work.then_some(BudgetKind::Work), "{e:?}");
        let named = matches!(
            k,
            ErrorKind::FreeSymbol | ErrorKind::ContradictoryAssumptions
        );
        assert_eq!(e.symbol(), named.then_some("x"), "{e:?}");
        let digits = k == ErrorKind::PrecisionExhausted;
        assert_eq!(e.digits_requested(), digits.then_some(30), "{e:?}");
        assert_eq!(e.digits_achieved(), digits.then_some(12), "{e:?}");
    }
    let e = SymplexError::size_limit("f", LimitKind::SequenceIndex, 1_000, Some(4_096));
    assert_eq!(e.kind(), ErrorKind::SizeLimit);
    assert!(e.is_refusal() && !e.is_proved());
    assert_eq!(
        e.to_string(),
        "f: size limit exceeded: sequence index 4096, the maximum is 1000"
    );
    let limit = e.limit().unwrap();
    assert_eq!(limit.kind(), LimitKind::SequenceIndex);
    assert_eq!((limit.max(), limit.requested()), (1_000, Some(4_096)));
    let e = SymplexError::size_limit("f", LimitKind::Digits, 10, None).in_operation("g");
    assert_eq!(e.limit().unwrap().requested(), None);
    assert_eq!(
        e.to_string(),
        "g: size limit exceeded: digits above the maximum of 10"
    );
}

/// `in_operation` keeps the kind and the data and has the original as its
/// source; `with_source` changes the source only.  Before: `source()` was
/// `None` for every error.  Oracle: the original error.
#[test]
fn wrapping_keeps_kind_and_data() {
    for (e, kind, text, outer) in variants() {
        let before = data(&e);
        let w = e.clone().in_operation("outer");
        assert_eq!(w.kind(), kind);
        assert_eq!(data(&w), before);
        assert_eq!(w.to_string(), outer);
        assert_eq!(w.source().unwrap().to_string(), text);

        // Twice: the chain has every step.
        let ww = w.in_operation("outermost");
        assert_eq!(data(&ww), before);
        let first = ww.source().unwrap();
        assert_eq!(first.to_string(), outer);
        assert_eq!(first.source().unwrap().to_string(), text);

        let cause = "x1".parse::<i32>().unwrap_err();
        let s = e.with_source(cause.clone());
        assert_eq!(data(&s), before);
        assert_eq!(s.to_string(), text);
        assert_eq!(s.source().unwrap().to_string(), cause.to_string());
        assert_eq!(s.clone().source().unwrap().to_string(), cause.to_string());
    }
}

/// Before: `Result<Ex, SymplexError>` was 72 bytes.  The new variant is one
/// pointer, so it still is.  Oracle: `size_of` on 0.61.0 (64-bit).
#[test]
#[cfg(target_pointer_width = "64")]
fn the_error_did_not_grow() {
    assert_eq!(size_of::<SymplexError>(), 72);
    assert_eq!(size_of::<Result<Ex, SymplexError>>(), 72);
}

/// `SymplexError` can cross threads and `catch_unwind`, as before: the cause
/// it may carry, a trait object, must not take that away.  Oracle: the line
/// `impls symplex::errors::SymplexError` of `api/public.txt` of 0.61.0.
#[test]
fn the_error_kept_its_auto_traits() {
    use std::panic::{RefUnwindSafe, UnwindSafe};
    fn check<T: Send + Sync + Unpin + UnwindSafe + RefUnwindSafe + 'static>() {}
    check::<SymplexError>();
    let e = SymplexError::unsupported("f").in_operation("g");
    let kind = std::panic::catch_unwind(|| e.kind()).unwrap();
    assert_eq!(kind, ErrorKind::Unsupported);
}

/// Before: only `std`'s `Result<T, SymplexError>` could be written.  The
/// alias is the same type, with a second parameter for another error.
#[test]
fn the_result_alias_is_std_result() {
    fn half(e: &Ex) -> symplex::Result<f64> {
        (e / 2).eval_f64()
    }
    fn number(s: &str) -> symplex::Result<i32, std::num::ParseIntError> {
        s.parse()
    }
    fn threads<T: Send + Sync + 'static>(t: T) -> T {
        t
    }
    let ctx = Context::new();
    let r: std::result::Result<f64, SymplexError> = half(&ctx.int(3));
    assert_eq!(r.unwrap(), 1.5);
    assert_eq!(number("7"), Ok(7));
    assert_eq!(
        threads(half(&ctx.symbol("x")).unwrap_err()).kind(),
        ErrorKind::FreeSymbol
    );
}

/// The kinds of errors that the library itself returns.  Before: read by
/// variant.  Oracle: mathematics (the first five are theorems), and the
/// documented refusals.
#[test]
fn errors_of_the_library_have_the_expected_kind() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let (zero, one) = (ctx.int(0), ctx.int(1));

    let e = (1 / &x)
        .try_integrate_definite(&x, &zero, &one)
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Divergent, "{e}");
    assert!(e.is_proved());

    let e = ctx.infinity().eval_f64().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Infinite, "{e}");

    let jordan = Matrix::from_i64(&ctx, &[&[1, 1], &[0, 1]]).unwrap();
    let e = jordan.diagonalize().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::NotDiagonalizable, "{e}");

    let e = (&zero * &x).solve(&x).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InfiniteSolutions, "{e}");

    let e = x.eval_f64().unwrap_err();
    assert_eq!((e.kind(), e.symbol()), (ErrorKind::FreeSymbol, Some("x")));

    let e = Matrix::from_i64(&ctx, &[&[1, 2, 3]])
        .unwrap()
        .det()
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidArgument, "{e}");
    assert_eq!(e.class(), ErrorClass::Input);
}

// ── the ratchet ─────────────────────────────────────────────────────────────

/// Literals of `SymplexError` in one file: places that build the enum by
/// writing a variant instead of calling a constructor.
#[derive(Default)]
struct Literals {
    found: Vec<String>,
}

/// `[..]::SymplexError::Variant`, by its last two segments.
fn names_a_variant(p: &syn::Path) -> bool {
    let mut last = p.segments.iter().rev();
    let variant = last.next().is_some_and(|s| {
        s.ident
            .to_string()
            .starts_with(|c: char| c.is_ascii_uppercase())
    });
    variant && last.next().is_some_and(|s| s.ident == "SymplexError")
}

/// Reads the rest of `input`; `_like` names the token stream's type.
fn skip_rest<T: syn::parse::Parse>(input: syn::parse::ParseStream, _like: &T) -> syn::Result<()> {
    input.parse::<T>().map(drop)
}

impl<'ast> Visit<'ast> for Literals {
    fn visit_expr_struct(&mut self, e: &'ast syn::ExprStruct) {
        // `V { .. }` in expression position is a pattern of an assignment.
        if names_a_variant(&e.path) && e.dot2_token.is_none() {
            self.found.push(e.path.to_token_stream().to_string());
        }
        syn::visit::visit_expr_struct(self, e);
    }

    /// `SymplexError::NotImplemented(..)`, and the path passed as a function.
    fn visit_expr_path(&mut self, e: &'ast syn::ExprPath) {
        if names_a_variant(&e.path) {
            self.found.push(e.path.to_token_stream().to_string());
        }
    }

    /// Macro bodies are no part of the syntax tree.  Those that are lists of
    /// expressions are parsed (of `matches!`, the first argument only: the
    /// others are patterns); in any other (`macro_rules!`) every variant
    /// counts.
    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        let pattern_macro = m
            .path
            .segments
            .last()
            .is_some_and(|s| s.ident == "matches" || s.ident == "assert_matches");
        if pattern_macro {
            let first = |input: syn::parse::ParseStream| {
                let e = input.parse::<syn::Expr>()?;
                skip_rest(input, &m.tokens)?;
                Ok(e)
            };
            if let Ok(e) = m.parse_body_with(first) {
                self.visit_expr(&e);
            }
            return;
        }
        let list = syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated;
        if let Ok(args) = m.parse_body_with(list) {
            for arg in &args {
                self.visit_expr(arg);
            }
        } else {
            let text = m.tokens.to_string().replace(' ', "");
            for (i, _) in text.match_indices("SymplexError::") {
                let rest = &text[i + "SymplexError::".len()..];
                if rest.starts_with(|c: char| c.is_ascii_uppercase()) {
                    self.found.push(rest.chars().take(20).collect());
                }
            }
        }
    }
}

fn literals_in(text: &str) -> Vec<String> {
    let file = syn::parse_file(text).expect("source file parses as Rust");
    let mut scan = Literals::default();
    scan.visit_file(&file);
    scan.found
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("src/ is readable") {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The scan sees what it must see and nothing else.
#[test]
fn the_literal_scan_tells_literals_from_patterns() {
    let text = r#"
        fn f(r: R) -> R {
            match r {
                Err(SymplexError::Divergent { operation, reason }) => g(operation, reason),
                Err(SymplexError::NotImplemented(m)) if m.is_empty() => {}
                _ => return Err(SymplexError::Infinite { reason: s }),   // 1
            }
            if matches!(r, Err(SymplexError::BudgetExhausted { operation: "f", kind })) {}
            let v = vec![SymplexError::NotImplemented(s)];               // 2
            x.map_err(errors::SymplexError::NotImplemented)?;            // 3
            let SymplexError::FreeSymbol { name } = e else { return SymplexError::free_symbol("x") };
            Ok(v)
        }
        macro_rules! m { ($s:expr) => { SymplexError::FreeSymbol { name: $s } } } // 4
    "#;
    assert_eq!(literals_in(text).len(), 4, "{:?}", literals_in(text));
}

/// No file of `src/` but `base/errors.rs`, where the constructors are,
/// writes a variant of `SymplexError` to build an error.  Before: 554
/// literals in 88 files.  The number is 0 and stays 0: a new site calls a
/// constructor; `python3 scripts/codemod/codemod.py errors src --rules
/// errors.construct --src-code --only code --apply` rewrites the ones that
/// slipped in.  Patterns may name variants.  Oracle: `syn`'s syntax
/// tree, which tells an expression from a pattern.
#[test]
fn errors_are_built_by_constructors() {
    let src = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    let mut files = Vec::new();
    collect_rs_files(src, &mut files);
    files.sort();
    assert!(files.len() > 100, "src/ was not read");
    let mut problems = Vec::new();
    for path in &files {
        if path.ends_with("base/errors.rs") {
            continue;
        }
        let text = fs::read_to_string(path).expect("source file is readable");
        for v in literals_in(&text) {
            problems.push(format!("{}: {v}", path.display()));
        }
    }
    assert!(
        problems.is_empty(),
        "{} literals of `SymplexError` outside `base/errors.rs`; call a constructor:\n{}",
        problems.len(),
        problems.join("\n")
    );
}
