//! The compile contract for `Symbol`, `FunctionSymbol` and `UnknownFunction`
//! (see `tests/ui_symbol/README.md`).
//!
//! Lists of small programs, in the style of `tests/ui`:
//!
//! * `tests/ui_symbol/pass/*.rs` — MUST COMPILE: every shape of user code
//!   that holds a symbol, with the symbol declared as a `Symbol`, and
//!   snippets ported from the README, `examples/quickstart.rs` and the book.
//! * `tests/ui_symbol/fail/*.rs` — MUST NOT COMPILE: what the type exists to
//!   forbid, and the known user-side changes, each with the compiler's
//!   message snapshotted in `*.stderr`.
//! * `tests/ui_symbol/pending/*.rs` — MUST COMPILE AT 1.0 and does not yet,
//!   each with today's message snapshotted and the cause and the fix in its
//!   header.  When a fix lands the program compiles, this test fails with
//!   "expected test case to fail to compile", and the program moves to
//!   `pass/`.
//!
//! The must-compile programs are compiled **into this test binary** (one
//! module per file, by `include!`), so the list is checked by every
//! `cargo check --all-targets`, on every toolchain, and each program with
//! assertions runs as a test of its own.  Building them one by one with
//! `trybuild` costs 1.2 s and a 170 MB binary per program (measured on the
//! build machine); that form is the `#[ignore]`d test at the end.
//!
//! The other two lists go through `trybuild`, and like `ui_tests` their
//! snapshots are tied to one rustc's wording: run them on the pinned
//! toolchain,
//!
//! ```bash
//! cargo +1.95.0 test --test ui_symbol_tests
//! TRYBUILD=overwrite cargo +1.95.0 test --test ui_symbol_tests symbol_compile_fail   # refresh
//! ```
//!
//! On any other toolchain `symbol_compile_fail` compares nothing and says
//! so (rustc 1.100 words 3 of the messages differently from 1.95.0);
//! `snapshot_toolchain_is_the_ci_pin` keeps the pin written here in step
//! with CI's.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

/// The toolchain the `*.stderr` snapshots were written with: `UI_TOOLCHAIN`
/// in `.github/workflows/ci.yml`.
const SNAPSHOT_TOOLCHAIN: &str = "1.95.0";

/// The version of the cargo that runs this test (the one `trybuild` calls),
/// as in `cargo 1.95.0 (…)`.
fn toolchain_version() -> Option<String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let out = Command::new(cargo).arg("--version").output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    text.split_whitespace().nth(1).map(str::to_owned)
}

/// What the `main` of a must-compile program may return.
trait Outcome {
    fn check(self);
}

impl Outcome for () {
    fn check(self) {}
}

impl<E: std::fmt::Debug> Outcome for Result<(), E> {
    fn check(self) {
        if let Err(e) = self {
            panic!("the program returned an error: {e:?}");
        }
    }
}

/// One module per file of `tests/ui_symbol/pass/`.
///
/// `run`: the program is compiled and its `main` runs as a test (the shape
/// cases, which assert what they build).  `compile_only`: the program is
/// compiled and not run (the ported snippets: they print, and some of them
/// compute for seconds in a debug build).
///
/// The lints are off inside the programs on purpose: they are written the
/// way users write (`(&x).sin()`, results that are not used, …).
macro_rules! must_compile {
    (run: $($run:ident)*; compile_only: $($compile_only:ident)*;) => {
        $(
            #[allow(unused, clippy::all)]
            mod $run {
                include!(concat!("ui_symbol/pass/", stringify!($run), ".rs"));

                #[test]
                fn compiles_and_runs() {
                    crate::Outcome::check(main());
                }
            }
        )*
        $(
            #[allow(unused, clippy::all)]
            mod $compile_only {
                include!(concat!("ui_symbol/pass/", stringify!($compile_only), ".rs"));

                #[test]
                fn compiles() {
                    let _ = main;
                }
            }
        )*

        /// Every program of the list, by file stem.
        const MUST_COMPILE: &[&str] = &[
            $(stringify!($run),)*
            $(stringify!($compile_only),)*
        ];
    };
}

must_compile! {
    run:
        arg_asref_ex
        arg_asref_symbol
        arg_coercion_sites
        arg_inline_ctor
        arg_option_ref
        arg_ref_where_ex
        arg_ref_where_symbol
        arg_slice_of_refs
        arg_toex
        arg_tuple_in_slice
        closure_capture
        container_hashmap_key
        container_struct
        container_vec_symbols
        conv_into_ex
        conv_try_from
        conv_vec_mixed
        eq_ex_ex_inferred
        eq_ex_symbol
        eq_exprview_symbol
        eq_symbol_symbol
        fmt_display_debug
        fn_return_symbol
        function_symbol
        list_refs_mixed
        list_vec_refs_annotated
        macro_eq_of_expressions
        macro_eq_of_symbols
        macro_expr_fn_of_expression
        macro_expr_fn_of_symbol
        macro_expr_log_diff
        macro_expr_multi_arg_fn_of_symbols
        macro_expr_operators
        macro_expr_relation_of_expressions
        macro_expr_relation_of_symbols
        macro_expr_single_symbol
        macro_matrix_of_expressions
        macro_matrix_of_symbols
        macro_syms
        method_clone
        method_deref
        method_on_ref
        method_pow
        method_queries
        method_relations
        method_ufcs
        op_assign_on_ex
        op_bigint_ratio
        op_chain
        op_f64_today
        op_integer_types
        op_literal_lhs
        op_literal_rhs
        op_matrix_scalar
        op_mixed_ex
        op_neg
        op_owned
        op_ref_ref
        op_sum_product
        s2_quaternion_scalar
        s2_units_from_symbol
        s2_units_var
        s2_zero_form
        thread_send_sync
        unknown_function
        user_generic_fn;
    compile_only:
        book_first_steps_complete_example
        book_first_steps_differentiation
        book_first_steps_evaluation
        book_first_steps_expr_macro
        book_first_steps_integration
        book_first_steps_methods
        book_first_steps_simplification
        book_first_steps_symbols_operators
        book_key_concepts_assumptions
        book_key_concepts_context
        book_key_concepts_results
        quickstart_building_differentiation
        quickstart_factoring_solving
        quickstart_integration
        quickstart_latex_limits_series
        quickstart_numeric_evaluation
        quickstart_simplification
        quickstart_symbolic_matrix
        quickstart_units
        readme_analysis
        readme_calculus
        readme_codegen
        readme_complex
        readme_definite_integrals
        readme_matrices
        readme_ode
        readme_optimize
        readme_poly_introspection
        readme_polynomials
        readme_quick_example
        readme_rewrite_rules
        readme_sets_logic
        readme_solving
        readme_special_functions
        readme_statistics
        readme_summation
        readme_transforms;
}

/// A program added to `tests/ui_symbol/pass/` and not to the list above
/// would never be compiled.
#[test]
fn every_must_compile_program_is_listed() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ui_symbol/pass");
    let on_disk: BTreeSet<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.extension()? != "rs" {
                return None;
            }
            Some(path.file_stem()?.to_str()?.to_owned())
        })
        .collect();
    let listed: BTreeSet<String> = MUST_COMPILE.iter().map(|s| (*s).to_owned()).collect();
    assert_eq!(
        on_disk, listed,
        "tests/ui_symbol/pass/*.rs and the `must_compile!` list in tests/ui_symbol_tests.rs differ"
    );
    assert_eq!(
        MUST_COMPILE.len(),
        listed.len(),
        "a program is listed twice"
    );
}

/// The must-not-compile list and the pending list, against their `*.stderr`
/// snapshots.  Pinned toolchain: CI runs this in the UI job and leaves it
/// out of the stable run, as it does `units_compile_fail`; on another
/// toolchain the test compares nothing.
#[test]
fn symbol_compile_fail() {
    let version = toolchain_version();
    if version.as_deref() != Some(SNAPSHOT_TOOLCHAIN) {
        eprintln!(
            "symbol_compile_fail: NOT RUN — the snapshots are worded by rustc {SNAPSHOT_TOOLCHAIN}, \
             this is {version:?}.  Run `cargo +{SNAPSHOT_TOOLCHAIN} test --test ui_symbol_tests`."
        );
        return;
    }
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui_symbol/fail/*.rs");
    t.compile_fail("tests/ui_symbol/pending/*.rs");
}

/// `symbol_compile_fail` runs on one toolchain only; if CI's pin moved and
/// the constant here did not, the UI job would pass without comparing.
#[test]
fn snapshot_toolchain_is_the_ci_pin() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows/ci.yml");
    // The published crate has no `.github/`: there is no pin to compare with.
    let Ok(ci) = std::fs::read_to_string(&path) else {
        return;
    };
    let pin = format!("UI_TOOLCHAIN: \"{SNAPSHOT_TOOLCHAIN}\"");
    assert!(
        ci.contains(&pin),
        "{} does not contain `{pin}`: update SNAPSHOT_TOOLCHAIN in tests/ui_symbol_tests.rs and \
         refresh the snapshots under tests/ui_symbol/",
        path.display()
    );
}

/// The must-compile list once more, each program built, linked and run on
/// its own by `trybuild` — the form to use when one program has to be looked
/// at in isolation.  About 1.2 s and 170 MB of disk per program.
#[test]
#[ignore = "one 170 MB binary per program (about 2 min and 17 GB in all): run on demand"]
fn must_compile_as_standalone_programs() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui_symbol/pass/*.rs");
}
