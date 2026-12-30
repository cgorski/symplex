# The compile contract for `Symbol`

Written before anything in the crate returns or takes a `Symbol`
(`src/api/symbol.rs` has the type, and nothing uses it yet).  It is the
acceptance test of the later change that makes `Context::symbol` return one.
The promise it pins:

> When `ctx.symbol("x")` returns a `Symbol` instead of an `Ex`, user code
> such as `let x = ctx.symbol("x"); let e = &x * &x + 1; e.diff(&x)` compiles
> unchanged — and `e.limit(&zero, &x)`, with its arguments swapped, does not.

Until `Context::symbol` itself changes, the programs make their symbols with
the temporary, doc-hidden `Context::symbol_typed` / `symbol_typed_with`
(`src/api/symbol.rs`).  When that change comes, replace `symbol_typed`
by `symbol` here (a text replacement) and delete `support/syms.rs` in favour
of the real `syms!`.

Driver: `tests/ui_symbol_tests.rs`.

## The three lists

| directory | meaning | how it is checked |
|---|---|---|
| `pass/` | **MUST COMPILE.**  One small program per shape of user code that holds a symbol (operators, methods through `Deref`, arguments, conversions, containers, comparison, printing, macros, closures, threads), and snippets ported from `README.md`, `examples/quickstart.rs` and the book's getting-started pages with `symbol_typed` in place of `symbol`. | Compiled **into the test binary**, one module per file (`include!`), so every `cargo check --all-targets` on every toolchain checks the list.  The shape cases also run (`<name>::compiles_and_runs`): each asserts that what it builds equals the same thing built from an `Ex`.  The ported snippets are compiled only (`<name>::compiles`). |
| `fail/` | **MUST NOT COMPILE**, with the compiler's message in `<name>.stderr`.  Two kinds, named in each header: what the type exists to forbid (swapped arguments, an expression or a number where a variable is required, `x += 1`, …), and the *known user-side changes* — code that compiles today and needs an edit at 1.0 (a symbol by value where an owned `Ex` is expected). | `trybuild`, test `symbol_compile_fail`, on the pinned UI toolchain only: on any other the test compares nothing and prints that it did not run (`snapshot_toolchain_is_the_ci_pin` keeps the pin in the driver equal to CI's). |
| `pending/` | **MUST COMPILE AT 1.0, DOES NOT YET**, with today's message in `<name>.stderr` and the cause and the fix in the header.  No user change is involved in any of them: each waits for a change inside the library. | `trybuild`, same test.  When a fix lands the program compiles, the test fails with "expected test case to fail to compile", and the program moves to `pass/` (and into the `must_compile!` list of the driver). |

`support/syms.rs` is `syms!` as it expands once `symbol` returns a `Symbol`.

## Running

```bash
cargo test --test ui_symbol_tests                 # pass/ on any toolchain; fail/ and pending/ need the pinned one
cargo +1.95.0 test --test ui_symbol_tests         # everything, as CI's UI job does
TRYBUILD=overwrite cargo +1.95.0 test --test ui_symbol_tests symbol_compile_fail   # refresh the snapshots; review the diff
cargo +1.95.0 test --test ui_symbol_tests -- --ignored must_compile_as_standalone_programs
```

The last form builds every `pass/` program on its own with `trybuild` (one
170 MB binary and about 1.2 s per program on the build machine: two minutes
and 17 GB for the list).  It is how the list was first measured, and the way
to look at one program in isolation; it is not part of any routine run.

## Adding a case

* A program that must compile: a file in `pass/` with a `fn main()` (which
  may return `Result<(), E>`), no inner attributes (the file is `include!`d),
  and its stem in the `must_compile!` list of the driver
  (`every_must_compile_program_is_listed` fails otherwise).
* A program that must not compile: a file in `fail/`; run the refresh
  command and read the new `.stderr` before keeping it.  Keep the program
  free of warnings (`let _ = …`): warnings are part of the snapshot.
* The header of every file says which list it is in, the shape, where the
  shape comes from (file and line, or the count in review E's data), and for
  `fail/` and `pending/` what the user or the library does instead.

## What the lists decide

Decisions that the task left open and the programs now pin:

* The two rules that the type itself has to keep (no method of `Symbol`
  hides one of `Ex`; every trait bound of `Ex` holds for `Symbol`) are not
  here: `tests/v36/v36_s20v_symbol.rs` checks them against the sources.
* `Borrow<Ex> for Symbol` — **yes** (`pass/container_hashmap_key.rs`): a
  `HashMap<Symbol, _>` is looked up with an `&Ex`.  A `HashMap<Ex, _>` is
  looked up with `&x` as well — `Ex` has one `Borrow` impl, so the key type is
  inferred as `Ex` and `&x` coerces — contrary to what the design expected.
* `PartialEq<Ex> for Symbol` and `PartialEq<Symbol> for Ex` — **both**
  (`pass/eq_ex_symbol.rs`): `e == x`, `x == e`, `&e == &x`,
  `assert_eq!(e.diff(&x), x)`, and `Vec<Ex> == Vec<Symbol>` compile.
  `Option<Ex> == Option<Symbol>` does not (std), nor `e == &x` (as today).
* No `PartialOrd` — and it must stay so (`fail/symbol_no_order.rs`): `lt`,
  `le`, `gt`, `ge` are inherent methods of `Ex` that build relations; a
  `PartialOrd` impl on `Symbol` would be found first by method lookup and
  `x.lt(&y)` would become a `bool` (`pass/method_relations.rs` pins the
  relation).  Rule S-1 of the design has to cover trait methods too.
* A list of references that mixes symbols and expressions compiles where
  the element type is `&Ex`, in either order, and where it is generic with
  the expression first (`pass/list_refs_mixed.rs`).  Generic with the symbol
  first (`ctx.apply("f", &[&x, &e])`) depends on the compiler: 1.95.0 and
  1.100 accept it, the minimum supported 1.93.0 does not, so it is in no
  list; `&[x.as_ex(), &e]` works everywhere.  A list that mixes them by
  value never compiles (`fail/vec_mixed_unconverted.rs`).
* A quantity times or divided by a symbol does not compile
  (`fail/quantity_times_symbol.rs`), as with a raw `Ex`: neither carries a
  dimension.  A pure number enters as a `Dimensionless`.
* Inherent methods of `Ex` that take `self` by value cannot be called on a
  `Symbol` (`fail/assume_on_symbol.rs`; `assume` is the only one and goes at
  1.0).  A new one would need a twin on `Symbol`.
