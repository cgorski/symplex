// MUST NOT COMPILE (known user-side change) — a list of symbols by value
// where a list of expressions `&[Ex]` is expected.  (A list of *variables*
// is `&[impl AsRef<Symbol>]` at 1.0 and takes it: `pass/arg_asref_symbol.rs`.)
use symplex::prelude::*;

fn total(terms: &[Ex]) -> Ex {
    terms.iter().fold(terms[0].context().int(0), |acc, t| acc + t)
}

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let _ = total(&[x.clone(), y.clone()]);
}
