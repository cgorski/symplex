// PENDING (must compile at 1.0; does not with today's `symplex-macros`) —
// `expr!(ctx, x)` used as an owned expression.  Today the macro yields
// `&x`, so `.clone()` is an `Ex` for an `Ex` and a `Symbol` for a `Symbol`.
// Fix (in the macro; the 1.0 design already ascribes the result type of
// `expr!`, package M1): a single identifier expands to an `Ex`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let owned: Ex = expr!(ctx, x).clone();
    let _ = owned;
}
