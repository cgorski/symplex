// MUST NOT COMPILE — a number where a variable is required (review E §3.1:
// about 16 tests pass a number or a compound expression as the variable on
// purpose today and get one of seven different run-time fates).
use symplex::prelude::*;

// The 1.0 signature of `Ex::diff` (rule V-1), as a free function.
fn diff(e: &Ex, var: &Symbol) -> Ex {
    e.diff(var)
}

fn main() {
    let ctx = Context::new();
    let e = ctx.symbol_typed("x").powi(3);
    let _ = diff(&e, &ctx.int(0));
}
