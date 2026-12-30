// MUST NOT COMPILE — an arbitrary expression where a variable is required.
use symplex::prelude::*;

// The 1.0 signature of `Ex::diff` (rule V-1), as a free function.
fn diff(e: &Ex, var: &Symbol) -> Ex {
    e.diff(var)
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let e = x.powi(3);
    let _ = diff(&e, &(2 * &x));
}
