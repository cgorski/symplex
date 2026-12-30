// MUST NOT COMPILE — the mistake the design exists for: a function taking
// `(var: &Symbol, point: &Ex)` called with the two arguments swapped.
use symplex::prelude::*;

// The 1.0 signature of `Ex::limit` (rule V-1), as a free function.
fn limit(e: &Ex, var: &Symbol, point: &Ex) -> Ex {
    e.limit(var, point)
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let zero = ctx.int(0);
    let e = x.sin() / &x;
    let _ = limit(&e, &zero, &x);
}
