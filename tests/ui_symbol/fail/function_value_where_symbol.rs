// MUST NOT COMPILE — differentiating by a function value `q(t)` through the
// variable parameter: at 1.0 that is `diff_wrt_function(&q_t)` (design
// §2.8; about a dozen call sites).
use symplex::prelude::*;

// The 1.0 signature of `Ex::diff` (rule V-1), as a free function.
fn diff(e: &Ex, var: &Symbol) -> Ex {
    e.diff(var)
}

fn main() {
    let ctx = Context::new();
    let t = ctx.symbol_typed("t");
    let q_t = ctx.apply("q", &[&t]).unwrap();
    let lagrangian = q_t.powi(2) / 2;
    let _ = diff(&lagrangian, &q_t);
}
