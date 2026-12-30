// MUST NOT COMPILE — a function's name where an expression is required.
// Instead: the application, `f.apply(&[&x])`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let f = ctx.function("f").unwrap();
    let _ = x.subs(&x, &f);
}
