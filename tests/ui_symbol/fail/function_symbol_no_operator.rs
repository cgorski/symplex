// MUST NOT COMPILE — arithmetic with the name of a function: `f + 1` is not
// an expression, `f(x) + 1` is.  Instead: `f.apply(&[&x]) + 1`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let f = ctx.function("f").unwrap();
    let _ = &f + 1;
}
