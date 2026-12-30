// MUST NOT COMPILE — the wrapper is private: a `Symbol` cannot be built
// around an arbitrary expression.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let e = ctx.symbol("x") + 1;
    let _ = Symbol { ex: e };
}
