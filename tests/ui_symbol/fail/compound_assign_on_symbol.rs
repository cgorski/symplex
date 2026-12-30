// MUST NOT COMPILE — `x += 1` on a symbol: the result could not stay a
// symbol (design §2.8: "no compound assignment").
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let mut x = ctx.symbol_typed("x");
    x += 1;
    let _ = x;
}
