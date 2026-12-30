// MUST NOT COMPILE — symbols have no order (design §2.8: "no ordering";
// sort by `name()`), as `Ex` has none.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let _ = x < y;
}
