// MUST COMPILE — `expr!` relations whose sides are compound expressions or
// numbers.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(expr!(ctx, x^2 - 4 > 0), (ex.powi(2) - 4).gt(&ctx.int(0)));
    assert_eq!(expr!(ctx, x + 1 <= y^2), (&ex + 1).le(&ey.powi(2)));
}
