// MUST COMPILE — `expr!` relations with a bare symbol on a side: `x > 0`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(expr!(ctx, x > 0), ex.gt(&ctx.int(0)));
    assert_eq!(expr!(ctx, x <= y), ex.le(&ey));
    assert_eq!(expr!(ctx, x == y), ex.eq_expr(&ey));
    assert_eq!(expr!(ctx, 0 < x), ctx.int(0).lt(&ex));
}
