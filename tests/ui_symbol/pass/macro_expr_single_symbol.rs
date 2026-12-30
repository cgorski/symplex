// MUST COMPILE — `expr!(ctx, x)`: one symbol and nothing else, used as an
// expression (a method call, a `&Ex` argument).  As an owned `Ex`
// (`expr!(ctx, x).clone()`) it is `pending/macro_expr_single_symbol_owned.rs`.
use symplex::prelude::*;

fn twice(e: &Ex) -> Ex {
    e * 2
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    assert_eq!(expr!(ctx, x).sin(), ex.sin());
    assert_eq!(twice(expr!(ctx, x)), &ex * 2);
}
