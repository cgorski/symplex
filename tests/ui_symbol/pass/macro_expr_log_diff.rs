// MUST COMPILE — the `expr!` forms `log(x, base)` and `diff(f, x)`, whose
// symbol argument is written `(&x)` by the expansion.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");
    let f = x.powi(2);

    assert_eq!(expr!(ctx, log(x, 2)), ex.log(&ctx.int(2)));
    assert_eq!(expr!(ctx, diff(f, x)), f.formal_diff(&ex));
    assert_eq!(expr!(ctx, log(x + 1, 10)), (&ex + 1).log(&ctx.int(10)));
}
