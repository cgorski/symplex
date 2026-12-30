// MUST COMPILE — the `expr!` functions of several arguments with bare
// symbols as arguments: `binomial(n, k)`, `factorial(n)`, `atan2(y, x)`,
// `max(x, y)`, `log(y, x)`, and README.md:236 `airyai(x) + polylog(2, x)`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y, n, k) = (
        ctx.symbol_typed("x"),
        ctx.symbol_typed("y"),
        ctx.symbol_typed("n"),
        ctx.symbol_typed("k"),
    );
    let (ex, ey, en, ek) = (
        ctx.symbol("x"),
        ctx.symbol("y"),
        ctx.symbol("n"),
        ctx.symbol("k"),
    );

    assert_eq!(expr!(ctx, binomial(n, k)), en.binomial(&ek));
    assert_eq!(expr!(ctx, factorial(n)), en.factorial());
    assert_eq!(expr!(ctx, atan2(y, x)), ey.atan2(&ex));
    assert_eq!(expr!(ctx, max(x, y)), ex.max_with(&ey));
    assert_eq!(expr!(ctx, log(y, x)), ey.log(&ex));
    assert_eq!(
        expr!(ctx, airyai(x) + polylog(2, x)),
        ex.airyai() + ex.polylog(&ctx.int(2))
    );
}
