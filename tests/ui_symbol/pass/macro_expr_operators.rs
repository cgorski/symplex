// MUST COMPILE — `expr!` with symbols as operands of `+ - * / ^` and of
// unary minus.  The expansion writes each identifier as `(&x)` and joins
// them with the operators and `.powi(n)` / `.pow(&…)`
// (`symplex-macros/src/lib.rs`, `generate_expr`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y, k) = (
        ctx.symbol_typed("x"),
        ctx.symbol_typed("y"),
        ctx.symbol_typed("k"),
    );
    let (ex, ey, ek) = (ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("k"));

    // book/src/getting-started/first-steps.md:61, :63, :211, :249
    assert_eq!(expr!(ctx, x^2 + 2*x + 1), ex.powi(2) + 2 * &ex + 1);
    assert_eq!(
        expr!(ctx, x^3 - 3*x^2 + 2*x),
        ex.powi(3) - 3 * ex.powi(2) + 2 * &ex
    );
    assert_eq!(expr!(ctx, x^2 * y + y^3), ex.powi(2) * &ey + ey.powi(3));
    assert_eq!(expr!(ctx, x^x), ex.pow(&ex));
    // README.md:253
    assert_eq!(
        expr!(ctx, (x^2 - 1) / (x - 1)),
        (ex.powi(2) - 1) / (&ex - 1)
    );
    // examples/quickstart.rs:68
    assert_eq!(
        expr!(ctx, 1/2 * k * x^2),
        ctx.rational(1, 2) * &ek * ex.powi(2)
    );
    assert_eq!(expr!(ctx, x / y), &ex / &ey);
    assert_eq!(expr!(ctx, x - y), &ex - &ey);
    assert_eq!(expr!(ctx, x * y), &ex * &ey);
    assert_eq!(expr!(ctx, -x), -&ex);
    assert_eq!(expr!(ctx, 2*x), 2 * &ex);
    assert_eq!(expr!(ctx, x + 1), &ex + 1);
    assert_eq!(expr!(ctx, x^y), ex.pow(&ey));
    assert_eq!(expr!(ctx, x^(y + 1)), ex.pow(&(&ey + 1)));
}
