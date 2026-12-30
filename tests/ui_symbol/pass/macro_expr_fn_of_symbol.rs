// MUST COMPILE — `expr!` functions applied to a bare symbol: `sin(x)`.
// README.md:57 (the quick example), :109, :110, :111;
// book/src/getting-started/first-steps.md:62. (Up to 0.61 the macro cloned
// the variable, which gives a `Symbol` for a `Symbol`; it coerces the
// reference to `&Ex` first.)
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    assert_eq!(expr!(ctx, sin(x)), ex.sin());
    assert_eq!(
        expr!(ctx, sin(x)^2 + cos(x)^2),
        ex.sin().powi(2) + ex.cos().powi(2)
    );
    assert_eq!(expr!(ctx, x * exp(x)), &ex * ex.exp());
    assert_eq!(expr!(ctx, sin(x) / x), ex.sin() / &ex);
    assert_eq!(expr!(ctx, exp(x)), ex.exp());
    assert_eq!(expr!(ctx, sqrt(x) + ln(x)), ex.sqrt() + ex.ln());
}
