// MUST COMPILE — `expr!` functions whose argument is a compound expression
// (README.md:53 `exp(-x^2)`, :108 `sin(x^2)`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    assert_eq!(expr!(ctx, sin(x^2)), ex.powi(2).sin());
    assert_eq!(expr!(ctx, exp(-x^2)), (-ex.powi(2)).exp());
    assert_eq!(
        expr!(ctx, sin(2*x) + cos(x + 1)),
        (2 * &ex).sin() + (&ex + 1).cos()
    );
    assert_eq!(
        expr!(ctx, ln(x + 1) * sqrt(x^2 + 1)),
        (&ex + 1).ln() * (ex.powi(2) + 1).sqrt()
    );
}
