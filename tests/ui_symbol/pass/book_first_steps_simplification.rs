// PORTED SNIPPET — book/src/getting-started/first-steps.md:284-291
// (simplification), verbatim except `symbol` → `symbol_typed`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");

    let expr = expr!(ctx, sin(x)^2 + cos(x)^2);
    println!("{}", expr.simplify());   // 1

    let expr = (&x + 1).powi(2) - &x.powi(2) - &x * 2;
    println!("{}", expr.simplify());   // 1
}
