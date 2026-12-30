// PORTED SNIPPET — book/src/getting-started/first-steps.md:183-213
// (derivatives, higher order, partial), verbatim except `symbol` →
// `symbol_typed`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));

    let f = expr!(ctx, x^3 - 3*x^2 + 2*x);
    let df = f.diff(&x);
    println!("{df}");   // 3*x^2 - 6*x + 2

    // Second derivative
    let d2f = df.diff(&x);
    println!("{d2f}");  // 6*x - 6

    let d4 = expr!(ctx, x^6).diff_n(&x, 4);
    println!("{d4}");   // 360*x^2

    let g = expr!(ctx, x^2 * y + y^3);
    println!("∂g/∂x = {}", g.diff(&x));   // 2*x*y
    println!("∂g/∂y = {}", g.diff(&y));   // x^2 + 3*y^2
}
