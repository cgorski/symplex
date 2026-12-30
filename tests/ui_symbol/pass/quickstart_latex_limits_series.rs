// PORTED SNIPPET — examples/quickstart.rs:222-237 (sections 13, 14, 15),
// verbatim except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);
    let f = expr!(ctx, x ^ 2 + 2 * x + 1);
    let df = f.diff(&x);

    println!("--- LaTeX Output ---");
    println!("f(x):    {}", f.to_latex());
    println!("f'(x):   {}", df.to_latex());
    println!("sin²(x): {}", expr!(ctx, sin(x) ^ 2).to_latex());

    println!("\n--- Limits ---");
    let limit_expr = &x.sin() / &x;
    let lim = limit_expr.limit(&x, &ctx.int(0));
    println!("lim(x→0) sin(x)/x = {lim}");

    println!("\n--- Series Expansion ---");
    let sin_series = x.sin().maclaurin(&x, 5);
    println!("sin(x) ≈ {}", sin_series.expand().eval());
}
