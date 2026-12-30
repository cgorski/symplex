// PORTED SNIPPET — book/src/getting-started/first-steps.md:58-63 and
// :103-108 (the `expr!` macro; printing), verbatim except `symbol` →
// `symbol_typed`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    {
        let f = expr!(ctx, x^2 + 2*x + 1);
        let g = expr!(ctx, sin(x)^2 + cos(x)^2);
        let h = expr!(ctx, x^3 - 3*x^2 + 2*x);
        println!("{f} {h}");
    }
    let f = expr!(ctx, x^2 + 2*x + 1);
    println!("{f}");                    // x^2 + 2*x + 1
    println!("{}", f.to_latex());       // x^{2} + 2x + 1
}
