// PORTED SNIPPET — book/src/getting-started/first-steps.md:85-95
// (mathematical functions as methods), verbatim except `symbol` →
// `symbol_typed`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let a = x.sin();          // sin(x)
    let b = x.exp();          // exp(x)
    let c = x.ln();           // ln(x)
    let d = x.sqrt();         // √x
    let e = x.powi(5);        // x⁵
    let f = x.pow(&y);        // x^y
    let g = x.factorial();    // x!
    let h = x.gamma();        // Γ(x)
    println!("{a} {b} {c} {d} {e} {f} {g} {h}");
}
