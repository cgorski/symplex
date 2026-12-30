// MUST COMPILE — expression methods on a symbol, through `Deref`
// (review E: `method`, 8,938 uses).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    // book/src/getting-started/first-steps.md:88-95
    let a = x.sin(); // sin(x)
    let b = x.exp(); // exp(x)
    let c = x.ln(); // ln(x)
    let d = x.sqrt(); // √x
    let e = x.powi(5); // x⁵
    let f = x.pow(&y); // x^y
    let g = x.factorial(); // x!
    let h = x.gamma(); // Γ(x)
    assert_eq!(a, ex.sin());
    assert_eq!(b, ex.exp());
    assert_eq!(c, ex.ln());
    assert_eq!(d, ex.sqrt());
    assert_eq!(e, ex.powi(5));
    assert_eq!(f, ex.pow(&ey));
    assert_eq!(g, ex.factorial());
    assert_eq!(h, ex.gamma());
    // Chains start on the symbol and go on on the `Ex`.
    assert_eq!(x.ln().exp(), ex.ln().exp());
    assert_eq!(x.powi(2).sin().diff(&x), ex.powi(2).sin().diff(&ex));
}
