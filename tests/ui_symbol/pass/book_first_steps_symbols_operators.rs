// PORTED SNIPPET — book/src/getting-started/first-steps.md:21-49 (creating
// symbols; expressions with operators), verbatim except `symbol` →
// `symbol_typed` and the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    {
        let x = ctx.symbol_typed("x");
        let y = ctx.symbol_typed("y");
        let f = &x * &x + &x * 2 + 1;   // x² + 2x + 1
        let g = &x.powi(3) - &y;         // x³ - y
        println!("{f} {g}");
    }
    {
        syms!(ctx; x, y, z);
        println!("{}", &x + &y + &z);
    }
}
