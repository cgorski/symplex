// MUST COMPILE — unary minus on a symbol (review E: `neg`, 265 uses).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let ex = ctx.symbol("x");

    assert_eq!(-&x, -&ex);
    assert_eq!(-x.clone(), -&ex);
    assert_eq!((-&x).exp(), (-&ex).exp());
    assert_eq!(-&x + 1, -&ex + 1);
    assert_eq!(-(&x * &y), -(&ex * ctx.symbol("y")));
}
