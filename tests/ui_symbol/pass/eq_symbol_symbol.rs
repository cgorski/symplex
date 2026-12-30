// MUST COMPILE — `x == y` between symbols (structural, as on `Ex`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));

    assert!(x == x.clone());
    assert!(x != y);
    assert!(&x == &ctx.symbol_typed("x"));
    assert_eq!(x, ctx.symbol_typed("x"));
    assert_ne!(x, y);
    assert_eq!(Some(x.clone()), Some(ctx.symbol_typed("x")));
    assert_eq!(vec![x.clone(), y.clone()], [x, y]);
}
