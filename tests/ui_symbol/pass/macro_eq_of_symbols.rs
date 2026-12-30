// MUST COMPILE — `eq!` with a bare symbol as a side: `y = x^2`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(eq!(ctx, y = x^2), Equation::new(ey.clone(), ex.powi(2)));
    assert_eq!(eq!(ctx, x = 1), Equation::new(ex.clone(), ctx.int(1)));
    assert_eq!(eq!(ctx, x = y), Equation::new(ex, ey));
}
