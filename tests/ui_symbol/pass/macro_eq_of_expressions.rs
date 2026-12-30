// MUST COMPILE — `eq!` whose sides are compound expressions or numbers.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(
        eq!(ctx, x^2 + x = 6),
        Equation::new(ex.powi(2) + &ex, ctx.int(6))
    );
    assert_eq!(
        eq!(ctx, x + y = 2*x),
        Equation::new(&ex + &ey, 2 * &ex)
    );
    assert_eq!(eq!(ctx, x^2 + x = 6).solve(&x).unwrap().len(), 2);
}
