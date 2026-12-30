// MUST COMPILE — owned symbols as operands: `x.clone() + y.clone()`
// (review E: `clone-op` and `value-op`, 1,265 uses).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(x.clone() + y.clone(), &ex + &ey);
    assert_eq!(x.clone() * &y, &ex * &ey);
    assert_eq!(&x - y.clone(), &ex - &ey);
    assert_eq!(x.clone() / y.clone(), &ex / &ey);
    // A symbol that is no longer needed is moved into the operator.
    let z = ctx.symbol_typed("z");
    let w = ctx.symbol_typed("w");
    assert_eq!(z + w, ctx.symbol("z") + ctx.symbol("w"));
}
