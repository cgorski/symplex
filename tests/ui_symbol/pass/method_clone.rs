// MUST COMPILE — `x.clone()` is a `Symbol` (not an `Ex`), and expression
// methods apply to it (review E: `clone-method`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");

    let x2: Symbol = x.clone();
    assert_eq!(x2, x);
    assert_eq!(x.clone().sin(), ctx.symbol("x").sin());
    // An owned expression from a symbol, three spellings.
    let a: Ex = Ex::from(&x);
    let b: Ex = x.as_ex().clone();
    let c: Ex = x.clone().into();
    assert_eq!(a, b);
    assert_eq!(b, c);
}
