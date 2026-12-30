// MUST COMPILE — `vec![&x, &y]` where a `Vec<&Ex>` is expected.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let f = &x * &y;

    let gens: Vec<&Ex> = vec![&x, &y];
    assert!(f.as_poly(&gens).is_some());
}
