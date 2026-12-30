// MUST COMPILE — `matrix!` with bare symbols as cells
// (examples/quickstart.rs:201 `matrix![ctx, [x, 1], [0, x]]`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    let sym_m = matrix![ctx, [x, 1], [0, x]];
    assert_eq!(sym_m.det().unwrap(), ex.powi(2));
}
