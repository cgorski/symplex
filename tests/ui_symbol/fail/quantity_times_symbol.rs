// MUST NOT COMPILE: a quantity times a symbol.  A symbol carries no
// dimension, so `10 N` times a symbol that stands for `3 m` would be `30 N`;
// a quantity times a raw `Ex` was removed for the same reason
// (`tests/ui/quantity_times_raw_expression.rs`), so rule S-2 asks for no twin.
//
// Instead: say that the factor is a pure number,
// `let k = Dimensionless::from_ex(&*k);`, and write `dim!(ctx, Force: k * f)`.
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let k = ctx.symbol_typed("k");
    let f = Force::symbol(&ctx, "f");

    let _ = &f * &k;
    let _ = &k * f.clone();
}
