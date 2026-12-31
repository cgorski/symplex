// MUST NOT COMPILE: a quantity times a symbol.  A symbol carries no
// dimension, so `10 N` times a symbol that stands for `3 m` would be `30 N`;
// a quantity times a raw `Ex` is refused for the same reason
// (`tests/ui_quantities/exact_times_bare_expression.rs`), so rule S-2 asks for
// no twin.
//
// Instead: say what the factor is, `let d = &d * METER;`, or
// `let k = Ratio::from_si(Ex::from(k));` for a pure number.
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let k = ctx.symbol_typed("k");
    let f = Force::symbol(&ctx, "f")?;

    let _ = &f * &k;
    let _ = &k * f.clone();
    Ok(())
}
