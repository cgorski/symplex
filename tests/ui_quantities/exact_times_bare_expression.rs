//! A quantity times a bare expression.

use symplex::prelude::*;
use symplex::quantities::unit::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let _ = ctx.int(3) * METER * ctx.symbol("x");
    Ok(())
}
