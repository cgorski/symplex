//! An expression that is no quantity.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force);
    let pi = ctx.pi();
    let _ = dim!(ctx, Force: 2 * pi * f);
    Ok(())
}
