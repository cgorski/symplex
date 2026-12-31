//! A place on a scale enters no product.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Temperature);
    let _ = dim!(ctx, Temperature: 2 * t);
    Ok(())
}
