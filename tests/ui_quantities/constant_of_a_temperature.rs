//! A place on a scale as a constant of a formula.

use symplex::prelude::*;
use symplex::quantities::unit::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let _ = CELSIUS.constant(&ctx);
    Ok(())
}
