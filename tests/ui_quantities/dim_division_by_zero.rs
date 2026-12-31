//! A zero that everybody can see.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass);
    let _ = dim!(ctx, Mass: m / 0);
    Ok(())
}
