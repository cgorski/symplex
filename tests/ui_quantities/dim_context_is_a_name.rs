//! The context is the name of a variable.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass);
    let _ = dim!(&ctx, Mass: m);
    Ok(())
}
