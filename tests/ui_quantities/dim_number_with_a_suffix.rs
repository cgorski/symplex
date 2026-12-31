//! `2m` is one token for the compiler.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass);
    let _ = dim!(ctx, Mass: 2m);
    Ok(())
}
