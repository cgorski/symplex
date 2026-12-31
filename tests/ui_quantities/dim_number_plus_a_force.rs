//! A number has no unit, on either side.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force);
    let _ = dim!(ctx, Force: 1 + f);
    let _ = dim!(ctx, Force: f - 0.5);
    Ok(())
}
