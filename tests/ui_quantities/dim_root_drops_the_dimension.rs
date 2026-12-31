//! The root of an area is a length and no pure number.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; a: Area);
    let _ = dim!(ctx, Ratio: sqrt(a));
    let _ = dim!(ctx, Ratio: a^(1/2));
    Ok(())
}
