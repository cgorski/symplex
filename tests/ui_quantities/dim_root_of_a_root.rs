//! The powers of a dimension count in half steps.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length);
    let _ = dim!(ctx, Ratio: sqrt(sqrt(l)));
    Ok(())
}
