//! An exponent is a pure number.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length);
    let _ = dim!(ctx, Ratio: 2^l);
    Ok(())
}
