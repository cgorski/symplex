//! A function that `dim!` does not know.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; x: Ratio);
    let _ = dim!(ctx, Ratio: 1 + gamma(x));
    Ok(())
}
