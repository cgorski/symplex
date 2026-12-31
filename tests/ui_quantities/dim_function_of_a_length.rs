//! Functions of a length, one of each sort.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length);
    let _ = dim!(ctx, Ratio: sin(l));
    let _ = dim!(ctx, Ratio: 1 + 2 * asin(l));
    let _ = dim!(ctx, Ratio: tanh(l));
    Ok(())
}
