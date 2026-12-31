//! The units do not cancel.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, l: Length);
    let _ = dim!(ctx, Ratio: ln(m / l));
    Ok(())
}
