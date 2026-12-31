//! A constant of nature is a unit until it has a number.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass);
    let _ = dim!(ctx, Energy: m * SPEED_OF_LIGHT^2);
    Ok(())
}
