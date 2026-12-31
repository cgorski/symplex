//! Fast quantities want none.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; a: Acceleration);
    let m = 2.0 * KILOGRAM;
    let _ = dim!(ctx, Force: m * a);
    Ok(())
}
