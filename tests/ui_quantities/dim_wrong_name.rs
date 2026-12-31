//! A momentum is no energy; the formula is marked, not the macro.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity);
    let _ = dim!(ctx, Energy: m * v);
    Ok(())
}
