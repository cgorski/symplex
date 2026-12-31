//! The type before the colon is the type of the result.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let _: Velocity = dim!(ctx, Force: m * a);
    Ok(())
}
