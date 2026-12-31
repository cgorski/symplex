// The arguments of a generated function are symbols, no numbers.
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let force = Force::of(&m * &a);
    force.to_c_fn("force", (&m, 1.0 * STANDARD_GRAVITY))?;
    Ok(())
}
