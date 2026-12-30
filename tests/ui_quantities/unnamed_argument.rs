//! m*a where a function takes a force: `Force::of` is missing.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    fn brake(_: &Force) {}
    brake(&(&m * &a));
    Ok(())
}
