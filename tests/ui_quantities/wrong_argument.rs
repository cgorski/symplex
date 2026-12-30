//! An acceleration where a function takes a force.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; a: Acceleration);
    fn brake(_: &Force) {}
    brake(&a);
    Ok(())
}
