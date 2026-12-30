//! Two places on the temperature scale have no sum.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t1: Temperature, t2: Temperature);
    let _ = &t1 + &t2;
    Ok(())
}
