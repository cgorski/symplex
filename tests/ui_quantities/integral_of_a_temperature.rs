//! The integral of a temperature over a time: from which zero?

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; warm: Temperature, t: Time);
    let _ = warm.integrate(&t);
    Ok(())
}
