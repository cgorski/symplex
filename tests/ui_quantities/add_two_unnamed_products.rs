//! m*a plus m*v: both sides show their powers.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration, v: Velocity);
    let _ = &m * &a + &m * &v;
    Ok(())
}
