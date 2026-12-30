//! m*a plus a time.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration, t: Time);
    let _ = &m * &a + &t;
    Ok(())
}
