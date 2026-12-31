//! The limit of a velocity for a length that goes to a time.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, x: Length, t: Time);
    let _ = v.try_limit(&x, &t)?;
    Ok(())
}
