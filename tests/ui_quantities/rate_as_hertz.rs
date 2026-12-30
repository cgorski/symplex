//! 1/s is Hz or rad/s: `cycles` or `radians` says which.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, r: Length);
    let _ = Frequency::of(&v / &r);
    Ok(())
}
