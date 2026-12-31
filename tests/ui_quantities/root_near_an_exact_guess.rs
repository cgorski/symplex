//! The guess is a number, not a formula.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, x: Length, v: Velocity);
    let _ = t.root_near(&x.equation(&(&v * &t)), ctx.int(1) * unit::SECOND)?;
    Ok(())
}
