//! A length is no guess for a time.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, x: Length, v: Velocity);
    let _ = t.root_near(&x.equation(&(&v * &t)), 1.0 * unit::METER)?;
    Ok(())
}
