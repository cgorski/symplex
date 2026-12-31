//! A velocity integrated over a time is a length, and no velocity.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, t: Time);
    let _ = Velocity::of(v.integrate(&t));
    Ok(())
}
