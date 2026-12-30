//! A compiled formula knows the kinds of its arguments.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let f = Force::of(&m * &a).compile((&m, &a))?;
    let _ = f.call((1.0 * STANDARD_GRAVITY, 1.0 * KILOGRAM));
    Ok(())
}
