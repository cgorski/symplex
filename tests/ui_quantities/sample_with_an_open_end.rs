//! Both ends of the range belong to it: `..=`.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, t: Time);
    let s = Length::of(&v * &t);
    let _ = s.sample(&t, 0.0 * SECOND..2.0 * SECOND, (SECOND, METER), 100)?;
    Ok(())
}
