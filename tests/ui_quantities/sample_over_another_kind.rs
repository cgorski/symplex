//! The range of a time is no length.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, t: Time);
    let s = Length::of(&v * &t);
    let _ = s.sample(&t, 0.0 * METER..=2.0 * METER, (SECOND, METER), 100)?;
    Ok(())
}
