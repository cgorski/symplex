//! The units of the two columns come in the order of the columns.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, t: Time);
    let s = Length::of(&v * &t);
    let _ = s.sample(&t, 0.0 * SECOND..=2.0 * SECOND, (METER, SECOND), 100)?;
    Ok(())
}
