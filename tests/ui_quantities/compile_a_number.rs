//! A fast quantity, a number, where a symbol belongs.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let (f, two) = (Force::of(&m * &a), 2.0 * KILOGRAM);
    let _ = compile((&f, &m), (&two, &a))?;
    Ok(())
}
