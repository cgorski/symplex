//! m*a read in joules.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let _ = (&m * &a).in_unit(JOULE);
    Ok(())
}
