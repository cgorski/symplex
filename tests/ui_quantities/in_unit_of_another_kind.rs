//! A length read in hours.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length);
    let _ = l.in_unit(HOUR);
    Ok(())
}
