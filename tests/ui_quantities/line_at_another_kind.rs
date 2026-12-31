//! A line over a time has no value at a length.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let t = Column::new("t", SECOND, vec![0.0, 1.0, 2.0]);
    let s = Column::new("s", KILOMETER, vec![0.0, 2.1, 3.9]);
    let _ = fit_line(&t, &s)?.at(3.0 * METER);
    Ok(())
}
