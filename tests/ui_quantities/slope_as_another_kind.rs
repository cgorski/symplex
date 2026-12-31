//! The slope of a length over a time is a velocity.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let t = Column::new("t", SECOND, vec![0.0, 1.0, 2.0]);
    let s = Column::new("s", KILOMETER, vec![0.0, 2.1, 3.9]);
    let _ = Acceleration::of(fit_line(&t, &s)?.slope());
    Ok(())
}
