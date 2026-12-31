//! 0 °C and 0 K are two temperatures: which one is the zero of the axis?

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let t = Column::new("T", CELSIUS, vec![0.0, 50.0, 100.0]);
    let r = Column::new("R", OHM, vec![100.0, 119.4, 138.5]);
    let _ = fit_line(&t, &r)?.intercept();
    Ok(())
}
