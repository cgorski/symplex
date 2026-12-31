//! The curves of one plot share its axis: they are of one kind.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let t = Column::new("t", SECOND, vec![0.0, 1.0]);
    let s = Column::new("s", METER, vec![0.0, 2.1]);
    let f = Column::new("F", NEWTON, vec![0.0, 5.0]);
    let _ = plot_svg(&t, &[&s, &f])?;
    Ok(())
}
