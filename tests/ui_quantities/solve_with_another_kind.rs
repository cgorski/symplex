//! An equation between a force and an energy.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force, e: Energy, x: Length);
    let _ = x.solve(&f.equation(&e))?;
    Ok(())
}
