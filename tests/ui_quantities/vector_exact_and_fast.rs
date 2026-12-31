//! Formulas and numbers do not mix.

use symplex::prelude::*;
use symplex::quantities::{Force, Vector3, unit::*};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let force = Vector3::<Force>::symbol(&ctx, "F")?;
    let _ = force.dot(&([1.0, 0.0, 0.0] * METER));
    Ok(())
}
