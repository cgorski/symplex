//! (kg·m/s)/m is kg/s, a damping and no stiffness.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; p: Momentum, x: Length);
    let _ = Stiffness::of(p.diff(&x));
    Ok(())
}
