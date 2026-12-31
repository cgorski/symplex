//! The third term is a momentum: its operator is marked.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity, a: Acceleration, k: Stiffness, x: Length);
    let _ = dim!(ctx, Force: m * a + k * x - m * v + 3 * m * a);
    Ok(())
}
