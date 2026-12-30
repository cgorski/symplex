//! One dimension, two names.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; e: Energy, m: Torque);
    let _ = &e + &m;
    Ok(())
}
