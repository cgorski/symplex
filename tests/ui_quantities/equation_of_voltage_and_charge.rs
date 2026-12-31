//! The two sides of an equation are different quantities.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; u: Voltage, q: Charge);
    let _ = u.equation(&q);
    Ok(())
}
