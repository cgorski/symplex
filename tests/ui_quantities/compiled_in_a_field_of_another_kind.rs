//! The field says a power, the formula is a force.

use symplex::prelude::*;
use symplex::quantities::*;

struct Motor {
    _drive: Compiled<(Mass<f64>, Acceleration<f64>), Power<f64>>,
}

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let _ = Motor {
        _drive: Force::of(&m * &a).compile((&m, &a))?,
    };
    Ok(())
}
