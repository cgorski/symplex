//! The results come in the order of the formulas.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration, v: Velocity);
    let f = compile((&Force::of(&m * &a), &Power::of(&m * &a * &v)), (&m, &a, &v))?;
    let (_p, _f): (Power<f64>, Force<f64>) = f.call((1.0 * KILOGRAM, 1.0 * STANDARD_GRAVITY, 1.0 * SPEED_OF_LIGHT));
    Ok(())
}
