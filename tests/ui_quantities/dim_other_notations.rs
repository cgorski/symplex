//! Rust's own notation, and a power as Python writes it.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

struct Car {
    mass: Mass,
}

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity);
    let car = Car { mass: m.clone() };
    let _ = dim!(ctx, Momentum: car.mass * v);
    let _ = dim!(ctx, Momentum: &m * &v);
    let _ = dim!(ctx, Energy: m * (v**2));
    Ok(())
}
