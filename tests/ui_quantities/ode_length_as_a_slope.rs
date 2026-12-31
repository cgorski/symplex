//! The slope of x(t) is a velocity.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass, k: Stiffness, x0: Length);
    let x = Length::function(&ctx, "x", &t)?;
    let newton = (&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    let zero = Time::zero(&ctx);
    let _ = x.solve_ode(&newton, &t, &[Initial::slope(&zero, &x0)])?;
    Ok(())
}
