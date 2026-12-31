//! The answer is where the mass is, not how fast it moves.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass, k: Stiffness);
    let x = Length::function(&ctx, "x", &t)?;
    let newton = (&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    let _: Velocity = x.solve_ode(&newton, &t, &[])?;
    Ok(())
}
