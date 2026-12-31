//! The mass starts at a place, not at a time.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass, k: Stiffness);
    let x = Length::function(&ctx, "x", &t)?;
    let newton = (&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    let zero = Time::zero(&ctx);
    let _ = x.solve_ode(&newton, &t, &[Initial::value(&zero, &zero)])?;
    Ok(())
}
