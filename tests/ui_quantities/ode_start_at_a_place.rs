//! The start is a time, and the values stand in the other order.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass, k: Stiffness, x0: Length);
    let x = Length::function(&ctx, "x", &t)?;
    let newton = (&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    let zero = Time::zero(&ctx);
    let _ = x.solve_ode(&newton, &t, &[Initial::value(&x0, &zero)])?;
    Ok(())
}
