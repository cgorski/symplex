//! The mass is missing in m*a = -k*x: an acceleration against a force.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time, k: Stiffness);
    let x = Length::function(&ctx, "x", &t)?;
    let _ = x.diff(&t).diff(&t).equation(&-(&k * &x));
    Ok(())
}
