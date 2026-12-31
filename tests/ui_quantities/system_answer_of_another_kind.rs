//! The first unknown is a current, not a voltage.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; u: Voltage, r: Resistance, i: Current, v: Voltage);
    let equations = [u.equation(&(&i * &r + &v)), v.equation(&(&i * &r))];
    let (i, _v) = solve_system(&equations, (&i, &v))?.unique()?;
    let _: Voltage = i;
    Ok(())
}
