//! Two unknowns, and one of them is a number.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force, a: Force);
    let b = Force::<f64>::ZERO;
    let _ = solve_system(&[f.equation(&a)], (&a, &b))?;
    Ok(())
}
