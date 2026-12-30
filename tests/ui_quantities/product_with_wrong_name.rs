//! m*a named an energy: the unnamed product shows its powers.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let _ = Energy::of(&m * &a);
    Ok(())
}
