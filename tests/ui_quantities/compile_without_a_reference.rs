//! The symbols are lent, not given away.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let f = Force::of(&m * &a);
    let _ = f.compile((m, a))?;
    Ok(())
}
