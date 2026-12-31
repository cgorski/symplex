//! A time as the bound of an integral over a length.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force, x: Length, t: Time);
    let _ = f.try_integrate_definite(&x, &x, &t)?;
    Ok(())
}
