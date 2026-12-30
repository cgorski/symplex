//! A force named an energy.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force);
    let _ = Energy::of(f);
    Ok(())
}
