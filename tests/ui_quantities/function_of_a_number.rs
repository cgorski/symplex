//! A function depends on a symbol, not on a number.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let _ = Length::function(&ctx, "x", &Time::<f64>::ZERO)?;
    Ok(())
}
