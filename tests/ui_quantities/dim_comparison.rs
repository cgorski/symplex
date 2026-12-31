//! A formula has a value and is no condition.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force, g: Force);
    let _ = dim!(ctx, Force: f > g);
    Ok(())
}
