//! An exact quantity times an `f64`.

use symplex::prelude::*;
use symplex::quantities::unit::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let _ = ctx.int(3) * METER * 2.5;
    Ok(())
}
