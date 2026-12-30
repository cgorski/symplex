//! A product is not a `Force` before `Force::of`.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let _: Force = &m * &a;
    Ok(())
}
