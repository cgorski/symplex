//! `is_less_than` can be unknown.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; x: Length, y: Length);
    if x.is_less_than(&y) {}
    Ok(())
}
