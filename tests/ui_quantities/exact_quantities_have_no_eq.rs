//! `==` would have to answer: `equals` gives a `Truth`.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; x: Length, y: Length);
    let _ = x == y;
    Ok(())
}
