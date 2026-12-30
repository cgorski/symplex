//! The root of a length named a length.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length);
    let _ = Length::of(l.sqrt());
    Ok(())
}
