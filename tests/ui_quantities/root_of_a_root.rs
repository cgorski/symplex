//! The fourth root of a length: powers count in half steps.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length);
    let _ = l.sqrt().sqrt();
    Ok(())
}
