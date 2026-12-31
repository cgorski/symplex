//! A tuple has at most eight places.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; a: Length);
    let _ = a.compile((&a, &a, &a, &a, &a, &a, &a, &a, &a))?;
    Ok(())
}
