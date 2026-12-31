//! `pi` is a name like any other: here nobody has bound it.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; r: Length);
    let _ = dim!(ctx, Area: pi * r^2);
    Ok(())
}
