//! A time in the place of a length.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; x: Length, t: Time);
    let _ = x.subs(&x, &t);
    Ok(())
}
