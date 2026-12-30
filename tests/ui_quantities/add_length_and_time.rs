//! A length plus a time.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length, t: Time);
    let _ = &l + &t;
    Ok(())
}
