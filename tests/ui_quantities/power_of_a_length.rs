//! A length to a power that the compiler does not know.

use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length);
    let _ = l.powf(&ctx.rational(3, 2));
    Ok(())
}
