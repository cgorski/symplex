//! An exponent, and too many digits.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass);
    let _ = dim!(ctx, Mass: 1e-3 * m);
    let _ = dim!(ctx, Mass: 1.2345678901234567890 * m);
    Ok(())
}
