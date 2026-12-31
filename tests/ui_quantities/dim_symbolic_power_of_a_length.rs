//! What dimension it has would depend on the value of `n`.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length, n: Ratio);
    let _ = dim!(ctx, Length: l^n);
    Ok(())
}
