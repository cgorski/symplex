//! Only pure numbers have a third root.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Volume);
    let _ = dim!(ctx, Length: v^(1/3));
    Ok(())
}
