//! `units::Length` is another type.

use symplex::prelude::*;
use symplex::quantities::unit::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let old = symplex::units::Length::symbol(&ctx, "l");
    let _ = ctx.int(1) * METER + old;
    Ok(())
}
