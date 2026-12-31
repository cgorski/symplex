//! What is put in the place of a symbol has its kind.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; r: Vector3<Length>, t: Time);
    let _ = r.subs(&t, &(ctx.int(3) * METER));
    let _ = r.subs(&r, &(ctx.int(3) * METER));
    Ok(())
}
