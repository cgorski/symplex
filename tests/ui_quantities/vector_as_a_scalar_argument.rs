//! A compiled function wants a vector where one was compiled.

use symplex::prelude::*;
use symplex::quantities::{Energy, Force, Length, Vector3, compile, unit::*};

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let force = Vector3::<Force>::symbol(&ctx, "F")?;
    let way = Vector3::<Length>::symbol(&ctx, "s")?;
    let work = compile(&Energy::of(force.dot(&way)), (&force, &way))?;
    let _ = work.call(([3.0, 4.0, 0.0] * NEWTON, 2.0 * METER));
    Ok(())
}
