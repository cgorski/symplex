//! The offset of a joint is a length.

use symplex::prelude::*;
use symplex::quantities::{Angle, Length};
use symplex::robotics::DhParams;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (theta, l) = (Angle::symbol(&ctx, "theta")?, Length::symbol(&ctx, "l")?);
    let _ = DhParams { theta: &theta, d: &theta, a: &l, alpha: &theta };
    Ok(())
}
