//! 1/s is rad/s or Hz: a choice.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time);
    let _ = dim!(ctx, AngularVelocity: 1 / t);
    Ok(())
}
