//! An exact number that is no integer.

use symplex::prelude::*;
use symplex::quantities::unit::*;

fn main() {
    let ctx = Context::new();
    let t = ctx.int(3) * SECOND;
    let _ = 2 * ctx.pi() * &t;
}
