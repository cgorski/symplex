//! The quotient of two temperatures, exact.

use symplex::prelude::*;
use symplex::quantities::unit::*;

fn main() {
    let ctx = Context::new();
    let (cold, hot) = (ctx.int(20) * CELSIUS, ctx.int(100) * CELSIUS);
    let _ = 1 - &cold / &hot;
}
