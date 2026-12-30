//! An integral of temperatures is a sum of them.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() {
    let ctx = Context::new();
    let t = Time::symbol(&ctx, "t").unwrap();
    let day = ctx.int(1) * DAY;
    let _ = (ctx.int(20) * CELSIUS).integrate_over(&t, &Time::zero(&ctx), &day);
}
