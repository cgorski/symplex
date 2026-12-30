// The ratio of two different quantities is no pure number.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m");
    let l = Length::symbol(&ctx, "l");
    let _ = symplex::dim!(ctx, Dimensionless: ln(m / l));
}
