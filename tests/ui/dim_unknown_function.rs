// A function that `dim!` has no rule for.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let x = Dimensionless::symbol(&ctx, "x");
    let _ = symplex::dim!(ctx, Dimensionless: gamma(x));
}
