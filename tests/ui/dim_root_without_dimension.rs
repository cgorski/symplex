// A root must leave whole exponents.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let m = Mass::symbol(&ctx, "m");
    let a = Area::symbol(&ctx, "a");
    let _ = symplex::dim!(ctx, Dimensionless: sqrt(m));
    let _ = symplex::dim!(ctx, Dimensionless: m ^ (1 / 2));
    let _ = symplex::dim!(ctx, Dimensionless: a ^ (1 / 4));
}
