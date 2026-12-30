// (kg m/s)/m is kg/s, a damping.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let p = Momentum::symbol(&ctx, "p");
    let x = Length::symbol(&ctx, "x");
    let _: Stiffness = p.diff_wrt(&x);
}
