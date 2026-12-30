// A raw expression has no dimension: it is no factor of a quantity.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let f = Force::symbol(&ctx, "f");
    let raw: Ex = Length::symbol(&ctx, "d").into_inner();
    let _ = &f * &raw;
    let _ = f.as_qty() / &raw;
}
