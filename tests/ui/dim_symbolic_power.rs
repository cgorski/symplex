// An exponent that is not a literal needs pure numbers on both sides.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "l");
    let n = Dimensionless::symbol(&ctx, "n");
    let _ = symplex::dim!(ctx, Dimensionless: 2 ^ l);
    let _ = symplex::dim!(ctx, Dimensionless: l ^ n);
}
