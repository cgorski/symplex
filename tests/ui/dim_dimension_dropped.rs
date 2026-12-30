// Roots, large powers and absolute values are not pure numbers.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "l");
    let a = Area::symbol(&ctx, "a");
    let _ = symplex::dim!(ctx, Dimensionless: sqrt(a));
    let _ = symplex::dim!(ctx, Dimensionless: a ^ (1 / 2));
    let _: Dimensionless = symplex::dim!(ctx, Dimensionless: abs(l));
    let _ = symplex::dim!(ctx, Dimensionless: l ^ 9);
    let _ = symplex::dim!(ctx, Dimensionless: l ^ (-9));
}
