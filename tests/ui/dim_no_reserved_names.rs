// `pi` is the variable of that name, and a variable is a quantity.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let r = Length::symbol(&ctx, "r");
    let _ = symplex::dim!(ctx, Area: pi * r ^ 2);
    let pi = ctx.pi();
    let _ = symplex::dim!(ctx, Area: pi * r ^ 2);
}
