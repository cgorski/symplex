// A function of a pure number does not take a length.
#![allow(unused)]
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "l");
    let _ = symplex::dim!(ctx, Dimensionless: sin(l));
    let _ = symplex::dim!(ctx, Dimensionless: cos(l));
    let _ = symplex::dim!(ctx, Dimensionless: tan(l));
    let _ = symplex::dim!(ctx, Angle: asin(l));
    let _ = symplex::dim!(ctx, Angle: acos(l));
    let _ = symplex::dim!(ctx, Angle: atan(l));
    let _ = symplex::dim!(ctx, Dimensionless: sinh(l));
    let _ = symplex::dim!(ctx, Dimensionless: cosh(l));
    let _ = symplex::dim!(ctx, Dimensionless: tanh(l));
    let _ = symplex::dim!(ctx, Dimensionless: asinh(l));
    let _ = symplex::dim!(ctx, Dimensionless: acosh(l));
    let _ = symplex::dim!(ctx, Dimensionless: atanh(l));
    let _ = symplex::dim!(ctx, Dimensionless: exp(l));
    let _ = symplex::dim!(ctx, Dimensionless: ln(l));
}
