// PORTED SNIPPET — README.md:180-190 (function analysis), verbatim except
// the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);
    let f = &x.powi(3) - 3 * &x;
    let interval = ctx.interval(&ctx.int(-2), &ctx.int(2), IntervalKind::Closed);
    f.stationary_points(&x, None).unwrap();                          // {-1, 1}
    f.maximum(&x, &interval).unwrap();                               // 2
    (1 / (&x.powi(2) - 1)).singularities(&x, None).unwrap();          // {-1, 1}
    x.powi(3).is_increasing(&x, &ctx.reals());                       // Some(true)
    ((2 * &x).sin() + (3 * &x).cos()).periodicity(&x).unwrap();      // 2*pi
}
