// PORTED SNIPPET — README.md:103-116 (calculus), verbatim except the typed
// `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);

    expr!(ctx, sin(x^2)).diff(&x);                      // 2*x*cos(x^2)
    expr!(ctx, x * exp(x)).integrate(&x);               // x*exp(x) - exp(x)
    expr!(ctx, sin(x) / x).limit(&x, &ctx.int(0));      // 1  (Gruntz algorithm)
    expr!(ctx, exp(x)).series(&x, &ctx.int(0), 5);      // 1/24*x^4 + 1/6*x^3 + 1/2*x^2 + x + 1

    // One-sided limits; the two-sided limit stays a `Limit` node when they disagree
    (1 / &x).limit_right(&x, &ctx.int(0));              // oo
    (1 / &x).limit_left(&x, &ctx.int(0));               // -oo
}
