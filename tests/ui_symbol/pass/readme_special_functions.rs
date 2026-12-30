// PORTED SNIPPET — README.md:224-236 (special functions), verbatim except
// `symbol` → `symbol_typed`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    // More special functions: exact values, derivative rules, arbitrary-precision evalf
    // (tested at 40 digits against mpmath), Display/LaTeX/parse, and integration results
    x.powi(2).exp().integrate(&x);                        // 1/2*sqrt(pi)*erfi(x)
    (x.sinh() / &x).integrate(&x);                        // Shi(x)
    ctx.rational(1, 2).polylog(&ctx.int(2)).eval();       // -1/2*ln(2)^2 + 1/12*pi^2   (Li₂(½))
    ctx.int(0).elliptic_k().eval();                       // 1/2*pi
    x.airyai().diff(&x);                                  // airyaiprime(x)
    x.assoc_legendre(&ctx.int(2), &ctx.int(1)).eval();    // -3*x*sqrt(-x^2 + 1)
    expr!(ctx, airyai(x) + polylog(2, x));                // the macro knows them too
}
