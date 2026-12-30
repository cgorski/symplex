// PORTED SNIPPET — README.md:732-750 (statistics), the lines that hold a
// symbol, verbatim except `symbol` → `symbol_typed`.
use symplex::prelude::*;

fn main() {
    use symplex::stats::{Distribution, RandomVariable};
    let ctx = Context::new();
    let x = RandomVariable::new(&ctx, "X", Distribution::normal(ctx.int(0), ctx.int(1)));
    let y = RandomVariable::new(&ctx, "Y", Distribution::exponential(ctx.int(3)));

    x.cdf(&ctx.symbol_typed("t"));                           // 1/2*erf(1/2*t*sqrt(2)) + 1/2
    y.quantile(&ctx.symbol_typed("p")).unwrap();             // -1/3*ln(-p + 1)
}
