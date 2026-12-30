// MUST NOT COMPILE — the swapped call in method form, as a user writes it:
// `x.sin().limit(&ctx.int(0), &x)` (design §2.8, before → after).
use symplex::prelude::*;

/// The 1.0 signature of `Ex::limit` (rule V-1).
trait V1 {
    fn limit_v1(&self, var: &Symbol, point: &Ex) -> Ex;
}

impl V1 for Ex {
    fn limit_v1(&self, var: &Symbol, point: &Ex) -> Ex {
        self.limit(var, point)
    }
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let _ = x.sin().limit_v1(&ctx.int(0), &x);
}
