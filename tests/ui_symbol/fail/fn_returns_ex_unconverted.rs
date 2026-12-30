// MUST NOT COMPILE (known user-side change; review E: 13 helpers in the
// test corpus) — a helper declared `-> Ex` that returns a fresh symbol.
use symplex::prelude::*;

fn var(ctx: &Context) -> Ex {
    ctx.symbol_typed("x")
}

fn main() {
    let ctx = Context::new();
    let _ = var(&ctx);
}
