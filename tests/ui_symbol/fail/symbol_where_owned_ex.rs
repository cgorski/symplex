// MUST NOT COMPILE (known user-side change) — a `Symbol` by value where an
// owned `Ex` is expected.  The user writes `x.clone().into()`.
use symplex::prelude::*;

fn takes_owned(e: Ex) -> Ex {
    e + 1
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let _ = takes_owned(x.clone());
}
