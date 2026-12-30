// MUST NOT COMPILE (known user-side change; review E §2.1.8) — a list
// literal that mixes a symbol and an expression by value.  The user writes
// `Ex::from(&x)` or `x.clone().into()`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let _ = vec![x.clone(), &x + 1];
}
