// MUST NOT COMPILE (known user-side change, found by the whole-suite
// experiment) — a `let mut` variable that starts as a symbol and is
// then assigned an expression.  The user writes
// `let mut acc: Ex = x.clone().into();` (or `Ex::from(&x)`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let mut acc = x.clone();
    for _ in 0..3 {
        acc = &acc * &x;
    }
    let _ = acc;
}
