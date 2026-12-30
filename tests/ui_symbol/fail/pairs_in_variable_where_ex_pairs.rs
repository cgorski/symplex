// MUST NOT COMPILE (known user-side change, found by the whole-suite
// experiment: 14 sites) — a list of `(old, new)` pairs held in a
// variable and then passed to `subs_map`, whose first components stay `&Ex`
// (rule V-5).  The user writes the list in the argument, or
// `let pairs: [(&Ex, &Ex); 1] = [(&x, &one)];`, or `x.as_ex()`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let one = ctx.int(1);
    let pairs = [(&x, &one)];
    let _ = x.sin().subs_map(&pairs);
}
