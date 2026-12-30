// MUST NOT COMPILE (known user-side change; review E: 52 sites, 37 of them
// reported by the compiler in the whole-suite experiment) —
// `Ex::assume` takes `self` by value, so it cannot be reached through
// `Deref`.  At 1.0 `assume` is removed and the user writes
// `ctx.symbol_with("x", &[Assumption::Positive])`.
//
// The rule behind it: an inherent method of `Ex` that takes `self` by value
// cannot be called on a `Symbol`.  `assume` is the only one today.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x").assume(Assumption::Positive);
    let _ = x;
}
