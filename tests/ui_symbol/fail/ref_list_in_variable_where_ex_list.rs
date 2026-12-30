// MUST NOT COMPILE (known user-side change, found by the whole-suite
// experiment: 32 sites, most of them variable lists that rule V-2
// makes generic) — a list of `&x` held in a variable and then passed where a
// list of expressions `&[&Ex]` is expected.  Written in the argument
// (`f(&[&x, &y])`) each element coerces; held in a variable the list is
// already a `[&Symbol; 2]`.  The user writes `let args: [&Ex; 2] = [&x, &y];`.
use symplex::prelude::*;

fn total(terms: &[&Ex]) -> Ex {
    terms.iter().fold(terms[0].context().int(0), |acc, t| acc + *t)
}

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let args = [&x, &y];
    let _ = total(&args);
}
