// MUST NOT COMPILE — an arbitrary expression does not become a `Symbol` by
// `.into()`: the conversion can fail, so it is `TryFrom` / `as_symbol`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let e = ctx.symbol("x") + 1;
    let _: Symbol = e.into();
}
