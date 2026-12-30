// MUST COMPILE — `Some(&x)` where `Option<&Ex>` is expected
// (`rsolve_linear(coeffs, forcing: Option<&Ex>, n, init)`): the expected
// type reaches the argument of `Some`.
use symplex::prelude::*;

fn or_zero(e: Option<&Ex>, ctx: &Context) -> Ex {
    e.cloned().unwrap_or_else(|| ctx.int(0))
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");

    assert_eq!(or_zero(Some(&x), &ctx), ctx.symbol("x"));
    assert_eq!(or_zero(None, &ctx), ctx.int(0));
}
