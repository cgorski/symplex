// MUST COMPILE — the closure of `replace` comparing its node with a symbol:
// `|e| (e == x).then(…)` (rule S-2 for `ExprView: PartialEq<Ex>`; 12 sites in
// the test suite, found by the whole-suite experiment).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let expr = x.powi(2);

    // src/api/expr_funcs.rs, the doc example of `replace`
    let replaced = expr.replace(|e| if e == &x { Some(Ex::from(&y)) } else { None });
    assert_eq!(replaced, ey.powi(2));
    // tests/v28/v28_api.rs:400
    let replaced = expr.replace(|e| (e == x).then(|| y.clone().into()));
    assert_eq!(replaced, ex.powi(2).replace(|e| (e == ex).then(|| ey.clone())));
}
