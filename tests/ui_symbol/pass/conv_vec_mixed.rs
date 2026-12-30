// MUST COMPILE — a symbol in a `vec![…]` of expressions.  What is needed:
// the symbol is converted (`.into()`, `Ex::from(&x)` or `.into_ex()`); the
// unconverted form is `fail/vec_mixed_unconverted.rs`
// (review E: 109 `clone-value` sites in a mixed list).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");
    let want = vec![ex.clone(), &ex + 1];

    // The element type comes from the other element.
    let a = vec![x.clone().into(), &x + 1];
    let b = vec![&x + 1, x.clone().into()];
    let c = vec![Ex::from(&x), &x + 1];
    let d = vec![x.clone().into_ex(), &x + 1];
    // Or from the annotation.
    let e: Vec<Ex> = vec![x.clone().into(), (&x).into()];
    let f = [Ex::from(&x), &x + 1];
    assert_eq!(a, want);
    assert_eq!(b, vec![&ex + 1, ex.clone()]);
    assert_eq!(c, want);
    assert_eq!(d, want);
    assert_eq!(e, vec![ex.clone(), ex.clone()]);
    assert_eq!(f.to_vec(), want);
    // A list of symbols becomes a list of expressions.
    let vars = vec![x.clone(), ctx.symbol_typed("y")];
    let exprs: Vec<Ex> = vars.iter().map(Ex::from).collect();
    let exprs2: Vec<Ex> = vars.into_iter().map(Into::into).collect();
    assert_eq!(exprs, exprs2);
}
