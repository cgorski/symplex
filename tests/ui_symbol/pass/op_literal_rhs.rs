// MUST COMPILE — an unsuffixed integer literal on the right: `&x + 1`.
// The inference question of review E (§7-3): beside the concrete impls for
// `Ex`, `&Ex`, `Symbol`, `&Symbol`, the one impl generic over `Scalar` must
// stay the only candidate that accepts `{integer}`, so that `let a = &x + 1;`
// needs no annotation.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    let a = &x + 1;
    let b = &x - 1;
    let c = &x * 2;
    let d = &x / 2;
    let e = x.clone() + 1;
    let f = x.clone() * 2 - 3;
    assert_eq!(a, &ex + 1);
    assert_eq!(b, &ex - 1);
    assert_eq!(c, &ex * 2);
    assert_eq!(d, &ex / 2);
    assert_eq!(e, &ex + 1);
    assert_eq!(f, &ex * 2 - 3);
    // The result is an `Ex`: an expression method applies at once.
    assert_eq!((&x + 1).powi(2), (&ex + 1).powi(2));
}
