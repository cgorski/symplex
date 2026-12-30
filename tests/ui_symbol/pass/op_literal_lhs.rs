// MUST COMPILE — an unsuffixed integer literal on the left: `2 * &x`.
// The literal's type is found by lookup on the literal: exactly one integer
// type (`i64`) may have the impl, as for `Ex` today.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    let a = 2 * &x;
    let b = 1 + &x;
    let c = 1 - &x;
    let d = 1 / &x;
    let e = 3 * x.clone();
    let f = -1 * &x;
    assert_eq!(a, 2 * &ex);
    assert_eq!(b, 1 + &ex);
    assert_eq!(c, 1 - &ex);
    assert_eq!(d, 1 / &ex);
    assert_eq!(e, 3 * &ex);
    assert_eq!(f, -1 * &ex);
    assert_eq!((2 * &x).sin(), (2 * &ex).sin());
}
