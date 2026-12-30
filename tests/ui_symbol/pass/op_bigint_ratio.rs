// MUST COMPILE — the arbitrary-precision operands on both sides.
use symplex::linprog::q;
use symplex::num_bigint::BigInt;
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    assert_eq!(&x + BigInt::from(2), &ex + 2);
    assert_eq!(BigInt::from(2) * &x, 2 * &ex);
    assert_eq!(q(1, 2) * &x, ctx.rational(1, 2) * &ex);
    assert_eq!(&x - q(1, 3), &ex - ctx.rational(1, 3));
    assert_eq!(q(1, 2) + x.clone(), ctx.rational(1, 2) + &ex);
}
