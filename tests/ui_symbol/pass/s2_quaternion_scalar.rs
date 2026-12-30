// MUST COMPILE — a quaternion scaled by a symbol: the operator forms
// `Quaternion` has with an `Ex` scalar.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let k = ctx.symbol_typed("k");
    let ek = ctx.symbol("k");
    let q = Quaternion::new(ctx.int(1), ctx.int(2), ctx.int(3), ctx.int(4));

    assert_eq!(&q * &k, &q * &ek);
    assert_eq!(&k * &q, &ek * &q);
    assert_eq!(&q / &k, &q / &ek);
    assert_eq!(q.clone() * k.clone(), &q * &ek);
}
