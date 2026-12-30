// MUST COMPILE — a matrix scaled by a symbol: the forms `Matrix` has with an
// `Ex` scalar (`&m * &x`, `&x * &m`, `&m / &x`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");
    let m = matrix![ctx, [1, 2], [3, 4]];

    assert_eq!(&m * &x, &m * &ex);
    assert_eq!(&x * &m, &ex * &m);
    assert_eq!(&m / &x, &m / &ex);
    assert_eq!(m.clone() * x.clone(), &m * &ex);
    assert_eq!(x.clone() * m.clone(), &ex * &m);
}
