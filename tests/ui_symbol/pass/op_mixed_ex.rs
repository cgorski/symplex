// MUST COMPILE — a symbol on one side, an expression on the other, in every
// combination of owned and borrowed.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");
    let e = ctx.int(3).sqrt();
    let half = ctx.rational(1, 2);

    assert_eq!(&e + &x, &e + &ex);
    assert_eq!(&x + &e, &ex + &e);
    assert_eq!(e.clone() * &x, &e * &ex);
    assert_eq!(&x / e.clone(), &ex / &e);
    assert_eq!(e.clone() - x.clone(), &e - &ex);
    assert_eq!(x.clone() - e.clone(), &ex - &e);
    assert_eq!(&e * x.clone(), &e * &ex);
    assert_eq!(x.clone() * &e, &ex * &e);
    // examples/quickstart.rs: `let g = &half * &x;`
    let g = &half * &x;
    assert_eq!(g, &half * &ex);
    // The method result on the left, the symbol on the right, and back.
    assert_eq!(&x.powi(2) + &x, &ex.powi(2) + &ex);
    assert_eq!(x.powi(2) + x.clone(), &ex.powi(2) + &ex);
    assert_eq!(x.clone() + x.powi(2), &ex + &ex.powi(2));
}
