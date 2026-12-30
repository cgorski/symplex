// MUST COMPILE — a symbol as an owned expression:
// `let e: Ex = x.clone().into()` and the other spellings.
use symplex::prelude::*;

fn takes_owned(e: Ex) -> Ex {
    e + 1
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    let a: Ex = x.clone().into();
    let b: Ex = (&x).into();
    let c = Ex::from(&x);
    let d = Ex::from(x.clone());
    let e = x.as_ex().clone();
    let f = x.clone().into_ex();
    for v in [a, b, c, d, e, f] {
        assert_eq!(v, ex);
    }
    assert_eq!(takes_owned(x.clone().into()), &ex + 1);
    assert_eq!(takes_owned(Ex::from(&x)), &ex + 1);
    assert_eq!(takes_owned(x.into_ex()), &ex + 1);
}
