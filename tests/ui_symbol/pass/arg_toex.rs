// MUST COMPILE — "a number or an expression" (`ToEx`) accepts a symbol,
// owned or borrowed (rule S-2): the operators of `Equation`, and a user's
// `impl ToEx` parameter.
use symplex::prelude::*;

fn shifted(e: &Ex, by: impl ToEx) -> Ex {
    e + by.to_ex(&e.context())
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let eqn = Equation::new(Ex::from(&x), ctx.int(1));

    assert_eq!(&eqn + &y, &eqn + &ey);
    assert_eq!(eqn.clone() * y.clone(), &eqn * &ey);
    assert_eq!(shifted(&ex, &y), &ex + &ey);
    assert_eq!(shifted(&ex, y.clone()), &ex + &ey);
    assert_eq!(shifted(&x, 1), &ex + 1);
}
