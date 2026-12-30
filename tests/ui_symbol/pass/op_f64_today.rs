// MUST COMPILE (today) — a float operand, converted exactly, as for `Ex`.
// This case mirrors 0.60 and flips with rule F of the 1.0 design (review D:
// `&x * 0.5` stops compiling for `Ex` and `Symbol` alike).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    assert_eq!(&x * 0.5, &ex * 0.5);
    assert_eq!(0.5 * &x, 0.5 * &ex);
    assert_eq!(&x + 1.0, &ex + 1);
    assert_eq!(x.clone() / 2.0, &ex / 2);
}
