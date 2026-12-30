// MUST COMPILE — a list of references that mixes symbols and expressions:
// where the element type is `&Ex`, in either order; where it is generic
// (`Context::apply<T: AsRef<Ex>>`), with the expression first.
//
// NOT in the list, because the minimum supported toolchain refuses it: the
// generic case with the symbol first, `ctx.apply("f", &[&x, &e])`.  rustc
// 1.95.0 and 1.100 compile it; rustc 1.93.0 fixes the element type from the
// first element and reports `E0308` (expected `&[&Symbol]`, found
// `&[&Expr<Numeric>; 2]`).  The spelling for every toolchain is
// `&[x.as_ex(), &e]` (last line).  Review E counts 7 `&x` in a mixed list in
// the user corpora.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");
    let e = &x + 1;

    // generic element type: expression first, then symbol
    assert_eq!(
        ctx.apply("f", &[&e, &x]).unwrap(),
        ctx.apply("f", &[&e, &ex]).unwrap()
    );
    // element type `&Ex`: either order
    assert_eq!(
        (&x + &e).as_poly(&[&x, &e]).is_some(),
        (&ex + &e).as_poly(&[&ex, &e]).is_some()
    );
    assert_eq!(
        (&x + &e).as_poly(&[&e, &x]).is_some(),
        (&ex + &e).as_poly(&[&e, &ex]).is_some()
    );
    // no expected type at all: the list becomes a list of `&Ex`
    let both = [&x, &e];
    assert_eq!(both[1], &e);
    // generic element type, symbol first, on every toolchain
    assert_eq!(
        ctx.apply("f", &[x.as_ex(), &e]).unwrap(),
        ctx.apply("f", &[&ex, &e]).unwrap()
    );
}
