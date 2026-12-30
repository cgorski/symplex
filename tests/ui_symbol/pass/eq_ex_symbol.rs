// MUST COMPILE — an expression compared with a symbol, both ways
// (review E: `eq`, 105 uses; `assert_eq!(e.diff(&x), x)` keeps compiling).
// Decided: `e == x`, `x == e`, `&e == &x`, and lists of the two compile;
// `Option<Ex> == Option<Symbol>` does not (std compares `Option<T>` with
// `Option<T>` only), nor does `e == &x` (as `e == &e2` does not today).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let e = ctx.symbol("x");
    let f = &x * &x / 2;

    assert!(e == x);
    assert!(x == e);
    assert!(&e == &x);
    assert!(&x == &e);
    assert!(f != x);
    assert_eq!(f.diff(&x), x);
    assert_eq!(x, f.diff(&x));
    assert_ne!(f, x);
    // Lists: the roots of an equation against the expected symbols.
    let y = ctx.symbol_typed("y");
    assert_eq!((&x - &y).solve(&x).unwrap(), vec![y.clone()]);
    assert_eq!(vec![y.clone()], (&x - &y).solve(&x).unwrap());
    assert_eq!((&x - &y).free_symbols().len(), 2);
}
