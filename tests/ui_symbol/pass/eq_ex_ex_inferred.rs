// MUST COMPILE — existing comparisons of an `Ex` whose other side is
// inferred must stay inferable although `Ex` now has two `PartialEq` impls
// (`PartialEq<Ex>` and `PartialEq<Symbol>`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let e = &x - 1;

    assert_eq!(e.solve(&x).unwrap(), vec![ctx.int(1)]);
    assert_eq!(e.solve(&x).unwrap(), [ctx.int(1)]);
    assert!(e.solve(&x).unwrap() == vec![ctx.int(1)]);
    let parsed = ctx.parse("x - 1").unwrap();
    assert_eq!(e, parsed);
    assert_eq!(Some(e.clone()), ctx.parse("x - 1").ok());
}
