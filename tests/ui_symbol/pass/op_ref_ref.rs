// MUST COMPILE — `&Symbol ⊕ &Symbol` (review E: `ref-op`, 6,871 uses).
// Operators do not auto-deref, so every line here rests on a real impl.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    let e = &x * &x + 1; // the design's own example
    assert_eq!(e, &ex * &ex + 1);
    assert_eq!(&x + &y, &ex + &ey);
    assert_eq!(&x - &y, &ex - &ey);
    assert_eq!(&x * &y, &ex * &ey);
    assert_eq!(&x / &y, &ex / &ey);
    assert_eq!(e.diff(&x), 2 * &ex);
}
