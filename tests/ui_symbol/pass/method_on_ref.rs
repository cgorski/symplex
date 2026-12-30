// MUST COMPILE — methods on a borrowed symbol: `(&x).sin()`, a `&Symbol`
// variable, a `&Symbol` parameter, a `&&Symbol` from an iterator.
use symplex::prelude::*;

fn sine_of(v: &Symbol) -> Ex {
    v.sin()
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    assert_eq!((&x).sin(), ex.sin());
    let r = &x;
    assert_eq!(r.cos(), ex.cos());
    let rr = &r;
    assert_eq!(rr.tan(), ex.tan());
    assert_eq!(sine_of(&x), ex.sin());
    let vars = [x.clone()];
    let squares: Vec<Ex> = vars.iter().map(|v| v.powi(2)).collect();
    assert_eq!(squares, vec![ex.powi(2)]);
    assert!(vars.iter().filter(|v| v.sin() == ex.sin()).count() == 1);
}
