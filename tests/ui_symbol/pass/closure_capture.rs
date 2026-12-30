// MUST COMPILE — closures that capture symbols, by reference and by move.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let ex = ctx.symbol("x");

    let d = |e: &Ex| e.diff(&x);
    assert_eq!(d(&x.powi(2)), 2 * &ex);
    let at = |v: i64| (&x * &y).subs(&x, &ctx.int(v));
    assert_eq!(at(2), 2 * ctx.symbol("y"));
    let shift = {
        let x = x.clone();
        move |n: i64| &x + n
    };
    assert_eq!(shift(3), &ex + 3);
    let scale: Box<dyn Fn(&Ex) -> Ex> = {
        let y = y.clone();
        Box::new(move |e| e * &y)
    };
    assert_eq!(scale(&ex), &ex * ctx.symbol("y"));
    let powers: Vec<Ex> = (1..=3).map(|k| x.powi(k)).collect();
    assert_eq!(powers[2], ex.powi(3));
}
