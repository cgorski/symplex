// MUST COMPILE — path calls: `Ex::sin(&x)` (deref coercion of the receiver
// written as an argument).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let f = x.powi(3);

    assert_eq!(Ex::sin(&x), ex.sin());
    assert_eq!(Ex::pow(&x, &y), ex.pow(&ey));
    assert_eq!(Ex::diff(&f, &x), f.diff(&ex));
    let fs: Vec<Ex> = [&x, &y].into_iter().map(|v| Ex::cos(v)).collect();
    assert_eq!(fs, vec![ex.cos(), ey.cos()]);
}
