// MUST COMPILE — symbols held in a `Vec`, an array and a tuple; indexing,
// iteration, `contains`, destructuring.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let f = &x * &x * &y;

    let vars = vec![x.clone(), y.clone()];
    assert!(vars.contains(&x));
    assert_eq!(&vars[0] + &vars[1], &ex + &ey);
    assert_eq!(f.diff(&vars[0]), f.diff(&ex));
    let grads: Vec<Ex> = vars.iter().map(|v| f.diff(v)).collect();
    assert_eq!(grads, vec![f.diff(&ex), f.diff(&ey)]);
    let mut total = ctx.int(0);
    for v in &vars {
        total += v;
        total = total.subs(v, &(v + 1));
    }
    let [a, b] = [ctx.symbol_typed("a"), ctx.symbol_typed("b")];
    assert_eq!(&a * &b, ctx.symbol("a") * ctx.symbol("b"));
    if let Some(first) = vars.first() {
        assert_eq!(first.name(), "x");
    }
    let names: Vec<String> = vars.iter().map(Symbol::name).collect();
    assert_eq!(names, ["x", "y"]);
}
