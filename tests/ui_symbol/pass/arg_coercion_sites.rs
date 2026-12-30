// MUST COMPILE — the other coercion sites: a `let` with a type, an array
// with a type, a struct field, a return value, `&&x`.
use symplex::prelude::*;

struct Problem<'a> {
    objective: &'a Ex,
    var: &'a Ex,
}

fn first(vars: &[Symbol]) -> &Ex {
    &vars[0]
}

fn twice(e: &Ex) -> Ex {
    e * 2
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let ex = ctx.symbol("x");
    let f = x.powi(2);

    let r: &Ex = &x;
    assert_eq!(r, &ex);
    let pair: [&Ex; 2] = [&x, &y];
    assert_eq!(pair[0], &ex);
    let p = Problem {
        objective: &f,
        var: &x,
    };
    assert_eq!(p.objective.diff(p.var), f.diff(&ex));
    let vars = vec![x.clone(), y.clone()];
    assert_eq!(first(&vars), &ex);
    assert_eq!(twice(&&x), &ex * 2);
    let doubled: Vec<Ex> = vars.iter().map(|v| twice(v)).collect();
    assert_eq!(doubled[0], &ex * 2);
    assert_eq!(vars.iter().filter(|v| f.contains(v)).count(), 1);
}
