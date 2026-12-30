// MUST COMPILE — relations and sets built from a symbol (README.md:413-414).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(x.gt(&ctx.int(0)), ex.gt(&ctx.int(0)));
    assert_eq!(x.le(&y), ex.le(&ey));
    assert_eq!(x.eq_expr(&y), ex.eq_expr(&ey));
    assert_eq!(x.lt(&(&y + 1)), ex.lt(&(&ey + 1)));
    let conds = [
        x.gt(&ctx.int(0)),
        x.le(&ctx.int(5)),
        (&x.powi(2) - 4).gt(&ctx.int(0)),
    ];
    let set = reduce_inequalities(&conds, &x).unwrap();
    assert_eq!(set.contains(&ctx.int(3)), Some(true));
    assert_eq!(set.contains(&x), None);
}
