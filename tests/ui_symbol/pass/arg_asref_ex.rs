// MUST COMPILE — today's bounds that an `Ex` satisfies are satisfied by
// `Symbol` and `&Symbol` (rule S-2): `Context::apply<T: AsRef<Ex>>`,
// `Context::sum` / `product`, a user's `impl AsRef<Ex>`.
use symplex::prelude::*;

fn square(e: impl AsRef<Ex>) -> Ex {
    e.as_ref().powi(2)
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(
        ctx.apply("f", &[&x]).unwrap(),
        ctx.apply("f", &[&ex]).unwrap()
    );
    assert_eq!(
        ctx.apply("g", &[x.clone(), y.clone()]).unwrap(),
        ctx.apply("g", &[&ex, &ey]).unwrap()
    );
    assert_eq!(
        ctx.apply("h", &[&x, &y]).unwrap(),
        ctx.apply("h", &[&ex, &ey]).unwrap()
    );
    let vars = vec![x.clone(), y.clone()];
    assert_eq!(ctx.sum(&vars), &ex + &ey);
    assert_eq!(ctx.sum([&x, &y]), &ex + &ey);
    assert_eq!(ctx.sum(vars.clone()), &ex + &ey);
    assert_eq!(ctx.product(vars.iter()), &ex * &ey);
    assert_eq!(square(&x), ex.powi(2));
    assert_eq!(square(x.clone()), ex.powi(2));
}
