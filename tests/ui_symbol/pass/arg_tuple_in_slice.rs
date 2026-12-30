// MUST COMPILE — deref coercion at a nested site: `&x` inside a tuple inside
// a slice (review E §7-1: `Ex::piecewise(&[(&x, &c)])`), with a concrete and
// with a generic second component.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let f = &x * &y + 1;
    let g = &ex * &ey + 1;

    // src/api/context.rs, the doc example of `bool_true`
    let abs = Ex::piecewise(&[(&(-&x), &x.lt(&ctx.int(0))), (&x, &ctx.bool_true())]);
    assert_eq!(abs.subs(&x, &ctx.int(-3)).eval(), ctx.int(3));
    assert_eq!(
        f.subs_map(&[(&x, &ctx.int(1)), (&y, &x)]),
        g.subs_map(&[(&ex, &ctx.int(1)), (&ey, &ex)])
    );
    assert_eq!(f.eval_at(&[(&x, &ctx.int(2)), (&y, &ctx.int(3))]), ctx.int(7));
    // examples/quickstart.rs:170, book first-steps.md:174 (a generic value)
    assert_eq!(f.eval_f64_with(&[(&x, 2), (&y, 3)]).unwrap(), 7.0);
    assert_eq!(f.eval_f64_with(&[(&x, 1.5), (&y, 2.0)]).unwrap(), 4.0);
    assert!(f.refine_with(&[(&x, Assumption::Positive)]).is_ok());
}
