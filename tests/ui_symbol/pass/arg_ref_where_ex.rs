// MUST COMPILE — `&x` where `&Ex` is expected: deref coercion at a function
// argument and at method arguments (review E: `ref-arg`, 13,098 uses).
// These are today's signatures, which take `&Ex` for the variable too.
use symplex::prelude::*;

fn twice(e: &Ex) -> Ex {
    e * 2
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let (zero, one) = (ctx.int(0), ctx.int(1));
    let f = &x * &x + &y;
    let g = &ex * &ex + &ey;

    assert_eq!(twice(&x), &ex * 2);
    assert_eq!(f.subs(&x, &ctx.int(3)), g.subs(&ex, &ctx.int(3)));
    assert_eq!(f.subs(&x, &y), g.subs(&ex, &ey));
    assert_eq!(f.subs(&(&x * &x), &y), g.subs(&(&ex * &ex), &ey));
    assert_eq!(f.diff(&x), g.diff(&ex));
    assert_eq!(f.integrate(&x), g.integrate(&ex));
    assert_eq!(f.limit(&x, &zero), g.limit(&ex, &zero));
    assert_eq!(f.series(&x, &zero, 3), g.series(&ex, &zero, 3));
    assert_eq!(
        f.integrate_definite(&x, &zero, &one),
        g.integrate_definite(&ex, &zero, &one)
    );
    assert_eq!(f.subs_i64(&x, 3), g.subs_i64(&ex, 3));
    assert!(f.contains(&x));
}
