// MUST COMPILE — a slice of variables `&[&x, &y]` where today's signature
// has `&[&Ex]`: each element is a coercion site.
use symplex::matrix::jacobian;
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    let f = &x * &y + 1;
    let g = &x - &y;

    let p = f.as_poly(&[&x, &y]).unwrap();
    assert_eq!(p.to_ex(), f);
    assert_eq!(
        jacobian(&[&f, &g], &[&x, &y]).unwrap(),
        jacobian(&[&f, &g], &[&ex, &ey]).unwrap()
    );
    assert!(Poly::new(&f, &[&x]).is_some());
}
