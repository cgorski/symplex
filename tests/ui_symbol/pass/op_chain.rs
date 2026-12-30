// MUST COMPILE — longer operator chains, as they are written in the README,
// the quickstart and the book (file and line in each comment).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let a = ctx.symbol_typed("a");
    let (ex, ey, ea) = (ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("a"));

    // book/src/getting-started/first-steps.md:47
    let f = &x * &x + &x * 2 + 1;
    let g = &x.powi(3) - &y;
    assert_eq!(f, &ex * &ex + &ex * 2 + 1);
    assert_eq!(g, &ex.powi(3) - &ey);
    // examples/quickstart.rs:99
    let complicated = &(&x + 1).powi(2) - &x.powi(2) - &x * 2;
    assert_eq!(complicated, &(&ex + 1).powi(2) - &ex.powi(2) - &ex * 2);
    // README.md:184, :190
    let f = &x.powi(3) - 3 * &x;
    let p = (2 * &x).sin() + (3 * &x).cos();
    assert_eq!(f, &ex.powi(3) - 3 * &ex);
    assert_eq!(p, (2 * &ex).sin() + (3 * &ex).cos());
    // README.md:282, :288
    let e = &a * &x.powi(2) + &x * (&a + 1) + 3;
    let q = &a * &x.powi(2) + &x * &y * 3 - &y + 1;
    assert_eq!(e, &ea * &ex.powi(2) + &ex * (&ea + 1) + 3);
    assert_eq!(q, &ea * &ex.powi(2) + &ex * &ey * 3 - &ey + 1);
    // README.md:296
    let r = 1 / (&x + 1 / &y) + 1 / (1 / &x + &y);
    assert_eq!(r, 1 / (&ex + 1 / &ey) + 1 / (1 / &ex + &ey));
}
