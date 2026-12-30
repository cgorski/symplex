// MUST COMPILE — `matrix!` whose cells are compound expressions or numbers.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let ex = ctx.symbol("x");

    let m = matrix![ctx, [x + 1, 2*x], [x^2, 1]];
    let want = Matrix::new(vec![
        vec![&ex + 1, 2 * &ex],
        vec![ex.powi(2), ctx.int(1)],
    ])
    .unwrap();
    assert_eq!(m, want);
}
