// MUST COMPILE — a symbol made in the argument position (README.md:438,
// `m.char_poly(&ctx.symbol("λ"))`; review E: 5 sites).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let f = ctx.symbol_typed("x").powi(3);
    let m = matrix![ctx, [2, 1], [1, 2]];

    assert_eq!(f.diff(&ctx.symbol_typed("x")), f.diff(&ctx.symbol("x")));
    assert_eq!(
        m.char_poly(&ctx.symbol_typed("λ")).unwrap(),
        m.char_poly(&ctx.symbol("λ")).unwrap()
    );
}
