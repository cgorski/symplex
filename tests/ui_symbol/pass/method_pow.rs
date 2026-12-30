// MUST COMPILE — powers of a symbol.  Today's API is `powi(i64)` and
// `pow(&Ex)`; `x.pow(2)` is the 1.0 form of rule A-1 (`impl ToEx`, package
// V2b) and is exercised here through a stand-in with that signature.
use symplex::prelude::*;

/// The 1.0 signature of `Ex::pow` (rule A-1).
trait PowA1 {
    fn pow_a1(&self, exp: impl ToEx) -> Ex;
}

impl PowA1 for Ex {
    fn pow_a1(&self, exp: impl ToEx) -> Ex {
        self.pow(&exp.to_ex(&self.context()))
    }
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    assert_eq!(x.powi(2), ex.powi(2));
    assert_eq!(x.pow(&ctx.int(2)), ex.powi(2));
    assert_eq!(x.pow(&y), ex.pow(&ey));
    assert_eq!(ctx.int(2).pow(&x), ctx.int(2).pow(&ex));
    // Rule A-1: a number, a symbol or an expression as the exponent.
    assert_eq!(x.pow_a1(2), ex.powi(2));
    assert_eq!(x.pow_a1(&y), ex.pow(&ey));
    assert_eq!(x.pow_a1(y.clone()), ex.pow(&ey));
    assert_eq!(x.pow_a1(&y + 1), ex.pow(&(&ey + 1)));
    assert_eq!(x.pow_a1(&(&y + 1)), ex.pow(&(&ey + 1)));
}
