// MUST COMPILE — compound assignment on an `Ex` accumulator with a symbol on
// the right.  (`x += 1` on the symbol itself must not compile: see
// `fail/compound_assign_on_symbol.rs`.)
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");

    let mut acc = ctx.int(0);
    acc += &x;
    acc += y.clone();
    acc *= &x;
    acc -= &y;
    acc /= x.clone();
    acc += 1;
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));
    assert_eq!(acc, ((&ex + &ey) * &ex - &ey) / &ex + 1);
    // An accumulator that starts from a symbol is an `Ex`.
    let mut total: Ex = x.clone().into();
    total += &y;
    assert_eq!(total, &ex + &ey);
}
