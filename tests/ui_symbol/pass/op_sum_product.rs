// MUST COMPILE — the sum and the product of a list of symbols, into an `Ex`
// or an `Option<Ex>` (`impl Sum<&Ex> for Ex` and its seven relatives; what
// `symbols_indexed` returns is summed this way in the tests and the book).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let xs = vec![ctx.symbol_typed("x"), ctx.symbol_typed("y")];
    let (ex, ey) = (ctx.symbol("x"), ctx.symbol("y"));

    let total: Ex = xs.iter().sum();
    assert_eq!(total, &ex + &ey);
    assert_eq!(xs.iter().product::<Ex>(), &ex * &ey);
    assert_eq!(xs.iter().map(|x| x * 2).sum::<Ex>(), &ex * 2 + &ey * 2);
    let maybe: Option<Ex> = xs.iter().sum();
    assert_eq!(maybe, Some(&ex + &ey));
    assert_eq!(ctx.sum(&xs), &ex + &ey);
    assert_eq!(ctx.product(xs.clone()), &ex * &ey);
    let owned: Ex = xs.into_iter().sum();
    assert_eq!(owned, &ex + &ey);
}
