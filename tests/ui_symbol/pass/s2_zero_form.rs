// MUST COMPILE — rule S-2 for the `ZeroForm` bound of `linsolve` /
// `Context::solve_system` (`impl ZeroForm for Ex`): an equation that is a
// bare symbol (`x = 0`) in a list of equations.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let vars = [Ex::from(&x), Ex::from(&y)];

    // x = 0, y - 1 = 0
    let sol = linsolve(&[x.clone().into(), &y - 1], &vars).unwrap();
    assert!(matches!(sol, LinearSolution::Unique(_)));
    // The same with the symbol unconverted, in a list of references …
    let eq2 = &y - 1;
    let sol = linsolve(&[x.as_ex(), &eq2], &vars).unwrap();
    assert!(matches!(sol, LinearSolution::Unique(_)));
    // … and a list of symbols alone: x = 0, y = 0.
    let sol = linsolve(&[&x, &y], &vars).unwrap();
    assert!(matches!(sol, LinearSolution::Unique(_)));
}
