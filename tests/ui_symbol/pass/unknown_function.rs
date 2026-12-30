// MUST COMPILE — `UnknownFunction`: the first argument of the ODE methods at
// 1.0, `ode.solve_ode(&y, &x)`, which is how the calls are written today.
use symplex::prelude::*;
use symplex::symbol::UnknownFunction;

// The 1.0 signature of `Ex::solve_ode`, as a trait method.
trait SolveOdeV1 {
    fn solve_ode_v1(&self, unknown: impl Into<UnknownFunction>, var: &Symbol) -> String;
}

impl SolveOdeV1 for Ex {
    fn solve_ode_v1(&self, unknown: impl Into<UnknownFunction>, var: &Symbol) -> String {
        format!("{self} for {:?} in {var}", unknown.into())
    }
}

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let ode = &y - &x;

    let want = format!("{ode} for UnknownFunction(y) in x");
    assert_eq!(ode.solve_ode_v1(&y, &x), want);
    assert_eq!(ode.solve_ode_v1(y.clone(), &x), want);
    let unknown = UnknownFunction::from(&y);
    assert_eq!(ode.solve_ode_v1(unknown.clone(), &x), want);
    assert_eq!(ode.solve_ode_v1(unknown, &x), want);
}
