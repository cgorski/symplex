// MUST NOT COMPILE — an expression where the unknown of an ODE is required:
// `2*y` or `y'` is not what an equation is solved for.  (Today `solve_ode`
// takes any `&Ex` there.)  Instead: the symbol, `&y`.
use symplex::prelude::*;
use symplex::symbol::UnknownFunction;

// The 1.0 signature of `Ex::solve_ode`, as a free function.
fn solve_ode(ode: &Ex, unknown: impl Into<UnknownFunction>, var: &Symbol) -> Ex {
    let _ = unknown.into();
    ode.diff(var)
}

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let ode = &y - &x;
    let _ = solve_ode(&ode, &y * 2, &x);
}
