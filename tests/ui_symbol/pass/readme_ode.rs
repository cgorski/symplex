// PORTED SNIPPET — README.md:377-393 (ODEs, recurrences), verbatim except
// `symbol` → `symbol_typed` and the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, n);
    let y = ctx.symbol_typed("y");
    let (d1, d2) = (y.formal_diff(&x), y.formal_diff(&x).formal_diff(&x));

    (&d2 + &y).solve_ode(&y, &x);                         // C1*cos(x) + C2*sin(x)
    (&d2 + &y).solve_ode_ivp(&y, &x, &[                   // y(0) = 0, y'(0) = 1
        InitialCondition { order: 0, x: ctx.int(0), value: ctx.int(0) },
        InitialCondition { order: 1, x: ctx.int(0), value: ctx.int(1) },
    ]);                                                   // Ok(sin(x))
    (&d1 * &x - &y - &d1.powi(2)).classify_ode(&y, &x);   // Clairaut

    // a(n+2) = a(n+1) + a(n), a(0) = 0, a(1) = 1  →  Binet's formula
    symplex::rsolve::rsolve_linear(&[ctx.int(-1), ctx.int(-1), ctx.int(1)], None, &n, &[ctx.int(0), ctx.int(1)]);
}
