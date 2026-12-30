// PORTED SNIPPET — README.md:344-370 (equation solving), verbatim except
// the typed `syms!`.  Two lines (`linsolve`, `solve_system_ex`) are in
// `pending/ported_variable_list_lines.rs`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, y, z);

    expr!(ctx, x^2 - 5*x + 6).solve(&x);                  // Ok([3, 2])
    (&x.sin() - &ctx.rational(1, 2)).solve(&x);           // Ok([1/6*pi, 5/6*pi])
    (&x.exp() + 1).solve(&x);                             // Ok([pi*I]) (a plain x is complex)
    (&x.abs() + 1).solve(&x);                             // Err(NoSolution)
    (&x - &x).solve(&x);                                  // Err(InfiniteSolutions)

    // All periodic solutions, with an integer parameter
    let fam = (&x.sin() - &ctx.rational(1, 2)).solve_general(&x).unwrap();
    // fam.solutions = [2*n*pi + 1/6*pi, 2*n*pi + 5/6*pi], fam.parameters = [n]

    // Linear systems: unique / parametric / inconsistent, symbolic coefficients allowed
    // (pending) let sol = linsolve(&[&x + &y + &z - 6, &x - &y - 2], &[x.clone(), y.clone(), z.clone()]).unwrap();
    // LinearSolution::Parametric { solution: [(x, -1/2*z + 4), (y, -1/2*z + 2), (z, z)], free: [z] }

    // Polynomial systems via Gröbner bases (algebraic solutions)
    // (pending) symplex::polysys::solve_system_ex(&[&x.powi(2) + &y.powi(2) - 1, &x - &y], &[x.clone(), y.clone()]);
    // Ok([[1/2*sqrt(2), 1/2*sqrt(2)], [-1/2*sqrt(2), -1/2*sqrt(2)]])

    // Inequalities (sign-chart method), including absolute values
    expr!(ctx, x^2 - 4).solve_gt(&x);                     // (-oo, -2) ∪ (2, oo)
    (&(&x - 1).abs() - 2).solve_lt(&x);                   // (-1, 3)
}
