// PENDING (compiles once variable parameters take a `Symbol`) — the
// lines of the ported snippets that pass a list of variables by value,
// verbatim (the rest of each snippet is in `pass/`).
//
// Cause: these variable lists are `&[Ex]` today; rule V-2 makes them
// `&[impl AsRef<Symbol>]`, and `&[x.clone(), y.clone()]` then compiles
// unchanged (the shape itself: `pass/arg_asref_symbol.rs`).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y, z) = (
        ctx.symbol_typed("x"),
        ctx.symbol_typed("y"),
        ctx.symbol_typed("z"),
    );

    // README.md:265
    Ex::groebner(&[&x.powi(2) + &y.powi(2) - 1, &x - &y], &[x.clone(), y.clone()], MonomialOrder::Lex).unwrap();
    // README.md:360
    let sol = linsolve(&[&x + &y + &z - 6, &x - &y - 2], &[x.clone(), y.clone(), z.clone()]).unwrap();
    // README.md:364
    symplex::polysys::solve_system_ex(&[&x.powi(2) + &y.powi(2) - 1, &x - &y], &[x.clone(), y.clone()]);
    let _ = sol;
}
