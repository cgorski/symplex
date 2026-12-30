// PORTED SNIPPET — README.md:427-441 (matrices), the lines that hold a
// symbol, verbatim except `symbol` → `symbol_typed` and the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; t, n);
    let m = matrix![ctx, [2, 1], [1, 2]];

    m.det().unwrap();                                     // 3
    m.eigenvals().unwrap();                               // [3, 1]
    m.char_poly(&ctx.symbol_typed("λ")).unwrap();         // λ^2 - 4*λ + 3
    m.diagonalize().unwrap();                             // Diagonalization { p, d } with A = P·D·P⁻¹
    m.matrix_exp_t(&t).unwrap();                          // [[1/2*exp(t) + 1/2*exp(3*t), -1/2*exp(t) + 1/2*exp(3*t)], …]
    m.matrix_pow_symbolic(&n).unwrap();                   // [[1/2*3^n + 1/2, 1/2*3^n - 1/2], …]
}
