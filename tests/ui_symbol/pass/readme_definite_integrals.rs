// PORTED SNIPPET — README.md:123-144 (definite integrals, residues),
// verbatim except `symbol` → `symbol_typed` and the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);
    let (zero, one, inf) = (ctx.int(0), ctx.int(1), ctx.infinity());

    x.powi(2).integrate_definite(&x, &zero, &one);                  // 1/3
    (-&x).exp().integrate_definite(&x, &zero, &inf);                // 1
    (&x.sin() / &x).integrate_definite(&x, &zero, &inf);            // 1/2*pi
    x.ln().integrate_definite(&x, &zero, &one);                     // -1
    x.abs().integrate_definite(&x, &ctx.int(-2), &ctx.int(3));      // 13/2

    // ∫₋₁¹ dx/x² diverges: F(1) − F(−1) = −2 would be wrong, so it is an error
    let r = x.powi(-2).try_integrate_definite(&x, &ctx.int(-1), &one);
    assert!(matches!(r, Err(SymplexError::Divergent { .. })));

    // Adaptive Gauss–Kronrod (G7/K15) quadrature when there is no closed form
    let v = x.powi(2).exp().integrate_numeric(&x, &zero, &one).unwrap();   // 1.4626517459…

    // Residues at poles of any order, and at infinity
    let z = ctx.symbol_typed("z");
    (&z.exp() / &z.powi(3)).residue(&z, &zero);                     // 1/2
    (1 / (&z.powi(2) + 1)).residue_at_infinity(&z);                 // 0
}
