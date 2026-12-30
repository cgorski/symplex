// PORTED SNIPPET — README.md:151-173 (sums, products, formal power series),
// verbatim except `symbol_with` → `symbol_typed_with` and the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; k, x);
    let n = ctx.symbol_typed_with("n", &[Assumption::Integer, Assumption::Positive]).unwrap();
    let (zero, one, inf) = (ctx.int(0), ctx.int(1), ctx.infinity());

    k.powi(5).summation(&k, &one, &n);                    // 1/6*n^6 + 1/2*n^5 + 5/12*n^4 - 1/12*n^2
    (&k * &ctx.int(2).pow(&k)).summation(&k, &zero, &n);  // 2^(n + 1)*(n - 1) + 2   (Gosper)
    n.binomial(&k).summation(&k, &zero, &n);              // 2^n
    k.powi(-2).summation(&k, &one, &inf);                 // 1/6*pi^2
    k.powi(-3).summation(&k, &one, &inf);                 // zeta(3)   (odd p: symbolic)
    (&x.pow(&k) / &k.factorial()).summation(&k, &zero, &inf);   // exp(x)
    (1 - k.powi(-2)).product_over(&k, &ctx.int(2), &inf); // 1/2

    (1 / &k).is_convergent(&k);                           // Some(false)

    // Formal power series: lazy exact coefficients and closed-form general terms
    let s = x.sin().fps_maclaurin(&x);
    s.coefficient(51);                                    // -1/1551118753287382280224243016469303211063259720016986112000000000000
    s.general_term(&k);                                   // Some(sin(1/2*k*pi)/k!)
    s.reversion().unwrap().coefficients(6);               // asin: [0, 1, 0, 1/6, 0, 3/40]
}
