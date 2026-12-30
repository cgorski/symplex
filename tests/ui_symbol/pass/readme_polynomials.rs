// PORTED SNIPPET — README.md:245-269 (polynomials), verbatim except the
// typed `syms!`.  One line (`Ex::groebner`) is in
// `pending/ported_variable_list_lines.rs`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, y);

    expr!(ctx, x^12 - 1).factor(&x);                      // (x - 1)*(x + 1)*(x^2 + x + 1)*(x^2 + 1)*(x^2 - x + 1)*(x^4 - x^2 + 1)
    expr!(ctx, x^3 - x*y^2 + x^2 - y^2).factor_all();     // (x + 1)*(x + y)*(x - y)
    expr!(ctx, (x + 1)^3).expand();                       // x^3 + 3*x^2 + 3*x + 1
    expr!(ctx, (x^2 - 1) / (x - 1)).cancel(&x);           // x + 1

    // Polynomial algebra on Ex: resultant, discriminant, division, gcdex, real-root isolation, …
    expr!(ctx, x^3 - x).discriminant(&x);                 // Some(4)
    expr!(ctx, x^5 - x - 1).count_real_roots(&x);         // Some(1)
    expr!(ctx, x^4 + 1).is_irreducible(&x);               // Some(true)

    // Algebraic numbers, variable-free gcd, Gröbner bases, real roots as RootOf, GF(p), symbolic resultants
    syms!(ctx; a, b, c);
    (ctx.int(2).sqrt() + ctx.int(3).sqrt()).minimal_polynomial(&x).unwrap();   // x^4 - 10*x^2 + 1
    (&x.powi(2) - &y.powi(2)).gcd_all(&(&x - &y)).unwrap();                    // x - y
    // (pending) Ex::groebner(&[&x.powi(2) + &y.powi(2) - 1, &x - &y], &[x.clone(), y.clone()], MonomialOrder::Lex).unwrap();
                                                          // [x - y, y^2 - 1/2]
    (&x.powi(3) - 2 * &x).real_roots(&x).unwrap();        // [RootOf(x^2 - 2, 0), 0, RootOf(x^2 - 2, 1)]  (ascending)
    (&x.powi(2) + 1).factor_mod(&x, 5).unwrap();          // (1, [(x + 2, 1), (x + 3, 1)])
    (&a * &x.powi(2) + &b * &x + &c).discriminant_symbolic(&x).unwrap();       // -4*a*c + b^2
}
