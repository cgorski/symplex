// PORTED SNIPPET — README.md:276-312 (polynomial introspection, `Poly`),
// verbatim except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, y, a, j, r);

    // Polynomial introspection on Ex with symbolic (var-free) coefficients
    let e = &a * &x.powi(2) + &x * (&a + 1) + 3;
    e.degree(&x);                                         // Some(2)
    e.coeffs(&x);                                         // Some([3, a + 1, a])   (ascending)
    e.leading_coeff(&x);                                  // Some(a)

    // Poly: sparse terms over explicit generators, exact evaluation, calculus
    let p = (&a * &x.powi(2) + &x * &y * 3 - &y + 1).as_poly(&[&x, &y]).unwrap();
    p.terms();                                            // [([2, 0], a), ([1, 1], 3), ([0, 1], -1), ([0, 0], 1)]
    p.coeff_monomial(&[1, 1]).unwrap();                   // 3
    p.total_degree();                                     // Some(2)
    p.eval_gen(&x, &ctx.int(2)).unwrap();                 // Poly(5*y + 4*a + 1, y)
    p.derivative(&x).unwrap().to_ex();                    // 2*a*x + 3*y

    // Rational normal form: nested fractions collapse to one cancelled fraction
    (1 / (&x + 1 / &y) + 1 / (1 / &x + &y)).ratsimp();   // (x + y)/(x*y + 1)
    ((&r * 3 - 1) / (&j + 1) - (&r + 1) / (&j * 2)).solve(&r);   // Ok([(3*j + 1)/(5*j - 1)])

    // Exact sign of a rational-coefficient polynomial on an interval (square-free part + Sturm)
    (&x.powi(3) - &x).poly_is_nonnegative_on(&x, &ctx.int(2), &ctx.infinity());               // Some(true)
    (&x.powi(2) - &x * 2 + 1).poly_is_positive_on(&x, &ctx.neg_infinity(), &ctx.infinity());  // Some(false) — touches 0 at x = 1

    // Linear certificates: (x + 1)² = λ₁·(x + 1) + λ₂·(x² − 1) as an exact linear system
    let (h1, h2) = ((&x + 1).as_poly(&[&x]).unwrap(), (&x.powi(2) - 1).as_poly(&[&x]).unwrap());
    let goal = (&x + 1).powi(2).as_poly(&[&x]).unwrap();
    let basis = Poly::monomial_basis(&[&h1, &h2, &goal]).unwrap();    // [[2], [1], [0]]
    let m = Poly::coefficient_matrix(&[&h1, &h2], &basis).unwrap();   // [[0, 1], [1, 0], [1, -1]]
    let b = Poly::coefficient_matrix(&[&goal], &basis).unwrap();      // [[1], [2], [1]]
    linsolve_matrix(&m, &b);                              // Ok(Unique([(x1, 2), (x2, 1)]))
}
