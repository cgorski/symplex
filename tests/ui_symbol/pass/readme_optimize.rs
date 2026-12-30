// PORTED SNIPPET — README.md:650-678 (numeric optimisation), the lines that
// hold a symbol, verbatim except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    use symplex::optimize::DeOpts;

    let ctx = Context::new();
    syms!(ctx; x, y);

    (x.cos() - &x).find_root_bracket(&x, 0.0, 1.0).unwrap();                 // 0.739085133215…

    let rosen = (1 - &x).powi(2) + 100 * (&y - &x.powi(2)).powi(2);
    let r = rosen.minimize_numeric(&[&x, &y], &[-1.2, 1.0]).unwrap();       // r.x ≈ [1, 1], r.fun ≈ 1e-18, r.converged

    // Differential evolution: global minimum in a closed box, deterministic for a given seed
    let himmelblau = (&x.powi(2) + &y - 11).powi(2) + (&x + &y.powi(2) - 7).powi(2);
    let square = [Interval::closed(-5.0, 5.0), Interval::closed(-5.0, 5.0)];
    himmelblau.minimize_global_numeric(&[&x, &y], &square, &DeOpts::default()).unwrap();   // fun < 1e-8

    // Brent scalar minimisation, and least-squares fits (f64 via Householder QR, or exact rational)
    let m = (&x * x.ln()).minimize_scalar_numeric(&x, 0.1, 2.0).unwrap();    // m.x = 0.36787944… (1/e), m.value = −0.36787944… (−1/e)
    let pts = [(ctx.int(0), ctx.int(1)), (ctx.int(1), ctx.int(0)), (ctx.int(2), ctx.int(4)), (ctx.int(3), ctx.int(2))];
    Ex::poly_fit_points(&ctx, &pts, &x, 1).unwrap();                          // 7/10*x + 7/10   (exact least-squares line)
}
