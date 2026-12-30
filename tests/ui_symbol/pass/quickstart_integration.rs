// PORTED SNIPPET — examples/quickstart.rs:78-89 (section 4), verbatim
// except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);
    let f = expr!(ctx, x ^ 2 + 2 * x + 1);

    println!("--- Integration ---");
    let anti = expr!(ctx, x ^ 2).integrate(&x);
    println!("∫ x² dx = {anti}");

    let poly_anti = f.integrate(&x);
    println!("∫ f(x) dx = {poly_anti}");

    // Definite integral
    let zero = ctx.int(0);
    let one = ctx.int(1);
    let area = expr!(ctx, x ^ 2).integrate_definite(&x, &zero, &one);
    println!("∫₀¹ x² dx = {area}");
}
