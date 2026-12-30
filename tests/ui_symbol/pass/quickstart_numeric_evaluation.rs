// PORTED SNIPPET — examples/quickstart.rs:168-175 (section 10), verbatim
// except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);
    let f = expr!(ctx, x ^ 2 + 2 * x + 1);

    println!("--- Numerical Evaluation ---");
    let val = expr!(ctx, sin(x) + cos(x))
        .eval_f64_with(&[(&x, 1)])
        .unwrap();
    println!("sin(1) + cos(1) = {val:.6}");

    let val2 = f.subs_i64(&x, 3);
    println!("f(3) = {val2}");
}
