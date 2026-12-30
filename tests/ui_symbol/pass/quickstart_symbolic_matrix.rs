// PORTED SNIPPET, examples/quickstart.rs:200-203 (section 11, the symbolic
// matrix), verbatim except the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x);

    // Symbolic matrix
    let sym_m = matrix![ctx, [x, 1], [0, x]];
    println!("\nB = {sym_m}");
    println!("det(B) = {}", sym_m.det().unwrap());
}
