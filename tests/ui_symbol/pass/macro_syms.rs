// MUST COMPILE — `syms!` declaring symbols (review E: 784 sites), as it
// expands at 1.0; the declared names are `Symbol`s.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, y, z);
    let expr = &x + &y + &z;
    assert_eq!(format!("{expr}"), "x + y + z");
    let _: &Symbol = &x;
    syms!(ctx; a, b,);
    assert_eq!(format!("{}", &a * &b), "a*b");
}
