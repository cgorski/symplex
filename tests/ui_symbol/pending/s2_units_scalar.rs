// PENDING (must compile at 1.0; does not today) — a quantity scaled by a
// symbol: the operator forms the units types have with an `Ex` scalar
// (`&q * &x`, `&x * q`).
//
// Cause: operators do not auto-deref; the units types have impls for `&Ex`
// only (`src/units/si.rs:337-349`, `src/units/qty.rs:768-820`).
// Fix (in `src/units`, no user change): the same impls for `&Symbol`.
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let k = ctx.symbol_typed("k");
    let ek = ctx.symbol("k");
    let f = Force::symbol(&ctx, "f");

    assert_eq!(format!("{}", &f * &k), format!("{}", &f * &ek));
    assert_eq!(format!("{}", f.clone() * &k), format!("{}", f.clone() * &ek));
    assert_eq!(format!("{}", &k * f.clone()), format!("{}", &ek * f.clone()));
}
