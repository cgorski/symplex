// PENDING (must compile at 1.0; does not today) — rule S-2 for the `IntoEx`
// bound of the units constructors (`impl IntoEx for Ex`, `for &Ex`): a
// quantity made from a symbol.
//
// Cause: `units::qty::IntoEx` is a bound an `Ex` satisfies and a `Symbol`
// does not (review E's list of bounds missed it).
// Fix (in `src/units/qty.rs`, no user change): `impl IntoEx for Symbol` and
// `impl IntoEx for &Symbol`.
use symplex::prelude::*;
use symplex::units::*;

fn main() {
    let ctx = Context::new();
    let l = ctx.symbol_typed("l");

    let a = Length::from_ex(&l);
    let b = Length::from_ex(l.clone());
    assert_eq!(format!("{a}"), format!("{b}"));
}
