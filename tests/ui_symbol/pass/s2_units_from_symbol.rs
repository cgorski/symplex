// MUST COMPILE — rule S-2 for a quantity made from a symbol: with its unit, by
// reference and by value.  (`Length::from_ex(&l)` of the module `units` took no
// `Symbol`: this program was in `pending/` up to 0.64.)
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn main() {
    let ctx = Context::new();
    let l = ctx.symbol_typed("l");

    let a: Length = &l * METER;
    let b: Length = l.clone() * METER;
    let c = Length::from_si(Ex::from(l));
    assert_eq!(format!("{a}"), format!("{b}"));
    assert_eq!(format!("{a}"), format!("{c}"));
}
