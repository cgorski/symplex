//! A length has no plain number: `in_unit` asks for the unit.

use symplex::quantities::unit::*;

fn main() {
    let _ = (1.0 * METER).number();
}
