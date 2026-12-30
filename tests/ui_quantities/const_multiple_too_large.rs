//! A multiple that does not fit, in a `const`.

use symplex::quantities::{unit::*, *};

const BIG: Unit<kind::Power> = HORSEPOWER.multiple("Mhp", 1_000_000, 1);

fn main() {
    let _ = 1.0 * BIG;
}
