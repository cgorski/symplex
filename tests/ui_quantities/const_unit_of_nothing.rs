//! A unit with the factor 0, in a `const`.

use symplex::quantities::*;

const NOTHING: Unit<kind::Length> = Unit::new("nothing", 0, 1);

fn main() {
    let _ = 1.0 * NOTHING;
}
