//! A vector minus a length.

use symplex::quantities::unit::*;

fn main() {
    let _ = [3.0, 4.0, 0.0] * METER - 1.0 * METER;
}
