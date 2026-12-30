//! `+=` with another kind.

use symplex::quantities::unit::*;

fn main() {
    let mut x = 1.0 * METER;
    x += 1.0 * SECOND;
}
