//! The units of a vector belong in parentheses.

use symplex::quantities::unit::*;

fn main() {
    let _ = [0.0, 0.0, 5.0] * NEWTON * METER;
}
