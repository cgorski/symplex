//! A force is not read in metres.

use symplex::quantities::unit::*;

fn main() {
    let force = [3.0, 4.0, 0.0] * NEWTON;
    let _ = force.in_unit(METER);
}
