//! A torque has a unit of its own.

use symplex::quantities::{unit::*, *};

fn main() {
    let t = Torque::of(300.0 * (NEWTON * METER));
    let _ = t.in_unit(FOOT_POUND);
}
